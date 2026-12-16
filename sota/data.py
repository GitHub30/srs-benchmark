"""User streams for stateful (truncated-BPTT) training and inference.

A worker turns one user into a block of tensors (features for every review in
chronological order).  ``LaneBatcher`` then lays several users side by side:
each of the ``B`` lanes walks through one user ``L`` reviews at a time, so the
recurrent state can be carried from one batch to the next, and a lane that
finishes its user picks up the next one with a fresh state.
"""

import os
from pathlib import Path

import numpy as np
import torch
from numba import njit

from .common import load_align
from .features import F_CAT, F_NUM, compute_features, load_user

# Loader workers hand tensors over as files in /dev/shm: the default descriptor-passing
# strategy needs the sending worker to answer a handshake for every tensor, which stalls
# the training loop whenever that worker is busy building the next user.
torch.multiprocessing.set_sharing_strategy("file_system")

F_NUM_IN = F_NUM + 1  # + log duration of the previous review
F_CAT_IN = F_CAT + 1  # + rating of the previous review
KIND_NONE, KIND_LONG, KIND_SHORT = 0, 1, 2
# pointers to earlier reviews: of the same card (a model may use fewer), of its sibling cards,
# of the two cards created right before / after it
K_CARD, K_SIB, K_NB = 64, 2, 2
N_HIST = K_CARD + K_SIB + K_NB


def cached_raw(data_dir, uid, cache_dir=None):
    if cache_dir is None:
        return load_user(data_dir, uid)
    f = Path(cache_dir) / f"{uid}.npz"
    if f.exists():
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    raw = load_user(data_dir, uid)
    tmp = f"{f}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **raw)
    os.replace(tmp, f)
    return raw


@njit(cache=True, nogil=True)
def _new_mask(card, valid):
    """True until (and including) the first valid answer of each card."""
    seen = np.zeros(card.max() + 1, np.bool_)
    out = np.empty(len(card), np.bool_)
    for t in range(len(card)):
        out[t] = not seen[card[t]]
        if valid[t]:
            seen[card[t]] = True
    return out


@njit(cache=True, nogil=True)
def _hist_index(card, note, s0, e0, KC, KS):
    """For reviews [s0, e0): positions (in the user's stream) of the previous ``KC`` reviews
    of the same card, most recent first, of the last ``KS`` reviews of *other* cards of the
    same note, and of the latest review of the two cards with the adjacent ids (created right
    before / after this one).  -1 = none.  Every pointer of review t is < t."""
    nc = card.max() + 1
    nn = note.max() + 1
    last = np.full((nc, KC), -1, np.int32)
    RS = KS + 2
    sib_i = np.full((nn, RS), -1, np.int32)  # recent reviews of the note, most recent first
    sib_c = np.full((nn, RS), -1, np.int32)
    out = np.full((e0 - s0, KC + KS + 2), -1, np.int32)
    for t in range(e0):
        c = card[t]
        nt = note[t]
        if t >= s0:
            for k in range(KC):
                out[t - s0, k] = last[c, k]
            if c > 0:
                out[t - s0, KC + KS] = last[c - 1, 0]
            if c + 1 < nc:
                out[t - s0, KC + KS + 1] = last[c + 1, 0]
            j = 0
            for k in range(RS):
                if j < KS and sib_i[nt, k] >= 0 and sib_c[nt, k] != c:
                    out[t - s0, KC + j] = sib_i[nt, k]
                    j += 1
        for k in range(KC - 1, 0, -1):
            last[c, k] = last[c, k - 1]
        last[c, 0] = t
        if sib_c[nt, 0] != c:  # consecutive reviews of one card take a single slot
            for k in range(RS - 1, 0, -1):
                sib_i[nt, k] = sib_i[nt, k - 1]
                sib_c[nt, k] = sib_c[nt, k - 1]
        sib_i[nt, 0] = t
        sib_c[nt, 0] = c
    return out


@njit(cache=True, nogil=True)
def _next_review(card, rating, ed, es):
    """Training target of the "ahead" task: rating of the *next* review of the same card
    (0 = none) and how long after this one it happens (log1p days, log1p seconds)."""
    n = len(card)
    nxt = np.full(card.max() + 1, -1, np.int64)
    r = np.zeros(n, np.uint8)
    d = np.zeros((n, 2), np.float32)
    for t in range(n - 1, -1, -1):
        j = nxt[card[t]]
        if j >= 0 and rating[j] >= 1 and rating[j] <= 4 and rating[t] >= 1 and rating[t] <= 4:
            r[t] = rating[j]
            d[t, 0] = np.log1p(max(ed[j], 0))
            d[t, 1] = np.log1p(max(es[j], 0.0))
        nxt[card[t]] = t
    return r, d


def thin(raw, rng, lo=0.5):
    """Training augmentation: keep a random subset of the user's cards (all reviews of a
    kept card stay), i.e. pretend the user studied only part of the collection."""
    nc = int(raw["card"].max()) + 1
    keep = rng.random(nc) < rng.uniform(lo, 1.0)
    m = keep[raw["card"]]
    return {k: v[m] for k, v in raw.items()}


def build_user(data_dir, uid, align_dir=None, cache_dir=None, window=None, burn=0, rng=None, aug=0.0):
    """Features and targets of one user (optionally a random window of it)."""
    raw = cached_raw(data_dir, uid, cache_dir)
    if aug > 0 and len(raw["card"]) and rng.random() < aug:
        raw = thin(raw, rng)
    n = len(raw["card"])
    if n == 0:
        return None
    rating = raw["rating"].astype(np.int64)
    valid = (rating >= 1) & (rating <= 4)
    new = _new_mask(raw["card"], valid)
    kind = np.where(valid & ~new, np.where(raw["ed"] > 0, KIND_LONG, KIND_SHORT), KIND_NONE).astype(np.uint8)
    ldur = np.log(10.0 + raw["dur"].astype(np.float32))
    n_long = int((kind == KIND_LONG).sum())
    out = {"uid": uid, "n_long": n_long}
    if align_dir is not None:
        mask, bins = load_align(align_dir, uid, n)
        out["eval"] = torch.from_numpy(mask)
        out["bins"] = bins
    s, e, nb = 0, n, 0
    if window is not None and n > window:
        s = int(rng.integers(0, n - window + 1))
        e = s + window
        nb = burn if s > 0 else 0
    # features are written for the selected window only (the pass still starts at review 0)
    X, C = compute_features(raw, s, e)
    m = e - s
    num = np.empty((m, F_NUM_IN), np.float16)
    num[:, :F_NUM] = np.clip(X, -60000, 60000)
    cat = np.empty((m, F_CAT_IN), np.uint8)
    cat[:, :F_CAT] = C
    if s == 0:
        num[0, F_NUM] = 0
        num[1:, F_NUM] = ldur[: e - 1]
        cat[0, F_CAT] = 0
        cat[1:, F_CAT] = np.where(valid[: e - 1], rating[: e - 1], 0)
    else:
        num[:, F_NUM] = ldur[s - 1 : e - 1]
        cat[:, F_CAT] = np.where(valid[s - 1 : e - 1], rating[s - 1 : e - 1], 0)
    kind = kind[s:e].copy()
    kind[:nb] = KIND_NONE  # state is cold at a mid-history start: do not score it
    nxt_r, nxt_d = _next_review(raw["card"], raw["rating"], raw["ed"], raw["es"])
    nxt_r = nxt_r[s:e].copy()
    nxt_r[:nb] = 0
    ids = np.stack(
        [raw["card"][s:e], raw["note"][s:e], raw["deck"][s:e], raw["preset"][s:e], raw["day"][s:e], np.arange(s, e)], 1
    ).astype(np.int32)  # identities and time stamps, used only by the attention / card memory
    out.update(
        ids=torch.from_numpy(ids),
        hist=torch.from_numpy(_hist_index(raw["card"], raw["note"], s, e, K_CARD, K_SIB)),
        nxt_r=torch.from_numpy(nxt_r),
        nxt_d=torch.from_numpy(nxt_d[s:e].astype(np.float16)),
        num=torch.from_numpy(num),
        cat=torch.from_numpy(cat),
        rating=torch.from_numpy(np.clip(rating[s:e], 1, 4).astype(np.uint8)),
        ldur=torch.from_numpy(ldur[s:e].astype(np.float16)),
        kind=torch.from_numpy(kind),
        start=s,
    )
    return out


class UserStream(torch.utils.data.IterableDataset):
    def __init__(self, data_dir, users, align_dir=None, cache_dir=None, window=None,
                 burn=0, shuffle=False, loop=False, seed=0, aug=0.0):  # fmt: skip
        self.a = dict(data_dir=data_dir, align_dir=align_dir, cache_dir=cache_dir, window=window, burn=burn, aug=aug)
        self.users, self.shuffle, self.loop, self.seed = list(users), shuffle, loop, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        torch.set_num_threads(1)
        rng = np.random.default_rng(self.seed * 1000 + wid)
        epoch = 0
        while True:
            order = np.array(self.users)
            if self.shuffle:
                np.random.default_rng(self.seed + 7919 * epoch).shuffle(order)
            for uid in order[wid::nw]:
                item = build_user(uid=int(uid), rng=rng, **self.a)
                if item is not None:
                    yield item
            epoch += 1
            if not self.loop:
                return


def make_loader(stream, workers):
    return torch.utils.data.DataLoader(
        stream, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None,
        persistent_workers=bool(workers),
    )  # fmt: skip


class LaneBatcher:
    """Lays user streams side by side into [B, L] batches."""

    KEYS = ("num", "cat", "rating", "ldur", "kind")

    def __init__(self, loader, B, L):
        self.it, self.B, self.L = iter(loader), B, L
        self.lane = [None] * B
        self.pos = [0] * B
        self.done = False

    def _next_user(self):
        if self.done:
            return None
        try:
            return next(self.it)
        except StopIteration:
            self.done = True
            return None

    def __iter__(self):
        return self

    def __next__(self):
        B, L = self.B, self.L
        num = torch.zeros(B, L, F_NUM_IN, dtype=torch.float16)
        cat = torch.zeros(B, L, F_CAT_IN, dtype=torch.uint8)
        rating = torch.ones(B, L, dtype=torch.uint8)
        ldur = torch.zeros(B, L, dtype=torch.float16)
        kind = torch.zeros(B, L, dtype=torch.uint8)
        ids = torch.zeros(B, L, 6, dtype=torch.int32)
        ids[..., 5] = -1  # position in the user's stream; -1 = padding
        hist = torch.full((B, L, N_HIST), -1, dtype=torch.int32)
        nxt_r = torch.zeros(B, L, dtype=torch.uint8)
        nxt_d = torch.zeros(B, L, 2, dtype=torch.float16)
        uw = torch.zeros(B, dtype=torch.float32)
        reset = torch.zeros(B, dtype=torch.bool)
        meta = []
        for b in range(B):
            if self.lane[b] is None:
                self.lane[b] = self._next_user()
                self.pos[b] = 0
                reset[b] = True
            u = self.lane[b]
            if u is None:
                continue
            p = self.pos[b]
            m = min(L, len(u["kind"]) - p)
            num[b, :m] = u["num"][p : p + m]
            cat[b, :m] = u["cat"][p : p + m]
            rating[b, :m] = u["rating"][p : p + m]
            ldur[b, :m] = u["ldur"][p : p + m]
            kind[b, :m] = u["kind"][p : p + m]
            ids[b, :m] = u["ids"][p : p + m]
            hist[b, :m] = u["hist"][p : p + m]
            nxt_r[b, :m] = u["nxt_r"][p : p + m]
            nxt_d[b, :m] = u["nxt_d"][p : p + m]
            uw[b] = u["n_long"]
            meta.append((b, u, p, m))
            self.pos[b] = p + m
            if self.pos[b] >= len(u["kind"]):
                self.lane[b] = None
        if not meta:
            raise StopIteration
        return dict(num=num, cat=cat, rating=rating, ldur=ldur, kind=kind, ids=ids, hist=hist, nxt_r=nxt_r, nxt_d=nxt_d,
                    n_long=uw, reset=reset, meta=meta)  # fmt: skip


class LaneStream(torch.utils.data.IterableDataset):
    """Worker-side lane assembly: every loader worker owns ``lanes`` lanes and yields
    ready ``[lanes, L]`` blocks forever.  The loader hands blocks out worker by worker
    in a fixed cycle, so concatenating one block from each worker gives a batch whose
    rows keep following the same users from step to step."""

    def __init__(self, user_stream, lanes, L):
        self.user_stream, self.lanes, self.L = user_stream, lanes, L

    def __iter__(self):
        for batch in LaneBatcher(self.user_stream, self.lanes, self.L):
            batch.pop("meta")
            yield batch


def lane_batches(user_stream, B, L, workers):
    """Infinite iterator of training batches with about ``B`` lanes."""
    w = max(workers, 1)
    lanes = max(B // w, 1)
    loader = torch.utils.data.DataLoader(
        LaneStream(user_stream, lanes, L), batch_size=None, num_workers=workers,
        prefetch_factor=12 if workers else None, persistent_workers=bool(workers),
    )  # fmt: skip
    it = iter(loader)
    while True:
        blocks = [next(it) for _ in range(w)]
        yield {k: torch.cat([b[k] for b in blocks], 0) for k in blocks[0]}
