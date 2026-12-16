"""Near-duplicate users in anki-revlogs-10k, and the user splits that keep them apart.

Some collections appear in the dataset more than once (several users whose review logs
share thousands of reviews with identical millisecond answer times).  A model with a
long memory can learn such a collection by heart when one copy is in its training half
and another one in its test half, so the splits used here keep linked users out of
training:

  scan    compare all users and write the linked pairs to sota/splits/dup_pairs.json
  splits  derive the user lists of both folds from that file

A review's signature is (answer time in ms, seconds since the card's previous review,
rating), taken only from reviews at least an hour after the previous one and with an
answer time that is neither capped nor a whole number of seconds; unrelated users
essentially never share one.  Users are compared through bottom-1024 sketches of their
signature sets (an estimate of the Jaccard similarity).

Folds (the benchmark's protocol for models trained on other users):
  A: train on users 5001-10000, test on 1-5000;  B: train on 1-5000, test on 5001-10000.
For each fold, ``exclude_X.json`` lists the users of the training half that are linked
(similarity >= 0.01) to any user of the test half, plus all but one user of every group
of near-identical users (>= 0.5) inside the training half.  ``val_X.json`` are validation
users of the training half without any link at all.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

K = 1024
HERE = Path(__file__).parent / "splits"
G = {}


def sketch(uid):
    with np.load(Path(G["cache"]) / f"{uid}.npz") as z:
        dur, es, rating = z["dur"].astype(np.int64), z["es"].astype(np.int64), z["rating"].astype(np.int64)
    m = (es >= 3600) & (dur > 0) & (dur != 60000) & (dur % 1000 != 0)
    a = ((dur[m] * 1000003 + es[m]) * 7 + rating[m]).astype(np.uint64)
    h = a * np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(31)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(29)
    return uid, np.unique(h)[:K].copy()


def _init(cache):
    G["cache"] = cache


def scan(cache, processes):
    with Pool(processes, initializer=_init, initargs=(cache,)) as p:
        sk = dict(p.map(sketch, range(1, 10001), chunksize=20))
    inv = {}
    for u, h in sk.items():
        for v in h.tolist():
            inv.setdefault(v, []).append(u)
    cand = set()
    for us in inv.values():
        for i in range(len(us)):
            for j in range(i + 1, len(us)):
                cand.add((us[i], us[j]))
    out = []
    for a, b in sorted(cand):
        ha, hb = sk[a], sk[b]
        k = min(K, len(ha), len(hb))
        if k == 0:
            continue
        un = np.union1d(ha, hb)[:k]
        j = float((np.isin(un, ha, assume_unique=True) & np.isin(un, hb, assume_unique=True)).mean())
        if j >= 0.01:
            out.append([a, b, round(j, 4)])
    HERE.mkdir(exist_ok=True)
    (HERE / "dup_pairs.json").write_text(json.dumps(out))
    print(len(out), "linked pairs,", len({u for p in out for u in p[:2]}), "users")


def splits():
    pairs = json.loads((HERE / "dup_pairs.json").read_text())
    linked = sorted({u for a, b, _ in pairs for u in (a, b)})
    dump = lambda name, v: (HERE / f"{name}.json").write_text(json.dumps(v))  # noqa: E731
    dump("dup_users", linked)
    ls = set(linked)
    for fold, (lo, hi) in {"A": (5001, 10000), "B": (1, 5000)}.items():
        inside = lambda u: lo <= u <= hi  # noqa: E731
        cross = {a if inside(a) else b for a, b, _ in pairs if inside(a) != inside(b)}
        par = {}

        def find(x):
            while par.setdefault(x, x) != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        for a, b, j in pairs:
            if j >= 0.5 and inside(a) and inside(b):
                par[find(a)] = find(b)
        groups = {}
        for x in list(par):
            groups.setdefault(find(x), []).append(x)
        within = set()
        for g in groups.values():
            g = [u for u in g if u not in cross]
            within |= set(g) - {min(g)} if g else set()
        dump(f"exclude_{fold}", sorted(cross | within))
        # validation users: drawn once with seed 0 (fold A: the 200 users of the first experiments
        # minus the linked ones; fold B: 180 users drawn from the unlinked ones)
        pool = list(range(lo, hi + 1))
        if fold == "A":
            val = [u for u in sorted(np.random.default_rng(0).choice(pool, 200, replace=False).tolist()) if u not in ls]
        else:
            val = sorted(np.random.default_rng(0).choice([u for u in pool if u not in ls], 180, replace=False).tolist())
        dump(f"val_{fold}", val)
        print(f"fold {fold}: excluded {len(cross | within)} ({len(cross)} linked to the test half), validation {len(val)}")
    print("linked users", len(linked))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "splits"])
    ap.add_argument("--cache", default="../sota_data/raw", help="per-user arrays written by sota.prep")
    ap.add_argument("--processes", type=int, default=8)
    a = ap.parse_args()
    scan(a.cache, a.processes) if a.mode == "scan" else splits()
