"""Recurrent recall predictor over a user's full chronological review stream."""

import torch
import torch.nn.functional as F
from torch import nn

from .data import F_CAT_IN, F_NUM_IN, K_CARD, K_SIB, KIND_LONG, KIND_SHORT
from .features import CAT_CARD

CAT_CARD_IN = CAT_CARD + [5]  # + previous review's rating (0 = none)
FB_DIM = 11
# --- attention memory: what a past review looked like and how it went
CODE_BITS = 16
N_CODE = 6 * CODE_BITS  # card, note, deck, preset, card//16, card//256
PERIODS_DAY = (3.0, 7.0, 30.0, 100.0, 365.0, 3650.0)
PERIODS_T = (16.0, 128.0, 1024.0, 8192.0, 65536.0)
N_TIME = 2 * (len(PERIODS_DAY) + len(PERIODS_T))
N_ANS = 8  # rating one-hot, log-duration, kind one-hot


def id_codes(ids):
    """Pseudo-random +-1 codes of the card / note / deck / preset of each review (and of two
    coarser blocks of neighbouring card ids), so that attention can match "same card",
    "same note", ... exactly.  ids [B,L,>=4] int -> [B,L,N_CODE]."""
    x = ids[..., :4].long()
    card = x[..., 0]
    parts = torch.stack([x[..., 0], x[..., 1], x[..., 2], x[..., 3], card // 16, card // 256], -1)
    salt = torch.arange(1, 7, device=ids.device) * 0x9E3779B1
    h = (parts + 1) * 0x1E3779B97F4A7C15 + salt
    h = h ^ (h >> 31)
    h = h * 0x3F58476D1CE4E5B9
    h = h ^ (h >> 29)
    bits = (h.unsqueeze(-1) >> torch.arange(CODE_BITS, device=ids.device)) & 1
    return (bits.float() * 2 - 1).flatten(-2) * 0.25


def time_codes(ids):
    """Sinusoids of the day number and of the review index: ids [B,L,6] -> [B,L,N_TIME]."""
    day, t = ids[..., 4].float().unsqueeze(-1), ids[..., 5].float().unsqueeze(-1)
    a = day * (6.283185307179586 / torch.tensor(PERIODS_DAY, device=ids.device))
    b = t * (6.283185307179586 / torch.tensor(PERIODS_T, device=ids.device))
    return torch.cat([a.sin(), a.cos(), b.sin(), b.cos()], -1)


def answer_feats(rating, ldur, kind):
    return torch.cat([F.one_hot(rating - 1, 4).float(), (ldur.float() - 9.0).unsqueeze(-1), F.one_hot(kind.long(), 3).float()], -1)


def feedback(o, rating, ldur, kind):
    """What the first-stage prediction ``o`` got wrong on each review, once its answer is known.

    o [B,L,6] float, rating [B,L] long in 1..4, ldur [B,L], kind [B,L] -> [B,L,FB_DIM]
    """
    is_long = (kind == KIND_LONG).float()
    is_short = (kind == KIND_SHORT).float()
    scored = (is_long + is_short).unsqueeze(-1)
    y = (rating > 1).float()
    r = y - torch.sigmoid(o[..., 0])
    nll = F.binary_cross_entropy_with_logits(o[..., 0], y, reduction="none").clamp(max=6.0)
    rr = F.one_hot(rating - 1, 4).float() - torch.softmax(o[..., 1:5], -1)
    rd = (ldur.float() - 9.0 - o[..., 5]).clamp(-4, 4).unsqueeze(-1)
    lead = torch.stack([is_long, is_short, r * is_long, r * is_short, nll * is_long, nll * is_short], -1)
    return torch.cat([lead, rr * scored, rd * scored], -1)


class Net(nn.Module):
    def __init__(self, d=512, layers=2, d_in=384, dropout=0.0, emb=6, rnn="gru", fb=0, att=0, heads=4, d_att=256,
                 fnum=166, fcat=16, mem=0, d_read=256, mem_w=131072, ahead=0, k_other=K_SIB,
                 k_card=16, rd_layers=1):  # fmt: skip
        super().__init__()
        self.cfg = dict(d=d, layers=layers, d_in=d_in, dropout=dropout, emb=emb, rnn=rnn, fb=fb, att=att, heads=heads,
                        d_att=d_att, fnum=fnum, fcat=fcat, mem=mem, d_read=d_read, mem_w=mem_w, ahead=ahead,
                        k_other=k_other, k_card=k_card, rd_layers=rd_layers)  # fmt: skip
        self.fb, self.att, self.heads = fb, att, heads
        self.mem, self.mem_w, self.ahead, self.k_other, self.k_card = mem, mem_w, ahead, k_other, k_card
        # the model reads the first `fnum` numeric / `fcat` categorical features (features added
        # later sit behind them) plus the previous review's duration / rating in the last column
        self.fnum, self.fcat = fnum, fcat
        self.register_buffer("mu", torch.zeros(fnum + 1))
        self.register_buffer("sd", torch.ones(fnum + 1))
        cards = CAT_CARD_IN[:fcat] + CAT_CARD_IN[-1:]
        self.embs = nn.ModuleList(nn.Embedding(c, emb) for c in cards)
        f = fnum + 1 + emb * (fcat + 1)
        self.inp = nn.Sequential(nn.Linear(f, d_in), nn.GELU(), nn.Linear(d_in, d_in), nn.GELU())
        self.drop = nn.Dropout(dropout)
        cls = nn.GRU if rnn == "gru" else nn.LSTM
        if att:
            # recurrent layer -> attention over the last `att` answered reviews -> recurrent layer
            dc = d + d_in + N_CODE + N_TIME
            self.g1 = nn.GRU(d_in, d, batch_first=True)
            self.q = nn.Linear(dc, d_att)
            self.k = nn.Linear(dc + N_ANS, d_att)
            self.v = nn.Linear(dc + N_ANS, d_att)
            self.o = nn.Sequential(nn.Linear(d_att, d_att), nn.GELU())
            self.g2 = nn.GRU(d + d_att, d, batch_first=True)
        elif mem:
            # recurrent layer -> a record of every answered review (what the model expected, what
            # happened) -> each review reads the records of the earlier reviews of its card and
            # of its sibling cards -> recurrent layer
            self.g1 = nn.GRU(d_in, d, batch_first=True)
            self.head1 = nn.Sequential(nn.Linear(d + d_in, d // 2), nn.GELU(), nn.Linear(d // 2, 6))
            self.rec = nn.Linear(d + d_in + N_ANS + FB_DIM, mem)
            self.rd = nn.GRU(mem + 3, d_read, num_layers=rd_layers, batch_first=True)
            self.sib = nn.Sequential(nn.Linear(k_other * (mem + 3), d_read // 2), nn.GELU())
            self.g2 = nn.GRU(d + d_read + d_read // 2, d, batch_first=True)
        else:
            self.rnn = cls(d_in, d, num_layers=layers, batch_first=True, dropout=dropout)
        extra = d_att if att else (d_read + d_read // 2 if mem else 0)
        self.head = nn.Sequential(
            nn.Linear(d + d_in + extra, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d // 2),
            nn.GELU(), nn.Linear(d // 2, 6),
        )  # fmt: skip
        if ahead:
            # training-only task: from what is known right after a review was answered, predict
            # the result of the card's next review, given how much later that review happens
            self.ahead_head = nn.Sequential(
                nn.Linear((mem if mem else d + d_in + N_ANS) + 3, d // 2), nn.GELU(), nn.Linear(d // 2, 5)
            )
        if fb:
            # second stage: a recurrent layer that also sees how wrong the first stage
            # was on the previous review, and outputs a correction to it
            self.fb_in = nn.Sequential(nn.Linear(d + d_in + FB_DIM, fb), nn.GELU())
            self.rnn2 = nn.GRU(fb, fb, batch_first=True)
            self.head2 = nn.Sequential(nn.Linear(fb + d + d_in, d // 2), nn.GELU(), nn.Linear(d // 2, 6))
            nn.init.zeros_(self.head2[-1].weight)
            nn.init.zeros_(self.head2[-1].bias)

    def _cols(self, a, n):
        return a if a.shape[-1] == n + 1 else torch.cat([a[..., :n], a[..., -1:]], -1)

    def set_norm(self, mu, sd):
        self.mu.copy_(self._cols(mu, self.fnum))
        self.sd.copy_(self._cols(sd, self.fnum).clamp(min=1e-3))

    def _attend(self, h, z, st, rating, ldur, kind, ids):
        """Every review looks up earlier answered reviews of the same user: the ones before
        it in this chunk plus a memory of the last ``att`` reviews carried between chunks."""
        B, L, M, H = h.shape[0], h.shape[1], self.att, self.heads
        ctx = torch.cat([h, z, id_codes(ids).to(h.dtype), time_codes(ids).to(h.dtype)], -1)
        rec = torch.cat([ctx, answer_feats(rating, ldur, kind).to(h.dtype)], -1)
        q, k, v = self.q(ctx), self.k(rec), self.v(rec)
        D = q.shape[-1]
        if "mk" in st:
            mk, mv, mm = st["mk"].to(k.dtype), st["mv"].to(k.dtype), st["mm"]
        else:
            mk, mv, mm = k.new_zeros(M, B, D), k.new_zeros(M, B, D), k.new_zeros(B, M)
        null = k.new_zeros(B, 1, D)  # always available, so that no row of the mask is empty
        K = torch.cat([null, mk.transpose(0, 1), k], 1)
        V = torch.cat([null, mv.transpose(0, 1), v], 1)
        tri = torch.ones(L, L, dtype=torch.bool, device=h.device).tril(-1)  # strictly earlier reviews
        ok = torch.cat([tri.new_ones(B, L, 1), (mm > 0.5).unsqueeze(1).expand(B, L, M), tri.unsqueeze(0).expand(B, L, L)], 2)
        split = lambda a: a.view(B, a.shape[1], H, D // H).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(split(q), split(K), split(V), attn_mask=ok.unsqueeze(1))
        a = self.o(a.transpose(1, 2).reshape(B, L, D))
        mem = {
            "mk": torch.cat([mk, k.detach().transpose(0, 1)], 0)[-M:],
            "mv": torch.cat([mv, v.detach().transpose(0, 1)], 0)[-M:],
            "mm": torch.cat([mm, mm.new_ones(B, L)], 1)[:, -M:],
        }
        return a, mem

    def _read(self, rec, st, ids, hist):
        """Card memory.  ``rec`` [B,L,D] is the record of every review of this chunk; records of
        earlier chunks live in a per-lane ring buffer addressed by the review's position in the
        user's stream.  ``hist`` [B,L,K] points at the earlier reviews each review may read."""
        KC, KO = self.k_card, self.k_other  # own card (most recent first), then siblings / neighbours
        hist = torch.cat([hist[:, :, :KC], hist[:, :, K_CARD : K_CARD + KO]], 2).long()
        B, L, K = hist.shape
        D, W = rec.shape[-1], self.mem_w
        idx, day = ids[..., 5].long(), ids[..., 4].long()
        if "bank" in st:
            bank, bidx, bday = st["bank"], st["bidx"], st["bday"]
        else:  # slot W collects the writes of padded positions
            bank = rec.new_zeros(B, W + 1, D)
            bidx = idx.new_full((B, W + 1), -1)
            bday = idx.new_zeros(B, W + 1)
        has = hist >= 0
        inc = has & (hist >= idx[:, :1].unsqueeze(-1))  # the record is in this chunk
        gc = hist.clamp(min=0)
        di = (idx.unsqueeze(-1) - gc).clamp(min=0)
        in_bank = has & ~inc & (bidx.gather(1, (gc % W).view(B, L * K)).view(B, L, K) == gc)
        # a record more than W reviews back may or may not have been overwritten, depending on
        # where the chunks start: never use it, so that the result does not depend on chunking
        ok = (inc | in_bank) & (di <= W)
        # only the readable records are fetched (a small part of all pointers)
        bi, li, ki = ok.nonzero(as_tuple=True)
        g, own = gc[bi, li, ki], inc[bi, li, ki]
        lc, slot = (g - idx[bi, 0]).clamp(0, L - 1), g % W
        R = torch.where(own.unsqueeze(-1), rec[bi, lc], bank[bi, slot].to(rec.dtype))
        dd = (day[bi, li] - torch.where(own, day[bi, lc], bday[bi, slot])).clamp(min=0).float()
        tf = torch.stack([torch.log1p(dd) / 8.0, torch.log1p(di[bi, li, ki].float()) / 12.0], -1).to(rec.dtype)
        x = torch.cat([R, tf, tf.new_ones(len(bi), 1)], -1)
        # the card's own history, oldest first, summarised by a small recurrent reader.  The
        # readable records of a card are always its most recent ones (a prefix of the pointer
        # list), so only those steps are run: reviews without any are skipped altogether.
        e_card = rec.new_zeros(B * L, self.rd.hidden_size)
        n_ok = ok[:, :, :KC].sum(-1).view(B * L)
        sel = (n_ok > 0).nonzero().squeeze(-1)
        if len(sel):
            n_sel, perm = n_ok[sel].sort(descending=True)  # the packed layout wants longest first
            rank = torch.zeros_like(n_ok).index_copy(0, sel[perm], torch.arange(len(sel), device=rec.device))
            sizes = (n_sel.unsqueeze(0) > torch.arange(int(n_sel[0]), device=rec.device).unsqueeze(1)).sum(1)
            cm = ki < KC
            seq = bi[cm] * L + li[cm]
            step = n_ok[seq] - 1 - ki[cm]  # 0 = the oldest readable review of the card
            at = (sizes.cumsum(0) - sizes)[step] + rank[seq]
            data = x.new_zeros(len(at), D + 3).index_copy(0, at, x[cm])
            h = self.rd(nn.utils.rnn.PackedSequence(data, sizes.cpu()))[1][-1]
            e_card = e_card.index_copy(0, sel[perm], h.to(e_card.dtype))
        e_card = e_card.view(B, L, -1)
        om = ki >= KC
        others = x.new_zeros(B, L, KO, D + 3).index_put((bi[om], li[om], ki[om] - KC), x[om])
        e_sib = self.sib(others.view(B, L, KO * (D + 3)))
        with torch.no_grad():
            # of a chunk longer than the ring only the last W records can stay: write just those,
            # so that no slot is written twice in one call (the order would be undefined on a GPU)
            keep = (idx >= 0) & (idx > idx.max(1, keepdim=True).values - W)
            w = torch.where(keep, idx % W, torch.full_like(idx, W))
            ex = w.unsqueeze(-1).expand(-1, -1, D)
            bank.scatter_(1, ex, rec.detach().to(bank.dtype))
            bidx.scatter_(1, w, idx)
            bday.scatter_(1, w, day)
        return torch.cat([e_card, e_sib], -1), {"bank": bank, "bidx": bidx, "bday": bday}

    def _ahead(self, u, nxt_d):
        d = nxt_d.to(u.dtype)
        dt = torch.cat([d[..., :1] / 8.0, d[..., 1:] / 16.0, (d[..., :1] == 0).to(u.dtype)], -1)
        return self.ahead_head(torch.cat([u, dt], -1)).float()

    def forward(self, num, cat, state=None, rating=None, ldur=None, kind=None, ids=None, hist=None, nxt_d=None):
        """num [B,L,F] float, cat [B,L,Fc] long -> (out [B,L,6], state, aux).

        out[..., 0] recall logit, out[..., 1:5] rating logits, out[..., 5] log-duration.
        With ``fb``, ``att`` or ``mem`` the answers (rating, ldur, kind) are needed too; they
        only ever reach the predictions of *later* reviews (see sota/check_model_causal.py).
        ``aux`` holds training-only outputs: "o1" (first-stage prediction) and, when ``nxt_d``
        (time until the card's next review) is given, "ahead" (prediction of that review).
        """
        aux = {}
        do_ahead = self.ahead and nxt_d is not None
        num, cat = self._cols(num, self.fnum), self._cols(cat, self.fcat)
        x = ((num.float() - self.mu) / self.sd).clamp(-8, 8)
        e = [emb(cat[..., i]) for i, emb in enumerate(self.embs)]
        z = self.drop(self.inp(torch.cat([x] + e, dim=-1)))
        if self.att:
            st = state or {}
            h1, s1 = self.g1(z, st.get("g1"))
            a, mem = self._attend(h1, z, st, rating, ldur, kind, ids)
            h2, s2 = self.g2(torch.cat([h1, a], dim=-1), st.get("g2"))
            out = self.head(torch.cat([self.drop(h2), z, a], dim=-1)).float()
            return out, {"g1": s1, "g2": s2, **mem}, aux
        if self.mem:
            st = state or {}
            h1, s1 = self.g1(z, st.get("g1"))
            hz = torch.cat([self.drop(h1), z], dim=-1)
            o1 = self.head1(hz).float()
            ans = torch.cat([answer_feats(rating, ldur, kind), feedback(o1.detach(), rating, ldur, kind)], -1)
            rec = torch.tanh(self.rec(torch.cat([hz, ans.to(hz.dtype)], dim=-1)))
            e, bank = self._read(rec, st, ids, hist)
            h2, s2 = self.g2(torch.cat([h1, e], dim=-1), st.get("g2"))
            out = self.head(torch.cat([self.drop(h2), z, e], dim=-1)).float()
            aux["o1"] = o1
            if do_ahead:  # the record alone has to carry what the card's next review needs
                aux["ahead"] = self._ahead(rec, nxt_d)
            return out, {"g1": s1, "g2": s2, **bank}, aux
        if not self.fb:
            h, state = self.rnn(z, state)
            hz = torch.cat([self.drop(h), z], dim=-1)
            if do_ahead:
                aux["ahead"] = self._ahead(torch.cat([hz, answer_feats(rating, ldur, kind).to(hz.dtype)], -1), nxt_d)
            return self.head(hz).float(), state, aux
        st = state or {}
        h, sa = self.rnn(z, st.get("a"))
        hz = torch.cat([self.drop(h), z], dim=-1)
        o1 = self.head(hz).float()
        f = feedback(o1.detach(), rating, ldur, kind)
        prev = st["f"] if "f" in st else f.new_zeros(f.shape[0], FB_DIM)
        f_in = torch.cat([prev.unsqueeze(1), f[:, :-1]], dim=1)
        h2, sb = self.rnn2(self.fb_in(torch.cat([hz, f_in.to(hz.dtype)], dim=-1)), st.get("b"))
        out = o1 + self.head2(torch.cat([self.drop(h2), hz], dim=-1)).float()
        aux["o1"] = o1
        return out, {"a": sa, "b": sb, "f": f[:, -1]}, aux


def reset_state(state, reset):
    """Zero the recurrent state of lanes that start a new user; detach the rest."""
    if state is None:
        return None
    if isinstance(state, dict):
        out = {}
        for k, v in state.items():
            if k == "bidx":  # card memory: forget the previous user's records
                v[reset] = -1
            out[k] = v if k in ("bank", "bidx", "bday") else reset_state(v, reset)
        return out
    if isinstance(state, tuple):
        return tuple(reset_state(v, reset) for v in state)
    keep = (~reset).to(state.dtype)
    return state.detach() * (keep.view(1, -1, 1) if state.dim() == 3 else keep.view(-1, 1))
