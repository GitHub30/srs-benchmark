"""Recurrent recall predictor over a user's full chronological review stream."""

import torch
import torch.nn.functional as F
from torch import nn

from .data import F_CAT_IN, F_NUM_IN, KIND_LONG, KIND_SHORT
from .features import CAT_CARD

CAT_CARD_IN = CAT_CARD + [5]  # + previous review's rating (0 = none)
FB_DIM = 11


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
    def __init__(self, d=512, layers=2, d_in=384, dropout=0.0, emb=6, rnn="gru", fb=0):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, d_in=d_in, dropout=dropout, emb=emb, rnn=rnn, fb=fb)
        self.fb = fb
        self.register_buffer("mu", torch.zeros(F_NUM_IN))
        self.register_buffer("sd", torch.ones(F_NUM_IN))
        self.embs = nn.ModuleList(nn.Embedding(c, emb) for c in CAT_CARD_IN)
        f = F_NUM_IN + emb * F_CAT_IN
        self.inp = nn.Sequential(nn.Linear(f, d_in), nn.GELU(), nn.Linear(d_in, d_in), nn.GELU())
        self.drop = nn.Dropout(dropout)
        cls = nn.GRU if rnn == "gru" else nn.LSTM
        self.rnn = cls(d_in, d, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(d + d_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d // 2), nn.GELU(),
            nn.Linear(d // 2, 6),
        )  # fmt: skip
        if fb:
            # second stage: a recurrent layer that also sees how wrong the first stage
            # was on the previous review, and outputs a correction to it
            self.fb_in = nn.Sequential(nn.Linear(d + d_in + FB_DIM, fb), nn.GELU())
            self.rnn2 = nn.GRU(fb, fb, batch_first=True)
            self.head2 = nn.Sequential(nn.Linear(fb + d + d_in, d // 2), nn.GELU(), nn.Linear(d // 2, 6))
            nn.init.zeros_(self.head2[-1].weight)
            nn.init.zeros_(self.head2[-1].bias)

    def set_norm(self, mu, sd):
        self.mu.copy_(mu)
        self.sd.copy_(sd.clamp(min=1e-3))

    def forward(self, num, cat, state=None, rating=None, ldur=None, kind=None):
        """num [B,L,F] float, cat [B,L,Fc] long -> (out [B,L,6], state, first-stage out or None).

        out[..., 0] recall logit, out[..., 1:5] rating logits, out[..., 5] log-duration.
        With ``fb`` the answers (rating, ldur, kind) are needed too: the answer of review
        t-1 is compared with the first-stage prediction for t-1 and fed in at review t.
        """
        x = ((num.float() - self.mu) / self.sd).clamp(-8, 8)
        e = [emb(cat[..., i]) for i, emb in enumerate(self.embs)]
        z = self.drop(self.inp(torch.cat([x] + e, dim=-1)))
        if not self.fb:
            h, state = self.rnn(z, state)
            return self.head(torch.cat([self.drop(h), z], dim=-1)).float(), state, None
        st = state or {}
        h, sa = self.rnn(z, st.get("a"))
        hz = torch.cat([self.drop(h), z], dim=-1)
        o1 = self.head(hz).float()
        f = feedback(o1.detach(), rating, ldur, kind)
        prev = st["f"] if "f" in st else f.new_zeros(f.shape[0], FB_DIM)
        f_in = torch.cat([prev.unsqueeze(1), f[:, :-1]], dim=1)
        h2, sb = self.rnn2(self.fb_in(torch.cat([hz, f_in.to(hz.dtype)], dim=-1)), st.get("b"))
        out = o1 + self.head2(torch.cat([self.drop(h2), hz], dim=-1)).float()
        return out, {"a": sa, "b": sb, "f": f[:, -1]}, o1


def reset_state(state, reset):
    """Zero the recurrent state of lanes that start a new user; detach the rest."""
    if state is None:
        return None
    if isinstance(state, dict):
        return {k: reset_state(v, reset) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(reset_state(v, reset) for v in state)
    keep = (~reset).to(state.dtype)
    return state.detach() * (keep.view(1, -1, 1) if state.dim() == 3 else keep.view(-1, 1))
