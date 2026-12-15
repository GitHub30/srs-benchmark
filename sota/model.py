"""Recurrent recall predictor over a user's full chronological review stream."""

import torch
from torch import nn

from .data import F_CAT_IN, F_NUM_IN
from .features import CAT_CARD

CAT_CARD_IN = CAT_CARD + [5]  # + previous review's rating (0 = none)


class Net(nn.Module):
    def __init__(self, d=512, layers=2, d_in=384, dropout=0.0, emb=6, rnn="gru"):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, d_in=d_in, dropout=dropout, emb=emb, rnn=rnn)
        self.register_buffer("mu", torch.zeros(F_NUM_IN))
        self.register_buffer("sd", torch.ones(F_NUM_IN))
        self.embs = nn.ModuleList(nn.Embedding(c, emb) for c in CAT_CARD_IN)
        f = F_NUM_IN + emb * F_CAT_IN
        self.inp = nn.Sequential(nn.Linear(f, d_in), nn.GELU(), nn.Linear(d_in, d_in), nn.GELU())
        cls = nn.GRU if rnn == "gru" else nn.LSTM
        self.rnn = cls(d_in, d, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(d + d_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d // 2), nn.GELU(),
            nn.Linear(d // 2, 6),
        )  # fmt: skip

    def set_norm(self, mu, sd):
        self.mu.copy_(mu)
        self.sd.copy_(sd.clamp(min=1e-3))

    def forward(self, num, cat, state=None):
        """num [B,L,F] float, cat [B,L,Fc] long -> (out [B,L,6], state).

        out[..., 0] recall logit, out[..., 1:5] rating logits, out[..., 5] log-duration.
        """
        x = ((num.float() - self.mu) / self.sd).clamp(-8, 8)
        e = [emb(cat[..., i]) for i, emb in enumerate(self.embs)]
        z = self.inp(torch.cat([x] + e, dim=-1))
        h, state = self.rnn(z, state)
        return self.head(torch.cat([h, z], dim=-1)).float(), state


def reset_state(state, reset):
    """Zero the recurrent state of lanes that start a new user; detach the rest."""
    if state is None:
        return None
    keep = (~reset).to(state[0].dtype if isinstance(state, tuple) else state.dtype).view(1, -1, 1)
    if isinstance(state, tuple):
        return tuple(s.detach() * keep for s in state)
    return state.detach() * keep
