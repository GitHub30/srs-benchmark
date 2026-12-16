"""Check that the network's prediction for review t ignores the answers of reviews >= t.

  python -m sota.check_model_causal --fb 64
"""

import argparse

import torch

from .data import F_CAT_IN, F_NUM_IN
from .model import CAT_CARD_IN, Net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb", type=int, default=64)
    ap.add_argument("--att", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0)
    net = Net(d=48, layers=2, d_in=32, fb=a.fb, att=a.att, d_att=32).eval()
    if a.fb and not a.att:  # the correction head starts at zero: give it weights so that it matters
        torch.nn.init.normal_(net.head2[-1].weight, std=0.5)
    B, L, t = 3, 40, 17
    num = torch.randn(B, 2 * L, F_NUM_IN)
    cat = torch.stack([torch.randint(0, c, (B, 2 * L)) for c in CAT_CARD_IN], -1)
    assert num.shape[-1] > net.fnum + 1  # the test model reads the first feature set only
    rating = torch.randint(1, 5, (B, 2 * L))
    ldur = torch.rand(B, 2 * L) * 3 + 7
    kind = torch.randint(0, 3, (B, 2 * L))
    ids = torch.cat([torch.randint(0, 9, (B, 2 * L, 4)), torch.arange(2 * L).expand(B, -1).unsqueeze(-1).repeat(1, 1, 2)], -1)

    def run(rating, ldur, kind):
        # two consecutive chunks, to cover the state carried across the boundary
        o1, st, _ = net(num[:, :L], cat[:, :L], None, rating[:, :L], ldur[:, :L], kind[:, :L], ids[:, :L])
        o2, _, _ = net(num[:, L:], cat[:, L:], st, rating[:, L:], ldur[:, L:], kind[:, L:], ids[:, L:])
        return torch.cat([o1, o2], 1)

    with torch.no_grad():
        base = run(rating, ldur, kind)
        for cut in (t, L - 1, L, L + 5):
            r2, d2, k2 = rating.clone(), ldur.clone(), kind.clone()
            r2[:, cut:] = 5 - r2[:, cut:]
            d2[:, cut:] += 1.0
            k2[:, cut:] = (k2[:, cut:] + 1) % 3
            alt = run(r2, d2, k2)
            before = float((alt[:, : cut + 1] - base[:, : cut + 1]).abs().max())
            after = float((alt[:, cut + 1 :] - base[:, cut + 1 :]).abs().max())
            assert before == 0.0, (cut, before)
            assert (a.fb == 0 and a.att == 0) == (after == 0.0), (cut, after)
            print(f"cut {cut}: change up to and including the cut {before}, after it {after:.3f}")
    print("ok: predictions do not depend on the answer of the same or a later review")


if __name__ == "__main__":
    main()
