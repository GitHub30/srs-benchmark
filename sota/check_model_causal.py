"""Check that the network's prediction for review t ignores the answers of reviews >= t.

  python -m sota.check_model_causal --fb 64
"""

import argparse

import torch

import numpy as np

from .data import F_CAT_IN, F_NUM_IN, K_CARD, K_SIB, _hist_index
from .model import CAT_CARD_IN, Net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb", type=int, default=64)
    ap.add_argument("--att", type=int, default=0)
    ap.add_argument("--mem", type=int, default=0)
    ap.add_argument("--k-other", type=int, default=4)
    ap.add_argument("--k-card", type=int, default=16)
    ap.add_argument("--rd-layers", type=int, default=1)
    ap.add_argument("--mem-w", type=int, default=64, help="ring size; below 80 some records get overwritten")
    a = ap.parse_args()
    torch.manual_seed(0)
    net = Net(d=48, layers=2, d_in=32, fb=a.fb, att=a.att, d_att=32, mem=a.mem, d_read=24, mem_w=a.mem_w, k_other=a.k_other, k_card=a.k_card,
              rd_layers=a.rd_layers).eval()  # fmt: skip
    if a.fb and not a.att and not a.mem:  # the correction head starts at zero: give it weights so that it matters
        torch.nn.init.normal_(net.head2[-1].weight, std=0.5)
    B, L, t = 3, 40, 17
    num = torch.randn(B, 2 * L, F_NUM_IN)
    cat = torch.stack([torch.randint(0, c, (B, 2 * L)) for c in CAT_CARD_IN], -1)
    assert num.shape[-1] > net.fnum + 1  # the test model reads the first feature set only
    rating = torch.randint(1, 5, (B, 2 * L))
    ldur = torch.rand(B, 2 * L) * 3 + 7
    kind = torch.randint(0, 3, (B, 2 * L))
    ids = torch.cat([torch.randint(0, 9, (B, 2 * L, 4)), torch.arange(2 * L).expand(B, -1).unsqueeze(-1).repeat(1, 1, 2)], -1)
    ids[..., 1] = ids[..., 0] // 2  # two cards per note
    hist = torch.stack(
        [torch.from_numpy(_hist_index(ids[b, :, 0].numpy().astype(np.int32), ids[b, :, 1].numpy().astype(np.int32),
                                      0, 2 * L, K_CARD, K_SIB)) for b in range(B)]
    )  # fmt: skip
    assert bool((hist < torch.arange(2 * L).view(1, -1, 1)).all())  # pointers only reach earlier reviews

    def run(rating, ldur, kind, cuts=(L,)):
        # consecutive chunks, to cover the state carried across the boundaries
        outs, st, lo = [], None, 0
        for hi in list(cuts) + [2 * L]:
            sl = slice(lo, hi)
            o, st, _ = net(num[:, sl], cat[:, sl], st, rating[:, sl], ldur[:, sl], kind[:, sl], ids[:, sl], hist[:, sl])
            outs.append(o)
            lo = hi
        return torch.cat(outs, 1)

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
            assert (a.fb == 0 and a.att == 0 and a.mem == 0) == (after == 0.0), (cut, after)
            print(f"cut {cut}: change up to and including the cut {before}, after it {after:.3f}")
        if a.mem:  # the card memory must not depend on how the stream is cut into chunks
            for cuts in ((), (7, 31, 32, 55), (L,)):
                d = float((run(rating, ldur, kind, cuts) - base).abs().max())
                assert d < 1e-5, (cuts, d)
                print(f"chunks cut at {cuts}: difference {d:.1e}")
    print("ok: predictions do not depend on the answer of the same or a later review")


if __name__ == "__main__":
    main()
