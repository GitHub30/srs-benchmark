"""Check that no feature of a review depends on that review's own answer or on later reviews.

For a few cut points ``t`` the log is truncated after review ``t`` and the answer of
review ``t`` (rating and answer time) is replaced; the features of reviews ``<= t``
must be bit-identical to those computed from the untouched full log.

  python -m sota.check_causal --data ../anki-revlogs-10k --users 1-20
"""

import argparse

import numpy as np

from .features import compute_features, load_user
from .train import parse_users


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../anki-revlogs-10k")
    ap.add_argument("--users", default="1-20")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    worst = 0.0
    for uid in parse_users(a.users):
        raw = load_user(a.data, uid)
        n = len(raw["card"])
        X, C = compute_features(raw)
        assert np.isfinite(X).all(), uid
        for cut in rng.integers(1, n, size=5):
            r2 = {k: v[: cut + 1].copy() for k, v in raw.items()}
            r2["rating"][cut] = 1 if raw["rating"][cut] != 1 else 3
            r2["dur"][cut] = 59999 - raw["dur"][cut]
            X2, C2 = compute_features(r2)
            d = float(np.abs(X2 - X[: cut + 1]).max())
            worst = max(worst, d)
            assert d == 0.0 and (C2 == C[: cut + 1]).all(), (uid, cut, d)
    print("ok: features are causal; max difference", worst)


if __name__ == "__main__":
    main()
