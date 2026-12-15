"""Find which reviews the benchmark evaluates, per user.

Reproduces the benchmark's own row filtering (FSRS-6 features, no same-day
reviews, day-level intervals) and the 5-fold TimeSeriesSplit, and stores for
each user the ``review_th`` of every evaluated review together with the three
columns RMSE(bins) is binned on.

Usage: python -m sota.align --data ../anki-revlogs-10k --out ../sota_data/align --processes 4 --max-user 10000

With ``--short-secs`` it reproduces the evaluation set of the "with same-day reviews"
table instead (FSRS-6 features with ``--short --secs``).
"""

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

_cfg = None


def _config(data, short_secs=False):
    global _cfg
    if _cfg is None:
        argv = sys.argv
        sys.argv = [argv[0]]
        from config import Config, create_parser

        extra = ["--short", "--secs"] if short_secs else []
        args = create_parser().parse_args(["--algo", "FSRS-6", "--data", data, *extra])
        _cfg = Config(args)
        sys.argv = argv
    return _cfg


def align_user(task):
    data, out, uid, short_secs = task
    dst = Path(out) / f"{uid}.npz"
    if dst.exists():
        return uid, -1
    from features import create_features

    cfg = _config(data, short_secs)
    cols = ["card_id", "rating", "elapsed_days"] + (["elapsed_seconds"] if short_secs else [])
    df = pd.read_parquet(Path(data) / "revlogs" / f"user_id={uid}", columns=cols)
    try:
        df = create_features(df, config=cfg)
    except ValueError as err:
        if "No data after handling outliers" not in str(err):
            raise
        df = None
    if df is None or len(df) < 6:
        np.savez(dst, review_th=np.zeros(0, np.int32), bins=np.zeros((0, 3), np.int32))
        return uid, 0
    n = len(df)
    test = n // 6
    sel = slice(n - 5 * test, n)
    review_th = df["review_th"].to_numpy()[sel].astype(np.int32)
    assert (np.diff(review_th) > 0).all()
    bins = np.stack(
        [
            df["elapsed_days"].to_numpy()[sel],
            df["i"].to_numpy()[sel],
            df["rmse_bins_lapse"].to_numpy()[sel],
        ],
        axis=1,
    ).astype(np.int32)
    tmp = str(dst) + ".tmp.npz"
    np.savez(tmp, review_th=review_th, bins=bins)
    os.replace(tmp, dst)
    return uid, len(review_th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../anki-revlogs-10k")
    ap.add_argument("--out", default="../sota_data/align")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--min-user", type=int, default=1)
    ap.add_argument("--max-user", type=int, default=10000)
    ap.add_argument("--short-secs", action="store_true", help="eval set of the with-same-day-reviews table")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    tasks = [(a.data, a.out, u, a.short_secs) for u in range(a.min_user, a.max_user + 1)]
    total = 0
    with Pool(a.processes) as pool:
        for k, (uid, n) in enumerate(pool.imap_unordered(align_user, tasks, chunksize=4)):
            total += max(n, 0)
            if k % 500 == 0:
                print(k, uid, n, total, flush=True)
    print("done", total)


if __name__ == "__main__":
    main()
