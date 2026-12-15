"""Cache every user's raw arrays as .npz so training does not re-read parquet.

  python -m sota.prep --data ../anki-revlogs-10k --cache ../sota_data/raw --processes 12
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

from .data import cached_raw


def _one(t):
    data, cache, uid = t
    try:
        return len(cached_raw(data, uid, cache)["card"])
    except FileNotFoundError:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../anki-revlogs-10k")
    ap.add_argument("--cache", default="../sota_data/raw")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--max-user", type=int, default=10000)
    a = ap.parse_args()
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    with Pool(a.processes) as pool:
        ns = pool.map(_one, [(a.data, a.cache, u) for u in range(1, a.max_user + 1)], chunksize=8)
    print("users", sum(n > 0 for n in ns), "reviews", sum(ns))


if __name__ == "__main__":
    main()
