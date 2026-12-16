"""Merge the two folds into benchmark result files and compare them with a reference.

  python -m sota.report --dirs ../sota_data/final/A_cal ../sota_data/final/B_cal --name StreamGRU \
      --ref main=result/RWKV-P.jsonl short=result/RWKV-P-short-secs.jsonl

writes result/<name>.jsonl (evaluation set "main") and result/<name>-short-secs.jsonl ("short"),
then prints the unweighted mean over users of every metric, for all users and for the users
without a near-duplicate elsewhere in the dataset (sota/splits/dup_users.json).  Next to the
reference it prints the mean per-user difference with its 99% confidence half-width (normal
approximation over users) and the share of users for whom this model is the better one.
"""

import argparse
import json
from pathlib import Path

import numpy as np

SUFFIX = {"main": "", "short": "-short-secs"}
KEYS = ("LogLoss", "RMSE(bins)", "AUC")


def load(path):
    return {r["user"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def table(mine, ref, users):
    out = {}
    for k in KEYS:
        a = np.array([mine[u]["metrics"][k] if mine[u]["metrics"][k] is not None else np.nan for u in users], float)
        row = {"mean": float(np.nanmean(a))}
        if ref is not None:
            b = np.array([ref[u]["metrics"][k] if ref[u]["metrics"][k] is not None else np.nan for u in users], float)
            ok = np.isfinite(a) & np.isfinite(b)
            better = a[ok] > b[ok] if k == "AUC" else a[ok] < b[ok]
            d = a[ok] - b[ok]
            row.update(ref=float(np.nanmean(b)), diff=float(d.mean()), better=float(better.mean()),
                       ci=float(2.576 * d.std(ddof=1) / np.sqrt(len(d))))
        out[k] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="one prediction directory per fold")
    ap.add_argument("--name", default=None, help="write result/<name>*.jsonl")
    ap.add_argument("--result", default="result")
    ap.add_argument("--ref", nargs="*", default=[], help="set=reference result file ...")
    ap.add_argument("--dups", default=str(Path(__file__).parent / "splits" / "dup_users.json"))
    a = ap.parse_args()
    refs = dict(r.split("=", 1) for r in a.ref)
    dups = set(json.loads(Path(a.dups).read_text()))
    for s, suffix in SUFFIX.items():
        mine = {}
        for d in a.dirs:
            f = Path(d) / f"{s}.jsonl"
            if f.exists():
                mine.update(load(f))
        if not mine:
            continue
        if a.name:
            with open(Path(a.result) / f"{a.name}{suffix}.jsonl", "w") as f:
                for u in sorted(mine):
                    f.write(json.dumps(mine[u]) + "\n")
        ref = load(refs[s]) if s in refs else None
        users = sorted(u for u in mine if ref is None or u in ref)
        print(f"== {s}: {len(mine)} users, {sum(r['size'] for r in mine.values())} reviews")
        for tag, us in (("all users", users), ("no near-duplicates", [u for u in users if u not in dups])):
            t = table(mine, ref, us)
            line = f"  {tag:18s} n={len(us):5d}"
            for k in KEYS:
                r = t[k]
                line += f" | {k} {r['mean']:.5f}"
                if ref is not None:
                    line += f" (ref {r['ref']:.5f}, {r['diff']:+.5f}±{r['ci']:.5f}, better for {100 * r['better']:.0f}%)"
            print(line)


if __name__ == "__main__":
    main()
