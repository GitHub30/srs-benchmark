"""Second stage: an online calibrator on top of the network's saved logits.

The network never sees its own past errors.  This stage does: for every review it
receives running statistics of ``y - p`` over the user's *earlier* reviews
(``sota/calib.py``) and predicts a correction to the logit.  It is a small gradient
boosting model fitted on held-out users of the training half only.

  # fit on the validation users of a fold (their logits come from sota.predict --save-logits)
  python -m sota.calibrate fit --logits ../sota_data/predA_val/logits --users val_A.json \
      --align ../sota_data/align --out ../sota_data/calA_main.txt
  # apply to the test users
  python -m sota.calibrate apply --logits ../sota_data/predA/logits --users 1-5000 \
      --eval main=../sota_data/align:../sota_data/calA_main.txt --out ../sota_data/predA_cal
  # check on the validation users themselves that it helps (2-fold cross-validation over users)
  python -m sota.calibrate cv --logits ../sota_data/predA_val/logits --users val_A.json \
      --align ../sota_data/align --out -
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .calib import calib_features
from .common import load_align, summarize, user_metrics
from .data import KIND_LONG, KIND_NONE, KIND_SHORT, _new_mask, cached_raw
from .features import compute_features
from .train import parse_users

G = {}


def user_rows(uid):
    """(features, y, logit, bins) of the reviews of one user that belong to each eval set."""
    a = G["a"]
    f = Path(a.logits) / f"{uid}.npy"
    if not f.exists():
        return uid, None
    raw = cached_raw(a.data, uid, a.cache)
    lg = np.load(f).astype(np.float32)
    rating = raw["rating"]
    valid = (rating >= 1) & (rating <= 4)
    new = _new_mask(raw["card"], valid)
    kind = np.where(valid & ~new, np.where(raw["ed"] > 0, KIND_LONG, KIND_SHORT), KIND_NONE)
    X, _ = compute_features(raw)
    F = calib_features(raw, lg, kind, X)
    y = (rating > 1).astype(np.int8)
    out = {}
    for name, align in G["evals"].items():
        mask, bins = load_align(align, uid, len(lg))
        if mask.any():
            out[name] = (F[mask], y[mask], lg[mask], bins)
    return uid, out


def _apply_user(uid):
    import lightgbm as lgb

    if "boosters" not in G:
        G["boosters"] = {k: lgb.Booster(model_file=v) for k, v in G["models"].items()}
    uid, rows = user_rows(uid)
    res = {}
    for name, (F, y, lg, bins) in (rows or {}).items():
        z = lg.astype(np.float64) + G["boosters"][name].predict(F, raw_score=True, num_threads=1)
        res[name] = user_metrics(uid, y, 1.0 / (1.0 + np.exp(-z)), bins)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "apply", "cv"])
    ap.add_argument("--data", default="../anki-revlogs-10k")
    ap.add_argument("--cache", default="../sota_data/raw")
    ap.add_argument("--logits", required=True)
    ap.add_argument("--users", required=True)
    ap.add_argument("--align", default=None, help="fit: eval set whose reviews are used")
    ap.add_argument("--eval", nargs="*", default=[], help="apply: name=align_dir:model_file ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--cap", type=int, default=30000, help="fit: reviews sampled per user")
    ap.add_argument("--trees", type=int, default=150)
    a = ap.parse_args()
    G["a"] = a
    users = parse_users(a.users)
    if a.mode in ("fit", "cv"):
        import lightgbm as lgb

        G["evals"] = {"fit": a.align}
        rng = np.random.default_rng(0)
        data = {}
        with Pool(a.processes) as p:
            for uid, rows in p.imap_unordered(user_rows, users, chunksize=2):
                if rows:
                    data[uid] = rows["fit"]

        def fit(us):
            Xs, ys, ls = [], [], []
            for u in us:
                F, y, lg, _ = data[u]
                if len(y) > a.cap:
                    i = rng.choice(len(y), a.cap, replace=False)
                    F, y, lg = F[i], y[i], lg[i]
                Xs.append(F), ys.append(y), ls.append(lg)
            m = lgb.LGBMRegressor(
                objective="binary", n_estimators=a.trees, learning_rate=0.06, num_leaves=31, min_child_samples=500,
                subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=a.processes,
            )  # fmt: skip
            m.fit(np.concatenate(Xs), np.concatenate(ys), init_score=np.concatenate(ls))
            return m, sum(map(len, ys))

        us = sorted(data)
        if a.mode == "fit":
            m, n = fit(us)
            m.booster_.save_model(a.out)
            print("fitted on", len(us), "users", n, "reviews ->", a.out)
            return
        rng.shuffle(us)
        half = len(us) // 2
        base, cal = [], []
        for tr, te in ((us[:half], us[half:]), (us[half:], us[:half])):
            m, _ = fit(tr)
            for u in te:
                F, y, lg, bins = data[u]
                z = lg.astype(np.float64)
                base.append(user_metrics(u, y, 1.0 / (1.0 + np.exp(-z)), bins))
                cal.append(user_metrics(u, y, 1.0 / (1.0 + np.exp(-(z + m.predict(F, raw_score=True)))), bins))
        print("network   ", summarize(base))
        print("calibrated", summarize(cal))
        d = np.array([c["metrics"]["LogLoss"] - b["metrics"]["LogLoss"] for b, c in zip(base, cal)])
        print(f"users {len(d)}: log loss better for {100 * np.mean(d < 0):.0f}% of them, mean change {d.mean():+.5f}")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    G["evals"], G["models"] = {}, {}
    for e in a.eval:
        name, rest = e.split("=", 1)
        G["evals"][name], G["models"][name] = rest.split(":", 1)
    rows = {k: [] for k in G["evals"]}
    with Pool(a.processes) as p:
        for res in p.imap_unordered(_apply_user, users, chunksize=4):
            for k, r in res.items():
                rows[k].append(r)
    for name, rs in rows.items():
        rs.sort(key=lambda r: r["user"])
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        print(name, len(rs), "users", sum(r["size"] for r in rs), "reviews", summarize(rs), flush=True)


if __name__ == "__main__":
    main()
