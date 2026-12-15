"""Shared helpers: eval-set loading and the benchmark's per-user metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error


def load_align(align_dir, uid, n):
    """Return (eval_mask[n], bins[n_eval, 3]) for one user."""
    z = np.load(Path(align_dir) / f"{uid}.npz")
    mask = np.zeros(n, np.bool_)
    mask[z["review_th"] - 1] = True
    return mask, z["bins"]


def _bin_lut(x, f):
    u, inv = np.unique(x, return_inverse=True)
    return np.array([f(v) for v in u])[inv]


def rmse_bins(y, p, bins):
    """Same binning as ``utils.rmse_matrix`` (elapsed_days, i, lapses)."""
    dt = _bin_lut(bins[:, 0], lambda x: round(2.48 * np.power(3.62, np.floor(np.log(max(x, 1e-6)) / np.log(3.62))), 2))
    i = _bin_lut(bins[:, 1], lambda x: round(1.99 * np.power(1.89, np.floor(np.log(x) / np.log(1.89))), 0))
    lp = _bin_lut(bins[:, 2], lambda x: round(1.65 * np.power(1.73, np.floor(np.log(x) / np.log(1.73))), 0) if x != 0 else 0)
    tmp = pd.DataFrame({"dt": dt, "i": i, "lp": lp, "y": y, "p": p, "w": 1})
    tmp = tmp.groupby(["dt", "i", "lp"]).agg({"y": "mean", "p": "mean", "w": "sum"}).reset_index()
    return root_mean_squared_error(tmp["y"], tmp["p"], sample_weight=tmp["w"])


def user_metrics(uid, y, p, bins):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    try:
        auc = round(float(roc_auc_score(y, p)), 6) if 0 < y.sum() < len(y) else None
    except ValueError:
        auc = None
    return {
        "metrics": {
            "RMSE": round(float(root_mean_squared_error(y, p)), 6),
            "LogLoss": round(float(log_loss(y, p, labels=[0, 1])), 6),
            "RMSE(bins)": round(float(rmse_bins(y, p, bins)), 6),
            "AUC": auc,
        },
        "user": int(uid),
        "size": int(len(y)),
    }


def summarize(rows):
    """Unweighted mean over users, as in the README tables."""
    out = {}
    for k in ("LogLoss", "RMSE(bins)", "AUC"):
        v = [r["metrics"][k] for r in rows if r["metrics"][k] is not None and np.isfinite(r["metrics"][k])]
        out[k] = float(np.mean(v))
    return out
