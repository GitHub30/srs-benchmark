"""Score the language model's predictions against the network and simple baselines.

  python -m sota.llm.score --dir ../sota_data/llm --pred sota/llm --logits ../sota_data/final/A_test/logits \
      --extra "decision model=sota/llm/gemini_decision_2.json"
"""

import argparse
import glob
import json

import numpy as np
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="../sota_data/llm")
ap.add_argument("--pred", default="sota/llm", help="directory with pred_*.json")
ap.add_argument("--logits", required=True, help="logits of the network for the sampled users (sota.predict --save-logits)")
ap.add_argument("--extra", nargs="*", default=[], help="further predictors, as 'label=file.json' (item id -> probability)")
a_ = ap.parse_args()
D = a_.dir
lab = json.load(open(f"{D}/hidden/labels.json"))
pred = {}
for f in sorted(glob.glob(f"{a_.pred}/pred_*.json")):
    pred.update(json.load(open(f)))
ids = sorted(lab)
assert set(ids) == set(pred), (len(ids), len(pred))
y = np.array([lab[i]["y"] for i in ids], float)
usr = np.array([lab[i]["uid"] for i in ids])
cl = lambda p: np.clip(np.asarray(p, float), 0.01, 0.99)
lg = {u: np.load(f"{a_.logits}/{u}.npy").astype(np.float64) for u in np.unique(usr)}
P = {
    "language-model agent (reads each item)": cl([pred[i] for i in ids]),
    **{e.split("=", 1)[0]: cl([json.load(open(e.split("=", 1)[1]))[i] for i in ids]) for e in a_.extra},
    "StreamGRU (network, fold A model)": cl([1 / (1 + np.exp(-lg[lab[i]["uid"]][lab[i]["t"]])) for i in ids]),
    "user's retention at similar intervals": cl([lab[i]["ret_ivl"] for i in ids]),
    "user's retention so far": cl([lab[i]["ret_all"] for i in ids]),
    "constant 0.855 (base rate of the sample)": np.full(len(y), y.mean()),
}
ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
rng = np.random.default_rng(0)
print(f"{len(y)} reviews of {len(np.unique(usr))} users, recalled {y.mean():.3f}")
print(f"{'predictor':42s} LogLoss  (per-user mean)  AUC     mean p")
for k, p in P.items():
    pu = np.mean([ll(p)[usr == u].mean() for u in np.unique(usr)])
    print(f"{k:42s} {ll(p).mean():.4f}   {pu:.4f}          {roc_auc_score(y, p):.4f}  {p.mean():.3f}")
ref = "StreamGRU (network, fold A model)"
for k in P:
    if k == ref: continue
    d = ll(P[k]) - ll(P[ref])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    print(f"log loss, {k} minus StreamGRU: {d.mean():+.4f}  (95% bootstrap interval {np.percentile(bs, 2.5):+.4f} .. {np.percentile(bs, 97.5):+.4f})")
lgt = lambda p: np.log(p / (1 - p))
b = P[ref]
others = list(P)[: 1 + len(a_.extra)]
for k in others:
    a = P[k]
    print(f"{k}: correlation of its logits with StreamGRU's {np.corrcoef(lgt(a), lgt(b))[0, 1]:.3f}")
    for w in (0.25, 0.5):
        m = 1 / (1 + np.exp(-((1 - w) * lgt(b) + w * lgt(a))))
        print(f"  logit average with StreamGRU, weight {w} on it: LogLoss {ll(m).mean():.4f} AUC {roc_auc_score(y, m):.4f}")
for k in others[1:]:
    d = ll(P[k]) - ll(P[others[0]])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    print(f"log loss, {k} minus {others[0]}: {d.mean():+.4f}  (95% bootstrap interval {np.percentile(bs, 2.5):+.4f} .. {np.percentile(bs, 97.5):+.4f}); logit correlation {np.corrcoef(lgt(P[k]), lgt(P[others[0]]))[0, 1]:.3f}")
# calibration in 5 equally filled bins
for k in others + [ref]:
    a = P[k]
    q = np.quantile(a, [0, .2, .4, .6, .8, 1])
    print(f"calibration of {k} (mean predicted -> observed):", ", ".join(f"{a[(a >= q[i]) & (a <= q[i+1])].mean():.2f}->{y[(a >= q[i]) & (a <= q[i+1])].mean():.2f}" for i in range(5)))
