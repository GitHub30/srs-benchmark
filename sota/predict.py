"""Score users with a trained checkpoint and write a benchmark result file.

  python -m sota.predict --ckpt ../sota_data/foldA/best.pt --users 1-5000 \
      --result result/NAME.jsonl --pred ../sota_data/pred/foldA
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import summarize, user_metrics
from .data import UserStream, make_loader
from .model import Net
from .train import parse_users, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../anki-revlogs-10k")
    ap.add_argument("--align", default="../sota_data/align")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--users", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--pred", default=None, help="directory for raw per-user predictions")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev)
    model = Net(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    users = parse_users(a.users)
    loader = make_loader(UserStream(a.data, users, align_dir=a.align, cache_dir=a.cache), a.workers)
    res = predict(model, loader, a.B, a.L, dev, dev.type == "cuda")
    if a.pred:
        Path(a.pred).mkdir(parents=True, exist_ok=True)
    rows = []
    for uid in sorted(res):
        y, p, bins = res[uid]
        if a.pred:
            np.save(Path(a.pred) / f"{uid}.npy", p.astype(np.float32))
        if len(y):
            rows.append(user_metrics(uid, y, p, bins))
    Path(a.result).parent.mkdir(parents=True, exist_ok=True)
    with open(a.result, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "users", sum(r["size"] for r in rows), "reviews", summarize(rows))


if __name__ == "__main__":
    main()
