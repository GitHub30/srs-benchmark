"""Score users with one or more trained checkpoints and write benchmark result files.

Every review of every requested user gets a prediction in a single pass over the
user's history; the benchmark's evaluation sets only decide which of those
predictions are scored.

  python -m sota.predict --ckpt ../sota_data/foldA/best.pt --users 1-5000 \
      --eval main=../sota_data/align short=../sota_data/align_short \
      --out ../sota_data/pred/foldA

writes ``<out>/main.jsonl`` and ``<out>/short.jsonl`` (one line per user) and, with
``--save-logits``, ``<out>/logits/<uid>.npy`` (float16 logit of every review).
Several ``--ckpt`` are averaged in logit space.  ``--from-logits DIR [DIR ...]`` skips
the model and averages previously saved logits instead.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import load_align, summarize, user_metrics
from .data import LaneBatcher, UserStream, cached_raw, make_loader
from .model import Net, reset_state
from .train import parse_users, run, to_dev


@torch.no_grad()
def stream_logits(models, loader, B, L, dev, amp):
    """Yield (uid, logits[n], y[n]) for every user, running full histories."""
    states, buf = [None] * len(models), {}
    for batch in LaneBatcher(loader, B, L):
        meta = batch["meta"]
        batch = to_dev(batch, dev)
        acc = 0
        for i, model in enumerate(models):
            states[i] = reset_state(states[i], batch["reset"])
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                out, states[i], _ = run(model, batch, states[i])
            acc = acc + out[..., 0].float()
        lg = (acc / len(models)).cpu().numpy()
        for b, u, pos, m in meta:
            buf.setdefault(u["uid"], []).append(lg[b, :m].copy())
            if pos + m >= len(u["kind"]):
                yield u["uid"], np.concatenate(buf.pop(u["uid"])), (u["rating"].numpy() > 1).astype(np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../anki-revlogs-10k")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--from-logits", nargs="*", default=[])
    ap.add_argument("--users", required=True)
    ap.add_argument("--eval", nargs="+", default=["main=../sota_data/align"], help="name=align_dir ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-logits", action="store_true")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--L", type=int, default=0, help="chunk length (default: 4096, or the training length for attention models)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mem-w", type=int, default=0, help="card memory: reviews kept per user (default: as trained)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.save_logits:
        (out / "logits").mkdir(exist_ok=True)
    evals = dict(e.split("=", 1) for e in a.eval)
    users = parse_users(a.users)

    if a.from_logits:

        def gen():
            for uid in users:
                fs = [Path(d) / f"{uid}.npy" for d in a.from_logits]
                if not all(f.exists() for f in fs):
                    continue
                lg = np.mean([np.load(f).astype(np.float32) for f in fs], axis=0)
                yield uid, lg, (cached_raw(a.data, uid, a.cache)["rating"] > 1).astype(np.int8)

        it = gen()
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = []
        for c in a.ckpt:
            ck = torch.load(c, map_location=dev)
            m = Net(**ck["cfg"]).to(dev)
            m.load_state_dict(ck["model"])
            if a.mem_w:
                m.mem_w = a.mem_w
            models.append(m.eval())
            if m.att and not a.L:
                a.L = ck.get("L", 512)
        a.L = a.L or 4096
        loader = make_loader(UserStream(a.data, users, cache_dir=a.cache), a.workers)
        it = stream_logits(models, loader, a.B, a.L, dev, dev.type == "cuda")

    rows = {k: [] for k in evals}
    for uid, lg, y in it:
        if a.save_logits:
            np.save(out / "logits" / f"{uid}.npy", lg.astype(np.float16))
        p = 1.0 / (1.0 + np.exp(-lg.astype(np.float64)))
        for name, d in evals.items():
            mask, bins = load_align(d, uid, len(y))
            if mask.any():
                rows[name].append(user_metrics(uid, y[mask], p[mask], bins))
    for name in evals:
        rs = sorted(rows[name], key=lambda r: r["user"])
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        print(name, len(rs), "users", sum(r["size"] for r in rs), "reviews", summarize(rs), flush=True)


if __name__ == "__main__":
    main()
