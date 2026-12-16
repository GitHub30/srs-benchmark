"""Train the recurrent recall predictor on one group of users.

Example (fold A: train on users 5001-10000, test later on 1-5000):
  python -m sota.train --train 5001-10000 --val-n 100 --out ../sota_data/foldA
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import summarize, user_metrics
from .data import KIND_LONG, KIND_SHORT, LaneBatcher, UserStream, build_user, lane_batches, make_loader
from .features import F_CAT, F_NUM
from .model import Net, reset_state

TARGETS = ("rating", "ldur", "kind")


def run(model, batch, state, train=False):
    return model(batch["num"], batch["cat"].long(), state, batch["rating"].long(), batch["ldur"], batch["kind"],
                 batch["ids"], batch["hist"], batch["nxt_d"] if train else None)  # fmt: skip


def parse_users(s):
    if s.endswith(".json"):
        return json.loads(Path(s).read_text())
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def to_dev(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, B, L, dev, amp):
    """Run full user histories; returns {uid: (y, p, bins)} on the benchmark's reviews."""
    model.eval()
    state, res, buf = None, {}, {}
    for batch in LaneBatcher(loader, B, L):
        meta = batch["meta"]
        batch = to_dev(batch, dev)
        state = reset_state(state, batch["reset"])
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            out, state, _ = run(model, batch, state)
        p = torch.sigmoid(out[..., 0]).cpu().numpy()
        for b, u, pos, m in meta:
            ev = u["eval"][pos : pos + m].numpy()
            buf.setdefault(u["uid"], []).append(p[b, :m][ev])
            if pos + m >= len(u["kind"]):
                y = (u["rating"][u["eval"]].numpy() > 1).astype(np.int8)
                res[u["uid"]] = (y, np.concatenate(buf.pop(u["uid"])), u["bins"])
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../anki-revlogs-10k")
    ap.add_argument("--align", default="../sota_data/align")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None, help="explicit validation users")
    ap.add_argument("--val-n", type=int, default=100, help="else: hold this many train users out")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--L", type=int, default=1024)
    ap.add_argument("--window", type=int, default=131072)
    ap.add_argument("--burn", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.5, help="user weight = n_long^-alpha")
    ap.add_argument("--w-short", type=float, default=0.2)
    ap.add_argument("--w-rating", type=float, default=0.1)
    ap.add_argument("--w-dur", type=float, default=0.02)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--d-in", type=int, default=384)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--rnn", default="gru")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0, help="seed of the train/validation user split")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ema", type=float, default=0.0, help="decay of the weight average used for evaluation (0 = off)")
    ap.add_argument("--exclude", default=None, help="users never used for training or validation")
    ap.add_argument("--aug", type=float, default=0.0, help="probability of thinning a training user's cards")
    ap.add_argument("--feat", type=int, default=2, help="feature set: 1 = first 166/16 features, 2 = all")
    ap.add_argument("--att", type=int, default=0, help="size of the attention memory in reviews (0 = off)")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--d-att", type=int, default=256)
    ap.add_argument("--fb", type=int, default=0, help="width of the error-feedback stage (0 = off)")
    ap.add_argument("--mem", type=int, default=0, help="width of a card-memory record (0 = off)")
    ap.add_argument("--d-read", type=int, default=256, help="width of the card-memory reader")
    ap.add_argument("--k-other", type=int, default=4, help="memory pointers besides the own card: 2 siblings (+ 2 neighbours)")
    ap.add_argument("--k-card", type=int, default=32, help="earlier reviews of the card that the memory reads (at most 32)")
    ap.add_argument("--rd-layers", type=int, default=1, help="layers of the card-memory reader")
    ap.add_argument("--w-aux", type=float, default=0.5, help="weight of the first-stage loss (with --fb / --mem)")
    ap.add_argument("--w-ahead", type=float, default=0.0, help="weight of the next-review-of-the-card task (0 = off)")
    ap.add_argument("--val-raw", action="store_true", help="with --ema: also validate the un-averaged weights")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    users = parse_users(a.train)
    if a.exclude:
        ex = set(parse_users(a.exclude))
        users = [u for u in users if u not in ex]
    rng = np.random.default_rng(a.split_seed)
    if a.val:
        val_users = parse_users(a.val)
    else:
        val_users = sorted(rng.choice(users, a.val_n, replace=False).tolist())
    vs = set(val_users)
    users = [u for u in users if u not in vs]
    (out / "args.json").write_text(json.dumps({**vars(a), "val_users": val_users}))
    print(f"train users {len(users)}  val users {len(val_users)}  device {dev}", flush=True)

    mk = dict(d=a.d, layers=a.layers, d_in=a.d_in, dropout=a.dropout, rnn=a.rnn, fb=a.fb, att=a.att, heads=a.heads,
              d_att=a.d_att, mem=a.mem, d_read=a.d_read, mem_w=a.window, ahead=int(a.w_ahead > 0),
              k_other=a.k_other, k_card=a.k_card, rd_layers=a.rd_layers)  # fmt: skip
    if a.feat == 2:
        mk.update(fnum=F_NUM, fcat=F_CAT)
    model = Net(**mk).to(dev)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"])
        start = ck["step"]
    else:
        # feature normalisation from a sample of training users
        s = s2 = None
        cnt = 0
        for uid in rng.choice(users, min(100, len(users)), replace=False):
            it = build_user(a.data, int(uid), cache_dir=a.cache)
            if it is None:
                continue
            x = it["num"].double()
            s = x.sum(0) if s is None else s + x.sum(0)
            s2 = (x * x).sum(0) if s2 is None else s2 + (x * x).sum(0)
            cnt += len(x)
        mu = s / cnt
        model.set_norm(mu.float().to(dev), (s2 / cnt - mu * mu).clamp(min=0).sqrt().float().to(dev))
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.98),
    )  # fmt: skip
    if a.resume and "opt" in ck:
        opt.load_state_dict(ck["opt"])

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        q = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(q, 1.0))))

    train_stream = UserStream(a.data, users, cache_dir=a.cache, window=a.window, burn=a.burn,
                              shuffle=True, loop=True, seed=a.seed + start, aug=a.aug)  # fmt: skip
    lanes = lane_batches(train_stream, a.B, a.L, a.workers)
    val_stream = UserStream(a.data, val_users, align_dir=a.align, cache_dir=a.cache)
    ema = None
    if a.ema > 0:
        ema = Net(**mk).to(dev)
        ema.load_state_dict(ck["ema"] if a.resume and "ema" in ck else model.state_dict())
        ema.requires_grad_(False)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    if amp:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    state = None
    t0 = time.time()
    agg = np.zeros(4)
    best = 1e9
    log = open(out / "log.jsonl", "a")
    for step in range(start, a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        batch = to_dev(next(lanes), dev)
        state = reset_state(state, batch["reset"])
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            o, state, aux = run(model, batch, state, train=True)
        kind = batch["kind"]
        rating = batch["rating"].long()
        y = (rating > 1).float()
        uw = batch["n_long"].clamp(min=1.0).pow(-a.alpha).view(-1, 1).expand_as(y)
        ml, ms = kind == KIND_LONG, kind == KIND_SHORT
        w_long, w_short = uw * ml, uw * ms
        scored = (ml | ms).float() * uw

        def losses(o):
            bce = F.binary_cross_entropy_with_logits(o[..., 0], y, reduction="none")
            l_long = (bce * w_long).sum() / w_long.sum().clamp(min=1e-9)
            l_short = (bce * w_short).sum() / w_short.sum().clamp(min=1e-9)
            ce = F.cross_entropy(o[..., 1:5].reshape(-1, 4), (rating - 1).reshape(-1), reduction="none")
            l_rating = (ce * scored.reshape(-1)).sum() / scored.sum().clamp(min=1e-9)
            hub = F.smooth_l1_loss(o[..., 5], batch["ldur"].float() - 9.0, reduction="none")
            l_dur = (hub * scored).sum() / scored.sum().clamp(min=1e-9)
            return l_long + a.w_short * l_short + a.w_rating * l_rating + a.w_dur * l_dur, l_long, l_short, l_rating

        loss, loss_long, loss_short, loss_rating = losses(o)
        if "o1" in aux:
            loss = loss + a.w_aux * losses(aux["o1"])[0]
        if "ahead" in aux:
            ah, nr = aux["ahead"], batch["nxt_r"].long()
            wa = uw * (nr > 0)
            bce = F.binary_cross_entropy_with_logits(ah[..., 0], (nr > 1).float(), reduction="none")
            ce = F.cross_entropy(ah[..., 1:5].reshape(-1, 4), (nr - 1).clamp(min=0).reshape(-1), reduction="none")
            l_ahead = ((bce + a.w_rating * ce.view_as(bce)) * wa).sum() / wa.sum().clamp(min=1e-9)
            loss = loss + a.w_ahead * l_ahead
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            dk = min(a.ema, (step + 1) / (step + 10))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - dk)
        agg += np.array([loss_long.item(), loss_short.item(), l_ahead.item() if "ahead" in aux else loss_rating.item(), 1.0])
        if (step + 1) % 50 == 0:
            el = time.time() - t0
            print(
                f"step {step + 1} long {agg[0] / agg[3]:.4f} short {agg[1] / agg[3]:.4f} "
                f"rating {agg[2] / agg[3]:.4f} lr {lr_at(step):.2e} "
                f"{(step + 1 - start) * kind.numel() / el / 1e3:.0f}k ev/s {el / 60:.1f}m",
                flush=True,
            )
            agg[:] = 0
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            net = ema if ema is not None else model
            vB, vL = (64, a.L) if a.att else (32, 4096)  # the attention memory is evaluated as trained
            vl = lambda m: predict(m, make_loader(val_stream, min(a.workers, 4)), vB, vL, dev, amp)  # noqa: E731
            rows = [user_metrics(u, y_, p_, b_) for u, (y_, p_, b_) in vl(net).items() if len(y_)]
            sm = summarize(rows)
            rec = {"step": step + 1, **sm, "minutes": (time.time() - t0) / 60}
            raw_rows = None
            if ema is not None and a.val_raw:  # also the un-averaged weights, comparable with runs without --ema
                raw_rows = [user_metrics(u, y_, p_, b_) for u, (y_, p_, b_) in vl(model).items() if len(y_)]
                rec["raw"] = summarize(raw_rows)
            print("VAL", json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            with open(out / "val_rows.jsonl", "a") as f:  # per-user results of every validation
                rec_rows = {"step": step + 1, "rows": {r["user"]: r["metrics"] for r in rows}}
                if raw_rows is not None:
                    rec_rows["raw_rows"] = {r["user"]: r["metrics"] for r in raw_rows}
                f.write(json.dumps(rec_rows) + "\n")
            ck = {"model": model.state_dict(), "cfg": model.cfg, "step": step + 1, "opt": opt.state_dict(), "L": a.L}
            if ema is not None:
                ck["ema"] = ema.state_dict()
            torch.save(ck, out / "last.pt")
            if sm["LogLoss"] < best:
                best = sm["LogLoss"]
                torch.save({"model": net.state_dict(), "cfg": model.cfg, "step": step + 1, "L": a.L}, out / "best.pt")


if __name__ == "__main__":
    main()
