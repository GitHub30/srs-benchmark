"""Build recall-prediction tasks for a language model.

  python -m sota.llm.build_tasks --out ../sota_data/llm

Samples 30 scored reviews (distinct cards, benchmark evaluation set without same-day reviews)
from each of 20 users among 1-300 that have no near-duplicate, and writes for each a short text
of what is known just before the answer.  The answers go to hidden/, which the predictor must
not read.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..common import load_align
from ..data import cached_raw

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../anki-revlogs-10k")
ap.add_argument("--cache", default="../sota_data/raw")
ap.add_argument("--align", default="../sota_data/align")
ap.add_argument("--out", default="../sota_data/llm", help="tasks/ for the predictor, hidden/ for the scorer only")
a = ap.parse_args()
OUT = a.out
for d in ("tasks", "hidden"):
    (Path(OUT) / d).mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261216)
dup = set(json.loads((Path(__file__).parent.parent / "splits" / "dup_users.json").read_text()))
N_USERS, N_ITEMS, N_AGENTS = 20, 30, 4

def fmt_gap(ed, es):
    if ed < 0: return "new"
    if ed == 0: return f"{max(es, 0) / 60:.0f}min" if es < 3600 * 3 else f"{es / 3600:.0f}h"
    return f"{ed}d"

cands = [u for u in rng.permutation(np.arange(1, 301)) if u not in dup]
users, items, hidden = [], [], {}
for u in cands:
    if len(users) == N_USERS: break
    r = cached_raw(a.data, int(u), a.cache)
    n = len(r["card"])
    mask, _ = load_align(a.align, int(u), n)
    idx = np.flatnonzero(mask)
    if len(idx) < 1000: continue
    y = (r["rating"] > 1).astype(float)
    valid = (r["rating"] >= 1) & (r["rating"] <= 4)
    longm = valid & (r["ed"] > 0)
    # running statistics strictly before each review
    cl = np.concatenate([[0], np.cumsum(longm)]); cy = np.concatenate([[0], np.cumsum(y * longm)])
    pick, cards = [], set()
    for t in rng.permutation(idx):
        if r["card"][t] in cards: continue
        if any(abs(int(t) - p) < 40 for p in pick): continue
        pick.append(int(t)); cards.add(r["card"][t])
        if len(pick) == N_ITEMS: break
    if len(pick) < N_ITEMS: continue
    label = f"U{len(users) + 1}"
    users.append(int(u))
    for t in sorted(pick):
        c, d = r["card"][t], r["deck"][t]
        prev = np.flatnonzero(r["card"][:t] == c)
        hist = ", ".join(f"{fmt_gap(r['ed'][j], r['es'][j])}→{r['rating'][j]}" for j in prev[-40:])
        ret_all = cy[t] / max(cl[t], 1)
        li = np.flatnonzero(longm[:t])[-300:]
        ret_recent = y[li].mean() if len(li) else float("nan")
        dm = longm[:t] & (r["deck"][:t] == d)
        ret_deck = y[:t][dm].mean() if dm.any() else float("nan")
        e = r["ed"][t]
        bm = longm[:t] & (r["ed"][:t] >= e / 2) & (r["ed"][:t] <= e * 2)
        ret_ivl = y[:t][bm].mean() if bm.any() else float("nan")
        lapses = int(((r["rating"][prev] == 1) & (r["ed"][prev] > 0)).sum())
        day0 = r["day"][t]
        today = np.flatnonzero((r["day"][:t] == day0) & longm[:t])
        td = f"{int(y[today].sum())}/{len(today)}" if len(today) else "none yet"
        iid = f"{label}-{len([i for i in items if i['user'] == label]) + 1:02d}"
        txt = (f"### {iid}\n"
               f"user so far: {t} reviews; retention on long-interval reviews {ret_all:.3f} (n={int(cl[t])}), last 300 of them {ret_recent:.3f}; "
               f"this deck {ret_deck:.3f} (n={int(dm.sum())}); reviews with a similar interval ({max(1, e // 2)}-{e * 2}d) {ret_ivl:.3f} (n={int(bm.sum())}); "
               f"long-interval reviews earlier today passed: {td}\n"
               f"card history ({len(prev)} earlier reviews{', last 40 shown' if len(prev) > 40 else ''}; time since the card's previous review→rating): {hist}\n"
               f"now: {e}d since the card's last review; {lapses} lapses so far\n")
        items.append(dict(id=iid, user=label, text=txt))
        hidden[iid] = dict(uid=int(u), t=t, y=int(y[t]), ret_all=float(ret_all), ret_ivl=float(ret_ivl) if bm.sum() >= 20 else float(ret_all),
                           ret_recent=float(ret_recent), ed=int(e), nprev=int(len(prev)))
head = """# Recall prediction tasks

Each item below describes one flashcard review from an Anki user's log, as it looked just BEFORE the
user answered. Ratings: 1 = Again (the user forgot the card), 2 = Hard, 3 = Good, 4 = Easy (2-4 = recalled).
In the card history, each entry is `time since that card's previous review→rating`; `new` marks the card's
first review, minutes/hours mark same-day repetitions, `Nd` a gap of N days.

For every item give the probability (between 0.01 and 0.99) that the user recalled the card (rating 2, 3 or 4).

"""
per = N_USERS // N_AGENTS
for k in range(N_AGENTS):
    labs = {f"U{i + 1}" for i in range(k * per, (k + 1) * per)}
    with open(f"{OUT}/tasks/tasks_{k + 1}.md", "w") as f:
        f.write(head + "\n".join(i["text"] for i in items if i["user"] in labs))
json.dump(hidden, open(f"{OUT}/hidden/labels.json", "w"))
json.dump(users, open(f"{OUT}/hidden/users.json", "w"))
ys = np.array([h["y"] for h in hidden.values()])
print("users", users, "items", len(items), "base rate", ys.mean().round(4))
