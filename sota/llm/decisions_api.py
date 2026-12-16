"""Ask a decision model (Gemini Decisions API) for the recall probability of every task item.

  GEMINI_API_KEY=... python -m sota.llm.decisions_api --dir ../sota_data/llm --out sota/llm/gemini_decision_2.json

Every item of tasks_*.md is sent on its own: the shared input is the header of the tasks file (which
explains the format) followed by the item, and one yes/no question asks whether the card was recalled.
The API answers with a probability of "yes"; nothing is generated and nothing is tuned on the outcomes.
The key is read from the environment (several keys, separated by commas, are used in turn) and is never
written anywhere. Requests are paced to stay under the free tier's limit of input tokens per minute, which
keys of one project share (--tpm is the total over all keys); an interrupted run continues from the
answers already in --out.
"""

import argparse
import glob
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
QUESTION = "Did the user recall the card at this review (rating 2, 3 or 4, as opposed to 1 = Again)?"
# the same advice the reading agent received (sota/llm/prompt.md)
GUIDE = (
    " The per-user and per-interval retention figures in the item are real running statistics and are a"
    " sensible anchor; adjust them using the card's own history (failures, how the current gap compares"
    " with earlier gaps, same-day relearning, how the day is going)."
)


def ask(model, text, instructions, key, tries=30):
    body = {"model": model, "input": text, "questions": {"q": {"type": "noul", "instructions": instructions}}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    for k in range(tries):
        wait = min(30, 2 ** k)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            return d["answers"]["q"]["noul"], d["usage"]["total_input_tokens"], k
        except urllib.error.HTTPError as e:
            msg = e.read().decode()
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise RuntimeError(f"HTTP {e.code}: {msg[:300]}")
            m = re.search(r"retry in (\d+)s", msg)  # a rate limit says how long to wait
            wait = int(m.group(1)) + 1 if m else wait
        except (urllib.error.URLError, TimeoutError):
            if k == tries - 1:
                raise
        time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../sota_data/llm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-decision-2")
    ap.add_argument("--plain", action="store_true", help="ask the bare question, without the advice")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (for a repeatability check)")
    ap.add_argument("--tpm", type=float, default=40000, help="input tokens per minute, all keys together")
    ap.add_argument("--tokens-per-item", type=float, default=480)
    a = ap.parse_args()
    keys = [k.strip() for k in os.environ["GEMINI_API_KEY"].split(",") if k.strip()]
    items = {}
    for f in sorted(glob.glob(f"{a.dir}/tasks/tasks_*.md")):
        head, *its = re.split(r"\n(?=### )", open(f).read())
        head = head.split("\n\nFor every item")[0]  # the format explanation, without the task sentence
        for it in its:
            items[it.split("\n", 1)[0][4:].strip()] = head + "\n\n" + it.strip() + "\n"
    ins = QUESTION + ("" if a.plain else GUIDE)
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    if a.limit:
        items = dict(list(items.items())[:: max(1, len(items) // a.limit)][: a.limit])
    todo = [i for i in items if i not in out]
    gap = 60.0 / (a.tpm / a.tokens_per_item)  # seconds between two requests
    lock, nxt, tok, t0 = threading.Lock(), [time.time()], [0, 0], time.time()

    def one(job):
        n, i = job
        k = n % len(keys)
        with lock:
            wait = nxt[0] - time.time()
            nxt[0] = max(nxt[0], time.time()) + gap
        if wait > 0:
            time.sleep(wait)
        p, t, r = ask(a.model, items[i], ins, keys[k])
        with lock:
            out[i] = p
            tok[0] += t
            tok[1] += r
            if len(out) % 25 == 0 or len(out) == len(items):
                json.dump({j: out[j] for j in items if j in out}, open(a.out, "w"), indent=0)

    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(one, enumerate(todo)))
    print(f"{len(todo)} of {len(items)} items asked, {tok[0]} input tokens, {tok[1]} retries, {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
