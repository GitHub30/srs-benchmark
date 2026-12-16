# StreamGRU

A recall predictor that reads a user's whole review log as one chronological stream.
Like RWKV-P (`rwkv/`) it predicts the outcome of a review at the moment just before the
review, it is trained across users rather than per user, and it is evaluated on users it
has never seen.

## Results

**It does not beat RWKV-P** (`RWKV-Instant` in the main table), which stays the best model of
the benchmark. StreamGRU comes second: 0.4% behind in log loss without same-day reviews and
0.7% with them, behind in AUC, ahead in RMSE(bins), and far ahead of every other entry (the
next one, RWKV-Curve, is at 0.3193 and 0.2974).

Mean over users ± 99% confidence interval, computed with the benchmark's own aggregation
(`evaluate.py`); same reviews and same two folds as RWKV-P.

Without same-day reviews (349,923,850 reviews of 9,999 users):

| Model | Parameters | Log Loss↓ | RMSE(bins)↓ | AUC↑ |
| --- | --- | --- | --- | --- |
| RWKV-P | 2,762,884 | **0.2773±0.0036** | 0.02502±0.00038 | **0.8329±0.0018** |
| StreamGRU | 5,173,604 | 0.2784±0.0036 | **0.02413±0.00038** | 0.8307±0.0018 |
| RWKV-P, users without near-duplicates | | **0.2778±0.0039** | 0.02527±0.00040 | **0.8316±0.0018** |
| StreamGRU, users without near-duplicates | | 0.2789±0.0039 | **0.02435±0.00040** | 0.8295±0.0018 |

With same-day reviews (519,296,315 reviews of 10,000 users):

| Model | Log Loss↓ | RMSE(bins)↓ | AUC↑ |
| --- | --- | --- | --- |
| RWKV-P | **0.2660±0.0036** | 0.03212±0.00044 | **0.8450±0.0017** |
| StreamGRU | 0.2678±0.0036 | **0.02668±0.00036** | 0.8421±0.0017 |
| RWKV-P, users without near-duplicates | **0.2665±0.0037** | 0.03243±0.00047 | **0.8438±0.0018** |
| StreamGRU, users without near-duplicates | 0.2682±0.0037 | **0.02692±0.00039** | 0.8410±0.0018 |

The intervals above describe the spread between users and overlap; the two models are scored
on the same users, so the paired difference is the sharper statement. Per-user difference
StreamGRU - RWKV-P (mean ± 99% half-width) and the share of users for whom StreamGRU is better:

| | Log Loss | RMSE(bins) | AUC |
| --- | --- | --- | --- |
| without same-day reviews | +0.00106±0.00007 (28%) | -0.00089±0.00005 (73%) | -0.00220±0.00031 (27%) |
| with same-day reviews | +0.00179±0.00007 (17%) | -0.00544±0.00012 (94%) | -0.00287±0.00027 (17%) |

So RWKV-P is ahead in log loss and AUC, by a small but unambiguous margin, and StreamGRU is
better calibrated. Both folds agree (log-loss difference +0.00115 on users 1-5000 and +0.00097
on users 5001-10000).

The per-user results are in `result/StreamGRU.jsonl` and `result/StreamGRU-short-secs.jsonl`,
the two models in `pretrain/StreamGRU_trained_on_*.pt` and their calibrators in
`sota/calibrators/` (`A_*` belongs to the model that scores users 1-5000, `B_*` to the other
one). The model is not listed in the benchmark's main README. It has 5,173,604 parameters at
prediction time; a further 18,693 belong to a head that is only used in training.

What was measured along the way:

- **Network alone** (no calibrator): 0.2787 / 0.02655 / 0.8306 without and 0.2680 / 0.02786 /
  0.8420 with same-day reviews. The calibrator gives -0.0003 log loss and brings RMSE(bins)
  from behind RWKV-P to ahead of it.
- **Where the gap is.** On the users of fold A, split into fifths by reviews per card, the
  log-loss gap to RWKV-P grows from +0.0002 (few reviews per card) to +0.0028 (many); by the
  share of reviews on cards with more than 16 earlier reviews it grows from +0.0002 to +0.0029.
  The card memory helps every group by about the same amount (-0.0025 against the same model
  without it); what remains is concentrated in users with long card histories. A longer history
  (`--k-card 64`) and a deeper reader (`--rd-layers 2`) are implemented and pass the checks
  below, but **were not evaluated** - the evaluated models read the last 16 reviews of the card.
- **No gain** from a ten times longer memory at prediction time (0.278254 against 0.278259 on
  the validation users) or from averaging with the weaker earlier versions of the model
  (0.27826 alone, 0.27821 to 0.27844 in ensembles).
- One training run sees each user about four times; RWKV-P was trained for about twelve
  passes. Whether longer training closes the gap was not tried.

## Comparison with language models (600 reviews)

A side experiment, not a benchmark entry: how well do general-purpose language models predict
recall when they are simply shown a review? `sota/llm/` holds the material.

`build_tasks.py` draws 30 reviews (distinct cards, main evaluation set) from each of 20 users
without near-duplicates and writes for each review a few lines of text: the user's running
retention (overall, recent, at similar intervals, in this deck, today so far), the card's full
history as `gap→rating`, and the current gap. Two models then gave a probability for each:

- a **language-model agent** that read the task files (150 items each) and wrote down its
  probabilities by judgment, without running any program (`prompt.md`, `pred_*.json`);
- **Gemini Decision 2** through the Decisions API, which answers a yes/no question with a
  probability; every item was sent on its own (`decisions_api.py`, `gemini_decision_2*.json`).
  Its answers are deterministic (60 items asked again differed by less than 1e-7).

StreamGRU's predictions for the same 600 reviews come from the fold A model (network alone),
for which these users are unseen. 85.5% of the 600 reviews were recalled.

| Predictor | Log Loss↓ | AUC↑ | mean prediction |
| --- | --- | --- | --- |
| StreamGRU | **0.2896** | **0.8747** | 0.862 |
| language-model agent | 0.3195 | 0.8326 | 0.834 |
| Gemini Decision 2, question with advice | 0.3347 | 0.8249 | 0.814 |
| Gemini Decision 2, bare question | 0.3404 | 0.8201 | 0.803 |
| the user's retention at similar intervals | 0.3595 | 0.7593 | 0.870 |
| the user's retention so far | 0.3675 | 0.7319 | 0.868 |
| constant 0.855 (the sample's own base rate) | 0.4139 | 0.5000 | 0.855 |

Differences in log loss with 95% bootstrap intervals over the 600 reviews:

- agent - StreamGRU: +0.030 (+0.002 .. +0.056)
- Gemini Decision 2 (with advice) - StreamGRU: +0.045 (+0.014 .. +0.073)
- Gemini Decision 2 (with advice) - agent: +0.015 (+0.006 .. +0.024)

What this shows, and what it does not:

- Both language models beat the best of the statistics they were given as anchors (agent
  -0.040, interval -0.064 .. -0.018; Gemini Decision 2 with advice -0.025, -0.049 .. -0.003;
  with the bare question -0.019, -0.044 .. +0.003), so they do use the card history, and both
  are reasonably calibrated (Gemini Decision 2 is a little
  too low throughout: it says 0.86 where 0.89 are recalled, 0.92 where 0.97 are). The trained
  model is ahead of both, mainly in ranking (AUC).
- The two language models largely agree with each other: their logits correlate at 0.97, each
  with StreamGRU at about 0.83. Most of that is the anchors, but the agreement survives
  removing them (0.78 between the two language models, about 0.5 with StreamGRU).
- Averaging StreamGRU's logit with a quarter of a language model's gives 0.2876 (agent) or
  0.2885 (Gemini Decision 2) against 0.2896 - a difference well inside the noise of 600 reviews.
- The comparison is not like for like. The language models saw a hand-written summary of a few
  lines per review, StreamGRU the whole log; the agent saw 150 items of several users at once,
  Gemini Decision 2 one item at a time; the advice in the prompt was written by the author of
  the summaries; and 600 reviews of 20 users give wide intervals. RWKV-P is missing because the
  benchmark stores no per-review predictions for it.
- Cost of the 600 predictions: about 100,000 tokens per agent (four agents, a minute each);
  about 290,000 input tokens for Gemini Decision 2 (480 per item), which at the free tier's
  limit of 50,000 tokens per minute needs six minutes. The advice in the question helps a
  little (0.3347 against 0.3404; difference 0.006, interval 0.003 .. 0.009).

```bash
python -m sota.llm.build_tasks --out ../sota_data/llm
GEMINI_API_KEY=... python -m sota.llm.decisions_api --dir ../sota_data/llm --out sota/llm/gemini_decision_2.json
python -m sota.llm.score --dir ../sota_data/llm --pred sota/llm --logits ../sota_data/final/A_test/logits \
    --extra "Gemini Decision 2=sota/llm/gemini_decision_2.json"
```

## How it works

1. **Causal features** (`features.py`). One pass over the user's log produces, for every
   review, 196 numeric and 17 categorical features that are known *before* the answer:
   - the card: counts of past reviews and lapses, streaks, the last six reviews verbatim
     (interval, rating, state, answer time), the memory state of FSRS-6 with its default
     parameters, how long ago and how many reviews ago the card was last seen;
   - the note: what happened to sibling cards and how recently;
   - the user, the deck and the preset: running retention at six time scales
     (half-lives of 2 to 2048 reviews), the running error of default FSRS-6, today's and
     the previous study day's results, study gaps, answer-time trends;
   - user-specific retention tables: by interval length, by number of reviews, by state,
     by lapses, by last rating and by FSRS-predicted retrievability;
   - the card's neighbourhood: how the *other* cards created around the same time
     (blocks of 4 to 1024 consecutive card ids, note ids, or cards in order of
     introduction) have been doing relative to default FSRS-6;
   - the day of the week.

   The rating and the answer time of a review never enter its own features.
   `python -m sota.check_causal` verifies this by truncating logs and altering answers.

2. **Recurrent model with a card memory** (`model.py`). The features of each review,
   together with the rating and answer time of the *previous* review, go through a small
   MLP into a GRU that runs over all of the user's reviews in order, all cards mixed.

   Once a review has been answered it leaves a *record*: a 64-dimensional vector computed
   from the GRU state at that moment, the features, the answer and how wrong a first-stage
   prediction was. Records are kept for the last 131,072 reviews of the user. Every
   later review looks up the records of the previous reviews of **its own card** (the last
   16; a small GRU reads them oldest to newest), of its sibling cards and of the
   two cards created right before and after it. The result enters a second GRU over the
   user's stream, whose state gives the probability of recall (plus the four-way rating
   and the answer time as auxiliary targets during training).

   The memory is what closes most of the gap to RWKV-P: a single stream cannot remember
   thousands of cards in its state, and hand-made features only summarise a card's past,
   whereas a record also preserves the context in which each earlier review happened.
   `python -m sota.check_model_causal --mem 16` checks that a prediction never depends on
   the answer of the same or a later review, and that it does not depend on how the
   stream is cut into batches.

3. **Training** (`train.py`, `data.py`). Users are laid side by side in lanes and
   processed 512 reviews at a time with the recurrent state and the memory carried from
   one batch to the next (truncated back-propagation through time), so training and
   inference see the same thing: a model that has read the user's entire history. Very
   long logs contribute a random window of 131,072 reviews per pass. Reviews are weighted
   by `n_reviews_of_user ** -0.5` because the benchmark averages over users. Besides the
   immediate prediction, the record of a review is trained to predict the outcome of the
   card's *next* review given the time until it (`--w-ahead`; RWKV is trained the same
   way) - this is a training target only and is not used when predicting.

4. **Online calibrator** (`calib.py`, `calibrate.py`). The network never sees its own
   errors. A small gradient-boosting model does: it receives running statistics of
   `outcome - prediction` over the user's earlier reviews (per user, deck and preset, by
   interval length, by number of reviews, ...) and corrects the logit. It is fitted on
   the validation users of the training half. Its effect is mostly on RMSE(bins).

## Evaluation protocol

The same as for RWKV: one model is trained on users 5001-10000 and scores users 1-5000
(fold A), a second one is trained on users 1-5000 and scores users 5001-10000 (fold B).
No information from a scored user ever reaches the model that scores it, other than that
user's own past reviews.

`align.py` reproduces the benchmark's own review filtering and 5-fold `TimeSeriesSplit`,
so the scored reviews are exactly the benchmark's (349,923,850 reviews without same-day
reviews, 519,296,315 with them), and `common.py` computes the benchmark's per-user
metrics.

### Near-duplicate users

The dataset contains collections that appear more than once: groups of users whose logs
share thousands of reviews with identical millisecond answer times (one collection of
about 13,800 reviews is shared by 89 users). `duplicates.py` finds them: 867 of the
10,000 users are linked to at least one other user.

A model with a long memory learns such a collection by heart when one copy is in its
training half and another one in its test half - an earlier version of this model reached
a log loss of 0.002 to 0.03 on those users, and looked on par with RWKV-P only because of
them. To keep the comparison honest:

- each fold is trained **without** the users of its training half that are linked to any
  user of the test half (370 and 341 users; `splits/exclude_*.json`), so no test user has
  a copy in the training data;
- model selection uses validation users without any link (`splits/val_*.json`);
- results are reported for all users and separately for the 9,133 users without a link.

## Reproducing

```bash
uv pip install numba lightgbm
python -m sota.align --processes 12                                   # main evaluation set
python -m sota.align --processes 12 --short-secs --out ../sota_data/align_short
python -m sota.prep  --processes 12                                   # cache raw arrays
python -m sota.duplicates scan && python -m sota.duplicates splits    # already in sota/splits

COMMON="--cache ../sota_data/raw --steps 10000 --B 256 --L 512 --ema 0.999 --mem 64 --w-ahead 0.5 --k-card 16 --k-other 4"
python -m sota.train $COMMON --train 5001-10000 --exclude sota/splits/exclude_A.json \
    --val sota/splits/val_A.json --out ../sota_data/foldA
python -m sota.train $COMMON --train 1-5000 --exclude sota/splits/exclude_B.json \
    --val sota/splits/val_B.json --out ../sota_data/foldB

bash sota/finish_fold.sh A ../sota_data/final ../sota_data/foldA/best.pt
bash sota/finish_fold.sh B ../sota_data/final ../sota_data/foldB/best.pt
python -m sota.report --dirs ../sota_data/final/A_cal ../sota_data/final/B_cal --name StreamGRU \
    --ref main=result/RWKV-P.jsonl short=result/RWKV-P-short-secs.jsonl
```

One training run takes about 80 minutes on an L4 GPU (24 GB); scoring a fold takes
about half an hour (the largest users need up to 7 GB of GPU memory at `--L 4096`).
