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
