# StreamGRU

A recall predictor that reads a user's whole review log as one chronological stream.
Like RWKV-Instant it predicts the outcome of a review at the moment just before the
review, it is trained across users rather than per user, and it is evaluated on users
it has never seen.

## How it works

1. **Causal features** (`features.py`). One pass over the user's log produces, for every
   review, 166 numeric and 16 categorical features that are known *before* the answer:
   - the card: counts of past reviews and lapses, streaks, the last six reviews verbatim
     (interval, rating, state, answer time), the memory state of FSRS-6 with its default
     parameters, how long ago and how many reviews ago the card was last seen;
   - the note: what happened to sibling cards and how recently;
   - the user, the deck and the preset: running retention at six time scales
     (half-lives of 2 to 2048 reviews), the running error of default FSRS-6, today's and
     the previous study day's results, study gaps, answer-time trends;
   - user-specific retention tables: by interval length, by number of reviews, by state,
     by lapses, by last rating and by FSRS-predicted retrievability.

   The rating and the answer time of a review never enter its own features.
   `python -m sota.check_causal` verifies this by truncating logs and altering answers.

2. **Recurrent model** (`model.py`). The features of each review, together with the
   rating and answer time of the *previous* review, go through a small MLP into a GRU
   that runs over all of the user's reviews in order, all cards mixed. A head on top of
   the GRU state outputs the probability of recall (plus the four-way rating and the
   answer time as auxiliary targets during training).

3. **Training** (`train.py`, `data.py`). Users are laid side by side in lanes and
   processed 1024 reviews at a time with the GRU state carried from one batch to the
   next (truncated back-propagation through time), so training and inference see the
   same thing: a state that has read the user's entire history. Very long logs
   contribute a random window per pass. Reviews are weighted by
   `n_reviews_of_user ** -0.5` because the benchmark averages over users.

## Evaluation protocol

The same as for RWKV: one model is trained on users 5001-10000 and scores users
1-5000, a second one is trained on users 1-5000 and scores users 5001-10000. 200 users
of each training half are held out for model selection; no information from a scored
user ever reaches the model that scores it, other than that user's own past reviews.

`align.py` reproduces the benchmark's own review filtering and 5-fold
`TimeSeriesSplit`, so the scored reviews are exactly the benchmark's
(349,923,850 reviews without same-day reviews, 519,296,315 with them).

## Reproducing

```bash
uv pip install numba
python -m sota.align --processes 12                                   # main evaluation set
python -m sota.align --processes 12 --short-secs --out ../sota_data/align_short
python -m sota.prep  --processes 12                                   # cache raw arrays

python -m sota.train --train 5001-10000 --out ../sota_data/foldA --cache ../sota_data/raw
python -m sota.train --train 1-5000     --out ../sota_data/foldB --cache ../sota_data/raw

python -m sota.predict --ckpt ../sota_data/foldA/best.pt --users 1-5000 \
    --cache ../sota_data/raw --out ../sota_data/predA \
    --eval main=../sota_data/align short=../sota_data/align_short
python -m sota.predict --ckpt ../sota_data/foldB/best.pt --users 5001-10000 \
    --cache ../sota_data/raw --out ../sota_data/predB \
    --eval main=../sota_data/align short=../sota_data/align_short
cat ../sota_data/predA/main.jsonl  ../sota_data/predB/main.jsonl  > result/StreamGRU.jsonl
cat ../sota_data/predA/short.jsonl ../sota_data/predB/short.jsonl > result/StreamGRU-short-secs.jsonl
```
