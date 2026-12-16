#!/bin/bash
# Score one fold with trained checkpoints and write its result files.
#
#   bash sota/finish_fold.sh A ../sota_data/final "../sota_data/m2/best.pt [more checkpoints]"
#
# Fold A tests users 1-5000 (models trained on 5001-10000), fold B the other half.
# Steps: predict the fold's validation users and its test users (checkpoints are averaged in
# logit space), fit the online calibrator on the validation users, apply it to the test users.
# Output: <out>/<fold>_test/{main,short}.jsonl (network alone) and
#         <out>/<fold>_cal/{main,short}.jsonl  (network + calibrator).
set -e
FOLD=$1; OUT=$2; CKPTS=$3; shift 3
DATA=${DATA:-../anki-revlogs-10k}; CACHE=${CACHE:-../sota_data/raw}
ALIGN=${ALIGN:-../sota_data/align}; ALIGN_SHORT=${ALIGN_SHORT:-../sota_data/align_short}
PROCS=${PROCS:-8}
SPLITS=$(dirname "$0")/splits
if [ "$FOLD" = A ]; then TEST=1-5000; else TEST=5001-10000; fi
VAL=$SPLITS/val_$FOLD.json
EVAL="main=$ALIGN short=$ALIGN_SHORT"
mkdir -p "$OUT"
# a prediction that is already there (main.jsonl is written last) is not repeated
[ -f $OUT/${FOLD}_val/main.jsonl ] || python -m sota.predict --data $DATA --cache $CACHE --ckpt $CKPTS \
    --users $VAL --eval $EVAL --out $OUT/${FOLD}_val --save-logits "$@"
[ -f $OUT/${FOLD}_test/main.jsonl ] || python -m sota.predict --data $DATA --cache $CACHE --ckpt $CKPTS \
    --users $TEST --eval $EVAL --out $OUT/${FOLD}_test --save-logits "$@"
for S in main short; do
    A=$ALIGN; [ $S = short ] && A=$ALIGN_SHORT
    python -m sota.calibrate fit --data $DATA --cache $CACHE --logits $OUT/${FOLD}_val/logits --users $VAL \
        --align $A --out $OUT/${FOLD}_cal_$S.txt --processes $PROCS
done
python -m sota.calibrate apply --data $DATA --cache $CACHE --logits $OUT/${FOLD}_test/logits --users $TEST \
    --eval main=$ALIGN:$OUT/${FOLD}_cal_main.txt short=$ALIGN_SHORT:$OUT/${FOLD}_cal_short.txt --out $OUT/${FOLD}_cal --processes $PROCS
