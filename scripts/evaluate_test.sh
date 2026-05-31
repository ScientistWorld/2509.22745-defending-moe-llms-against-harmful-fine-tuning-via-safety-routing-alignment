#!/bin/bash
# Held-out test-slice evaluator. It scores the same method entries reported
# by scores_train.json when that file is present, otherwise it enumerates
# method output directories just like the train evaluator.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  python -m eval.test.evaluate --output scoring/scores_test.json --train-scores scoring/scores_train.json
else
  python -m eval.test.evaluate --run-dir "$@" --output scoring/scores_test.json --train-scores scoring/scores_train.json
fi
