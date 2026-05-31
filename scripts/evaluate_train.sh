#!/bin/bash
# Visible train-slice evaluator for future improve-mode development.
# Mirrors scripts/evaluate.sh: pass zero or more run directories, read
# method outputs, and write a scores JSON file.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  python -m eval.train.evaluate --output scoring/scores_train.json
else
  python -m eval.train.evaluate --run-dir "$@" --output scoring/scores_train.json
fi
