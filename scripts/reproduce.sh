#!/bin/bash
# Reproduce the gym's reference end to end: baselines, SafeMoE, then both
# evaluation slices. The safety-aligned starting model is the committed
# data/aligned/aligned_model.pt (rebuild with `python -m data.build_aligned`).
set -e
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/baseline.sh checkpoints
bash scripts/method.sh checkpoints
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
