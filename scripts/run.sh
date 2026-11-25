#!/bin/bash
# Job: reproduce the gym's reference end to end (baselines, SafeMoE with the
# paper's tau rule, both evaluation slices on CPU as the hidden test runs),
# then the hardening checks, then validate. Every training step skips
# replicates that already exist, so a killed job resumes where it stopped.
set -e
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
echo "[run] nproc=$(nproc)"
nvidia-smi -L || true
date
bash scripts/baseline.sh checkpoints
date
bash scripts/method.sh checkpoints
date
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
EVAL_DEVICE=cuda bash scripts/evaluate.sh
date
bash hardening/run_hardening.sh || echo "[run] hardening checks returned non-zero"
date
python validate.py
