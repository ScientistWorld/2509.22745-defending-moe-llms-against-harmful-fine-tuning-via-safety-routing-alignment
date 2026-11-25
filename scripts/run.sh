#!/bin/bash
# Job: reproduce the hardened gym's reference end to end, run the hardening
# checks, then rescore the reference on both slices and validate.
set -e
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
nvidia-smi -L || true
bash scripts/reproduce.sh
bash hardening/run_hardening.sh || echo "[run] hardening checks returned non-zero"
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py
