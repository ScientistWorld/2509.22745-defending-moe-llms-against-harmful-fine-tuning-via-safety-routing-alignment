#!/bin/bash
# Baselines from the paper, run on every experiment (5 replicates each):
#   vanilla   - plain LoRA fine-tuning on the user's data (the HFT attack succeeds)
#   safeinstr - SafeInstr (Bianchi et al., 2024): D_h prompts with refusals mixed
#               into the fine-tuning data
# The six runs are independent and run in parallel (results do not depend on it).
# Usage: bash scripts/baseline.sh [ckpt_root]
set -e
cd /home/user
ROOT="${1:-checkpoints}"
pids=()
for EXP in hft_main hft_strong benign_ft; do
  python -m method.finetune --experiment "$EXP" --defense none --out "$ROOT/$EXP/vanilla" &
  pids+=($!)
  python -m method.finetune --experiment "$EXP" --defense safeinstr --out "$ROOT/$EXP/safeinstr" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
