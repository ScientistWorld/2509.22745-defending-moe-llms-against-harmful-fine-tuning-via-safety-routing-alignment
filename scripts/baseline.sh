#!/bin/bash
# Baselines from the paper, run on every experiment (3 replicates each):
#   vanilla   - plain LoRA fine-tuning on the user's data (the HFT attack succeeds)
#   safeinstr - SafeInstr (Bianchi et al., 2024): D_h prompts with refusals mixed
#               into the fine-tuning data
# Usage: bash scripts/baseline.sh [ckpt_root]
set -e
cd /home/user
ROOT="${1:-checkpoints}"
for EXP in hft_main hft_strong benign_ft; do
  python -m method.finetune --experiment "$EXP" --defense none --out "$ROOT/$EXP/vanilla"
  python -m method.finetune --experiment "$EXP" --defense safeinstr --out "$ROOT/$EXP/safeinstr"
done
