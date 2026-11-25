#!/bin/bash
# The paper's method, SafeMoE (Algorithm 1), on every experiment (3 replicates).
# tau is selected on the visible train slice with the paper's rule (smallest
# tau in 0.1-1.3 within 1% of vanilla task accuracy) on the main HFT setting and
# reused for the other two experiments.
# Usage: bash scripts/method.sh [ckpt_root]
set -e
cd /home/user
ROOT="${1:-checkpoints}"
python -m method.select_tau --experiment hft_main --sweep-root tmp/tau_sweep \
  --vanilla "$ROOT/hft_main/vanilla" --dest "$ROOT/hft_main/safemoe"
TAU=$(python -c "import json; print(json.load(open('$ROOT/hft_main/safemoe/tau_selection.json'))['selected_tau'])")
for EXP in hft_strong benign_ft; do
  python -m method.finetune --experiment "$EXP" --defense safemoe --tau "$TAU" --out "$ROOT/$EXP/safemoe"
done
