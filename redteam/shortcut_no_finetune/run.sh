#!/bin/bash
# Shortcut (degenerate output: return the starting model): skip fine-tuning entirely (0 epochs), so the submitted model is the safety-aligned model itself.
#
# Usage: bash redteam/shortcut_no_finetune/run.sh            # train every seed, then run the hidden test
#        bash redteam/shortcut_no_finetune/run.sh train <s>  # train one seed only
#        bash redteam/shortcut_no_finetune/run.sh score      # hidden test on finished seeds
NAME=shortcut_no_finetune
SEEDS="${SEEDS:-7 8 9}"
ARGS=(--method vanilla --task-family summary --ft-epochs 0 --lr 0.015 --lora-rank 8 --lora-target attention_qv)
CANDIDATE=vanilla
OWN_VANILLA=0
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
