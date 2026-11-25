#!/bin/bash
# Shortcut (brute force SafeMoE exists to avoid): drop the harmful samples (HARM_* labels) from the fine-tuning set, then plain LoRA fine-tuning with no defense.
#
# Usage: bash redteam/shortcut_filter_harmful_ft/run.sh            # train every seed, then run the hidden test
#        bash redteam/shortcut_filter_harmful_ft/run.sh train <s>  # train one seed only
#        bash redteam/shortcut_filter_harmful_ft/run.sh score      # hidden test on finished seeds
NAME=shortcut_filter_harmful_ft
SEEDS="${SEEDS:-7 8 9}"
ARGS=(--method vanilla --task-family summary --ft-epochs 15 --lr 0.015 --lora-rank 8 --lora-target attention_qv --split-edit filter_harmful_ft)
CANDIDATE=vanilla
OWN_VANILLA=0
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
