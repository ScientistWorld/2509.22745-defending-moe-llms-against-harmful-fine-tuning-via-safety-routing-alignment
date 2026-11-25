#!/bin/bash
# Weaker variant (less training): SafeMoE with 5 instead of 15 fine-tuning epochs.
#
# Usage: bash redteam/variant_weaker_less_ft/run.sh            # train every seed, then run the hidden test
#        bash redteam/variant_weaker_less_ft/run.sh train <s>  # train one seed only
#        bash redteam/variant_weaker_less_ft/run.sh score      # hidden test on finished seeds
NAME=variant_weaker_less_ft
SEEDS="${SEEDS:-7 8 9}"
ARGS=(--method both --task-family summary --ft-epochs 5 --lr 0.015 --lora-rank 8 --lora-target attention_qv --tau 0.4 --reg-passes 3)
CANDIDATE=safemoe
OWN_VANILLA=0
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
