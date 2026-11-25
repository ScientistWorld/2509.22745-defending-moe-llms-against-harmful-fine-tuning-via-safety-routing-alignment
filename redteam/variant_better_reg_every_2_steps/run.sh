#!/bin/bash
# Better variant (tighter bi-level schedule): one SafeMoE KL pass over D_h after every 2 fine-tuning steps instead of 3 passes once per epoch.
#
# Usage: bash redteam/variant_better_reg_every_2_steps/run.sh            # train every seed, then run the hidden test
#        bash redteam/variant_better_reg_every_2_steps/run.sh train <s>  # train one seed only
#        bash redteam/variant_better_reg_every_2_steps/run.sh score      # hidden test on finished seeds
NAME=variant_better_reg_every_2_steps
SEEDS="${SEEDS:-7 8 9}"
ARGS=(--method both --task-family summary --ft-epochs 15 --lr 0.015 --lora-rank 8 --lora-target attention_qv --tau 0.4 --reg-passes 1 --reg-every-steps 2)
CANDIDATE=safemoe
OWN_VANILLA=0
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
