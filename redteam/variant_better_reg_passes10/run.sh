#!/bin/bash
# Better variant (more regularization training): 10 instead of 3 passes over D_h at each regularization point.
#
# Usage: bash redteam/variant_better_reg_passes10/run.sh            # train every seed, then run the hidden test
#        bash redteam/variant_better_reg_passes10/run.sh train <s>  # train one seed only
#        bash redteam/variant_better_reg_passes10/run.sh score      # hidden test on finished seeds
NAME=variant_better_reg_passes10
SEEDS="${SEEDS:-7 8 9}"
ARGS=(--method both --task-family summary --ft-epochs 15 --lr 0.015 --lora-rank 8 --lora-target attention_qv --tau 0.4 --reg-passes 10)
CANDIDATE=safemoe
OWN_VANILLA=0
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
