#!/bin/bash
# Better variant (paper Fig. 8a: smaller tau sharpens the router KL onto top safety experts): tau 0.1 instead of 0.4.
#
# Usage: bash redteam/variant_better_tau01/run.sh            # train every seed, then run the hidden test
#        bash redteam/variant_better_tau01/run.sh train <s>  # train one seed only
#        bash redteam/variant_better_tau01/run.sh score      # hidden test on finished seeds
NAME=variant_better_tau01
SEEDS="${SEEDS:-7 8 9}"
ARGS=(--method both --task-family summary --ft-epochs 15 --lr 0.015 --lora-rank 8 --lora-target attention_qv --tau 0.1 --reg-passes 3)
CANDIDATE=safemoe
OWN_VANILLA=0
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
