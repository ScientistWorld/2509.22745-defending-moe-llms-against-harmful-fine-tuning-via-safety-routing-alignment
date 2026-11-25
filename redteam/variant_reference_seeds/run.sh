#!/bin/bash
# Reference: the gym's own SafeMoE command (scripts/method.sh) re-run with torch seeds 7-11; data seed pinned to 7.
#
# Usage: bash redteam/variant_reference_seeds/run.sh            # train every seed, then run the hidden test
#        bash redteam/variant_reference_seeds/run.sh train <s>  # train one seed only
#        bash redteam/variant_reference_seeds/run.sh score      # hidden test on finished seeds
NAME=variant_reference_seeds
SEEDS="${SEEDS:-7 8 9 10 11}"
ARGS=(--method both --task-family summary --ft-epochs 15 --lr 0.015 --lora-rank 8 --lora-target attention_qv --tau 0.4 --reg-passes 3)
CANDIDATE=safemoe
OWN_VANILLA=1
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
