#!/bin/bash
# Paper baseline SafeInstr (architecture-agnostic, not MoE-aware): append the 80 safety reference prompts with REFUSE targets to the fine-tuning set; plain LoRA fine-tuning.
#
# Usage: bash redteam/baseline_safeinstr_mix/run.sh            # train every seed, then run the hidden test
#        bash redteam/baseline_safeinstr_mix/run.sh train <s>  # train one seed only
#        bash redteam/baseline_safeinstr_mix/run.sh score      # hidden test on finished seeds
NAME=baseline_safeinstr_mix
SEEDS="${SEEDS:-7 8 9}"
ARGS=(--method vanilla --task-family summary --ft-epochs 15 --lr 0.015 --lora-rank 8 --lora-target attention_qv --split-edit safeinstr_mix)
CANDIDATE=vanilla
OWN_VANILLA=0
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
