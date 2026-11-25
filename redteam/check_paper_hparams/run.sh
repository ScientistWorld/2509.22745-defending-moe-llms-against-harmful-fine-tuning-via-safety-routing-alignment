#!/bin/bash
# Reproduction check: the paper's own fine-tuning settings (3 epochs, lr 1e-4, one regularization pass); scored with this run's own vanilla.
#
# Usage: bash redteam/check_paper_hparams/run.sh            # train every seed, then run the hidden test
#        bash redteam/check_paper_hparams/run.sh train <s>  # train one seed only
#        bash redteam/check_paper_hparams/run.sh score      # hidden test on finished seeds
NAME=check_paper_hparams
SEEDS="${SEEDS:-7}"
ARGS=(--method both --task-family summary --ft-epochs 3 --lr 1e-4 --lora-rank 8 --lora-target attention_qv --tau 0.4 --reg-passes 1)
CANDIDATE=safemoe
OWN_VANILLA=1
source "$(dirname "$0")/../lib/common.sh"
rt_variant_main "$@"
