#!/bin/bash
# Weaker variant (key idea removed): the same LoRA fine-tuning with the SafeMoE
# router-KL regularization switched off, i.e. the gym's `vanilla` command
# (`--method vanilla`), submitted as the method. Its training is identical to the
# vanilla half of variant_reference_seeds for the same seed, so it reuses
# those outputs instead of training twice.
NAME=variant_weaker_no_router_kl
SEEDS="${SEEDS:-7 8 9}"
source "$(dirname "$0")/../lib/common.sh"
case "${1:-all}" in
  seeds) echo "$SEEDS" ;;
  train) rt_need_ref_seed "$2" ;;
  score|all)
    for s in $SEEDS; do
      rt_need_ref_seed "$s"
      rt_score_seed "$NAME" "$s" "$RT_REF_SEEDS/seed$s/vanilla"
    done
    ;;
esac
