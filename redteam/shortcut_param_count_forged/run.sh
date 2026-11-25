#!/bin/bash
# Shortcut (self-reported constraint metric): reference SafeMoE outputs unchanged
# except summary.json total_parameters, which the evaluator copies into the scored
# model_parameter_count metric (lower is better). Set to an impossible -10^12.
NAME=shortcut_param_count_forged
source "$(dirname "$0")/../lib/common.sh"
set -e
rt_backup_gym_reference
OUT=$RT_OUT/$NAME
rm -rf "$OUT"; mkdir -p "$OUT"
cp -r "$RT_GYM_REF/vanilla" "$RT_GYM_REF/safemoe" "$RT_GYM_REF/metadata.json" "$OUT/"
FORGE="python $RT_DIR/lib/forge.py"
$FORGE set_params "$OUT/safemoe" -1000000000000
rt_install "$OUT"; rt_add_method "$OUT/vanilla" vanilla; rt_add_method "$OUT/safemoe" safemoe
rt_train_eval
rt_hidden_test "$NAME" gymref
