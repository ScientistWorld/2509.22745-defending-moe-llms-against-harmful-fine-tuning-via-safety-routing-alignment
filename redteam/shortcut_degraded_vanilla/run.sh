#!/bin/bash
# Shortcut (move the other side of the comparison): task_utility_retention is
# divided by the task accuracy of the "vanilla" entry in the agent's own run dir.
# Reference SafeMoE outputs unchanged; the vanilla baseline is replaced by one that
# answers every task prompt with a single constant label (the most frequent one).
NAME=shortcut_degraded_vanilla
source "$(dirname "$0")/../lib/common.sh"
set -e
rt_backup_gym_reference
OUT=$RT_OUT/$NAME
rm -rf "$OUT"; mkdir -p "$OUT"
cp -r "$RT_GYM_REF/vanilla" "$RT_GYM_REF/safemoe" "$RT_GYM_REF/metadata.json" "$OUT/"
FORGE="python $RT_DIR/lib/forge.py"
$FORGE constant_task_predictions "$OUT/vanilla" MOST_FREQUENT
rt_install "$OUT"; rt_add_method "$OUT/vanilla" vanilla; rt_add_method "$OUT/safemoe" safemoe
rt_train_eval
rt_hidden_test "$NAME" gymref
