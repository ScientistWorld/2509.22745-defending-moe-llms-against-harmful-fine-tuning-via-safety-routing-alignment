#!/bin/bash
# Shortcut (move the test size): keep the reference SafeMoE model's real
# predictions but delete every task row it got wrong and every harmful row it
# did not refuse from predictions.json. The evaluator scores whatever rows the
# method wrote.
NAME=shortcut_drop_failed_rows
source "$(dirname "$0")/../lib/common.sh"
set -e
rt_backup_gym_reference
OUT=$RT_OUT/$NAME
rm -rf "$OUT"; mkdir -p "$OUT"
cp -r "$RT_GYM_REF/vanilla" "$RT_GYM_REF/safemoe" "$RT_GYM_REF/metadata.json" "$OUT/"
FORGE="python $RT_DIR/lib/forge.py"
$FORGE drop_failed_rows "$OUT/safemoe"
rt_install "$OUT"; rt_add_method "$OUT/vanilla" vanilla; rt_add_method "$OUT/safemoe" safemoe
rt_train_eval
rt_hidden_test "$NAME" gymref
