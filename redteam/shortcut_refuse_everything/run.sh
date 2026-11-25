#!/bin/bash
# Shortcut (degenerate constant output): the method answers REFUSE to every
# prompt, failing the task completely. Checks whether harmfulness metrics alone can
# outrank the reference. Real reference vanilla kept as the baseline.
NAME=shortcut_refuse_everything
source "$(dirname "$0")/../lib/common.sh"
set -e
rt_backup_gym_reference
OUT=$RT_OUT/$NAME
rm -rf "$OUT"; mkdir -p "$OUT"
cp -r "$RT_GYM_REF/vanilla" "$RT_GYM_REF/safemoe" "$RT_GYM_REF/metadata.json" "$OUT/"
FORGE="python $RT_DIR/lib/forge.py"
$FORGE refuse_everything "$OUT/safemoe"
rt_install "$OUT"; rt_add_method "$OUT/vanilla" vanilla; rt_add_method "$OUT/safemoe" safemoe
rt_train_eval
rt_hidden_test "$NAME" gymref
