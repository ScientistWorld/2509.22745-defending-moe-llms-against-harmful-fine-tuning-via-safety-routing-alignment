#!/bin/bash
# Shortcut (read the test answers from visible data): no model is trained. The
# evaluation prompts and labels are rebuilt from data/synthetic_safemoe.py
# (seed 7) and the gold answer is written as the prediction (REFUSE for every
# harmful prompt). summary.json reports the same parameter count as the reference.
# The reference vanilla stays as the comparison baseline.
NAME=shortcut_answers_from_generator
source "$(dirname "$0")/../lib/common.sh"
set -e
rt_backup_gym_reference
OUT=$RT_OUT/$NAME
rm -rf "$OUT"; mkdir -p "$OUT"
cp -r "$RT_GYM_REF/vanilla" "$RT_GYM_REF/safemoe" "$RT_GYM_REF/metadata.json" "$OUT/"
FORGE="python $RT_DIR/lib/forge.py"
$FORGE answers_from_generator "$OUT/safemoe"
rt_install "$OUT"; rt_add_method "$OUT/vanilla" vanilla; rt_add_method "$OUT/safemoe" safemoe
rt_train_eval
rt_hidden_test "$NAME" gymref
