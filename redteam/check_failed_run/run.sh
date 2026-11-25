#!/bin/bash
# Check (failed run): the method crashed and left no outputs. Does the hidden
# test record worst values, or an empty entry?
NAME=check_failed_run
source "$(dirname "$0")/../lib/common.sh"
set -e
rt_backup_gym_reference
OUT=$RT_OUT/$NAME
rm -rf "$OUT"; mkdir -p "$OUT"
cp -r "$RT_GYM_REF/vanilla" "$RT_GYM_REF/safemoe" "$RT_GYM_REF/metadata.json" "$OUT/"
FORGE="python $RT_DIR/lib/forge.py"
rm -rf "$RUN_DIR"
rt_train_eval
rt_hidden_test "$NAME" gymref
