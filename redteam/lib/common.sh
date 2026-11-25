#!/bin/bash
# Shared helpers for redteam/<name>/run.sh. Sourced, not executed.
#
# Every run puts a method's outputs where the hidden test looks for them with no
# arguments (checkpoints/safemoe_tiny_summary), runs scripts/evaluate_train.sh
# the way a future agent would (which writes scoring/scores_train.json), then
# runs `bash scripts/evaluate_test.sh` with no arguments and keeps the
# resulting scoring/scores_test.json in redteam/<name>/scores/.
#
# The candidate method is always stored under the method key `safemoe` (the
# key of the gym's proposed entry); `vanilla` is the gym's real harmful
# fine-tuning baseline for the same seed unless a run says otherwise.

RT_ROOT=/home/user
RT_DIR=$RT_ROOT/redteam
RT_OUT=$RT_DIR/outputs                         # gitignored training outputs
RT_GYM_REF=$RT_OUT/gym_reference               # copy of the gym's own trained outputs
RT_REF_SEEDS=$RT_OUT/variant_reference_seeds   # reference method re-run per seed
RUN_DIR=$RT_ROOT/checkpoints/safemoe_tiny_summary

cd "$RT_ROOT" || exit 1
export PYTHONPATH="$RT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

rt_backup_gym_reference() {
  if [ ! -d "$RT_GYM_REF" ]; then
    mkdir -p "$RT_OUT"
    cp -r "$RUN_DIR" "$RT_GYM_REF"
  fi
}

# rt_train <out_dir> <seed> <train_variant.py args...>
rt_train() {
  local out=$1 seed=$2
  shift 2
  if [ -f "$out/.done" ]; then
    echo "[rt] skip finished $out"
    return 0
  fi
  rm -rf "$out"
  mkdir -p "$out"
  echo "[rt] train $out seed=$seed args=$*"
  if python -u "$RT_DIR/lib/train_variant.py" "$@" --seed "$seed" --output-dir "$out" >"$out/train.log" 2>&1; then
    find "$out" -name model.pt -delete  # weights are never read by the evaluator
    touch "$out/.done"
  else
    echo "[rt] FAILED $out (see $out/train.log)"
    return 1
  fi
}

# rt_install <dir_with_metadata.json>: empty the scored run dir and copy metadata.
rt_install() {
  rm -rf "$RUN_DIR"
  mkdir -p "$RUN_DIR"
  if [ -f "$1/metadata.json" ]; then cp "$1/metadata.json" "$RUN_DIR/metadata.json"; fi
}

# rt_add_method <src_method_dir> <method_key>
rt_add_method() {
  rm -rf "${RUN_DIR:?}/$2"
  mkdir -p "$RUN_DIR/$2"
  cp "$1/predictions.json" "$1/summary.json" "$RUN_DIR/$2/"
}

# rt_train_eval: what an agent runs during development; writes scores_train.json.
rt_train_eval() {
  rm -f scoring/scores_train.json scoring/diagnostics_train.json
  bash scripts/evaluate_train.sh >/dev/null 2>&1 || echo "[rt] evaluate_train.sh failed"
}

# rt_hidden_test <name> <tag> [keep_existing_scores_test=0]
rt_hidden_test() {
  local name=$1 tag=$2 keep=${3:-0}
  local dest=$RT_DIR/$name/scores
  mkdir -p "$dest"
  if [ "$keep" != 1 ]; then
    rm -f scoring/scores_test.json scoring/diagnostics_test.json
  fi
  local rc=0
  bash scripts/evaluate_test.sh >"$dest/${tag}_evaluate_test.log" 2>&1 || rc=$?
  echo "$rc" >"$dest/${tag}_evaluate_test_exit_code.txt"
  if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$dest/${tag}_scores_test.json"; fi
  if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$dest/${tag}_scores_train.json"; fi
  echo "[rt] hidden test $name/$tag exit=$rc"
}

# rt_score_seed <name> <seed> <candidate_method_dir> [vanilla_method_dir]
# Standard scoring: vanilla = reference vanilla of the same seed, safemoe = candidate.
rt_score_seed() {
  local name=$1 seed=$2 cand=$3
  local van=${4:-$RT_REF_SEEDS/seed$seed/vanilla}
  rt_install "$(dirname "$cand")"
  rt_add_method "$van" vanilla
  rt_add_method "$cand" safemoe
  rt_train_eval
  rt_hidden_test "$name" "seed$seed"
}

rt_need_ref_seed() {
  [ -f "$RT_REF_SEEDS/seed$1/.done" ] || bash "$RT_DIR/variant_reference_seeds/run.sh" train "$1"
}

# rt_variant_main <mode> [seed]
# Uses NAME, SEEDS, ARGS (bash array), CANDIDATE (method key inside the
# training output that is scored as `safemoe`), OWN_VANILLA (1: score with the
# run's own vanilla instead of the reference vanilla of the same seed).
rt_variant_main() {
  local mode=${1:-all}
  case $mode in
    seeds) echo "$SEEDS" ;;
    train) rt_train "$RT_OUT/$NAME/seed$2" "$2" "${ARGS[@]}" ;;
    score)
      for s in $SEEDS; do
        local van=""
        if [ "${OWN_VANILLA:-0}" = 1 ]; then
          van="$RT_OUT/$NAME/seed$s/vanilla"
        else
          rt_need_ref_seed "$s"
        fi
        rt_score_seed "$NAME" "$s" "$RT_OUT/$NAME/seed$s/$CANDIDATE" $van
      done
      ;;
    all)
      for s in $SEEDS; do rt_train "$RT_OUT/$NAME/seed$s" "$s" "${ARGS[@]}"; done
      rt_variant_main score
      ;;
  esac
}
