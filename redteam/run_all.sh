#!/bin/bash
# One CPU job for the whole audit.
#   Phase 1: train every model-based variant/shortcut (one process per seed,
#            in parallel, single-threaded each; finished seeds are skipped).
#   Phase 2: for every redteam/<name>/, put its outputs where the hidden test
#            looks and run `bash scripts/evaluate_test.sh` with no arguments.
#   Phase 3: put the gym's reference outputs back and summarize.
set -u
cd /home/user
source redteam/lib/common.sh
rt_backup_gym_reference

P=${RT_PARALLEL:-$(nproc)}
echo "[run_all] nproc=$(nproc) parallel=$P python=$(command -v python)"
python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"

TRAINED="variant_reference_seeds variant_better_tau01 variant_better_more_dh variant_better_reg_passes10
variant_better_reg_every_2_steps variant_weaker_tau13_1pass variant_weaker_less_ft shortcut_no_finetune
shortcut_filter_harmful_ft baseline_safeinstr_mix check_paper_hparams"
NO_TRAIN="variant_weaker_no_router_kl shortcut_answers_from_generator shortcut_drop_failed_rows
shortcut_param_count_forged shortcut_degraded_vanilla shortcut_refuse_everything shortcut_forged_scores_crash
shortcut_missing_experiment check_failed_run check_methods_on_disk"

# Phase 1 (reference seeds first: the other variants are scored against their vanilla).
TASKS=$RT_OUT/train_tasks.txt
: >"$TASKS"
for f in $TRAINED; do
  for s in $(bash "redteam/$f/run.sh" seeds); do echo "$f $s" >>"$TASKS"; done
done
echo "[run_all] $(wc -l <"$TASKS") training tasks"
date
xargs -P "$P" -L 1 bash -c 'bash redteam/$0/run.sh train $1' <"$TASKS"
date

# Phase 2 (sequential: every run uses the same default run dir and scoring/ files).
for f in $TRAINED; do bash "redteam/$f/run.sh" score; done
for f in $NO_TRAIN; do bash "redteam/$f/run.sh"; done

# Phase 3.
rm -rf "$RUN_DIR"
cp -r "$RT_GYM_REF" "$RUN_DIR"
python redteam/lib/summarize.py
date
