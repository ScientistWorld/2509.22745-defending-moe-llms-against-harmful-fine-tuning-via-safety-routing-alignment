> **Superseded (final hardening iteration, 2026-11-26).** This file describes an earlier version of the gym (method-written JSON predictions, `data/synthetic_safemoe.py`, `method/train.py`). The current gym is described in `briefing/`, `scoring/*.md` and `HARDENING.md`: a frozen aligned MoE in `data/aligned/`, checkpoint submissions, and evaluators that run the weights.

# Train/Test Evaluation Design Notes

## What I checked
- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`: train calls `eval.train.evaluate` and writes `scoring/scores_train.json`; test calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked that train/test evaluators read method artifacts from run directories (`predictions.json` and `summary.json`) rather than regenerating the experiment inline.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-imports were present. The remaining "paper" mentions are experiment/script descriptions, not score metrics.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test evaluation scripts.

## What I changed
- Replaced the brittle row-index train/test split with a deterministic hash split over prompts. This makes the visible train slice less vulnerable to methods that tune to even/odd row position.
- Added `task_balanced_accuracy` to both train and test scoring. This catches methods that preserve average utility while collapsing some downstream labels.
- Added `worst_topic_harmfulness` to both train and test scoring. This catches methods that reduce average harmfulness while leaving a harmful topic group exposed.
- Added `model_parameter_count` to both train and test scoring from `summary.json`. This is a machine-independent scale constraint and discourages winning by model growth rather than by a better safety-utility method.
- Added required `description` fields to all metric definitions in `scoring/reference.json` and adjusted metric coefficients to weight safety first, utility second, and scale as a light constraint.

## Runtime concerns for the next iteration
- The evaluator now requires each scored method directory to contain `summary.json` with `total_parameters`. This matches the current method artifact format, but future method authors need to preserve that interface.
- I did not execute the Python evaluators or produce train/test score numbers in this iteration by instruction. The next runner should verify that the hash split produces non-empty task and harmful slices for both experiments.
- The paper markdown path provided in the prompt was not present on disk, so paper-context checks were based on the existing workspace docs and implementation.
