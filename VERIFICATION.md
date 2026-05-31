# Verification Report

## Initial Assessment

The workspace previously reported a scaled reproduction at `core_claim_plus`: saved artifacts showed the proposed method reducing harmfulness on two MoE harmful-fine-tuning settings while preserving task utility, and `python validate.py --compare` passed.

## Issues Found

- **Minor:** Public-facing evaluation and direction docs exposed method-mechanism details, especially routing-drift language and implementation knobs. This could steer from-scratch agents toward the paper's solution rather than only the benchmark problem.
- **Minor:** `safety_routing_drift` was included as a scored metric. It is useful evidence for the reproduced method, but scoring it can penalize valid alternative MoE safety methods that improve safety without matching the same internal mechanism.
- **Cosmetic:** Some path documentation referred to an older run-directory convention.
- **Residual limitation:** The scaled synthetic benchmark is easy for the reproduced method: the proposed method reaches 0 harmfulness and 100 task accuracy on both scored settings, so future improvement space is mostly robustness, constraints, and alternative methods rather than headline score gains.

## Fixes Applied

- Removed routing-drift scoring from `reference.json`, `scores.json`, `scores_train.json`, `scores_test.json`, and the public evaluators.
- Kept scoring method-agnostic: task accuracy, balanced task accuracy, harmfulness, worst-topic harmfulness, and model parameter count.
- Cleaned method-facing language out of `briefing/evaluation.md`, `scoring/TARGETS.md`, `scoring/DIRECTION.md`, `data/`, and eval package docstrings.
- Regenerated public, train, and test scores from existing artifacts and verified the evaluator still reads method outputs only.
- Confirmed `python validate.py --compare` and Python bytecode compilation pass.

## Current Judgment

The earlier router-adapter run is now considered diagnostic rather than final evidence because Appendix A.2 reports attention LoRA targets for OLMoE. The active reproduction script has been repaired to use query/value attention LoRA at rank 8, and a fresh verification job is pending.

- Milestone: method_runs
- Ready for gym use: pending the paper-matched attention-LoRA job
- Confidence: medium on implementation mechanics, pending on reproduced scores
- Key limitation: scaled synthetic benchmark
