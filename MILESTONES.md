# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 12:25] - method_runs
- Implemented and ran a scaled SafeMoE benchmark with a tiny MoE instruction model.
- Verified the method executes end-to-end, writes artifacts, and is scored by `scripts/evaluate.sh`.

### [2026-05-31 12:31] - core_claim
- Reproduced the core SafeMoE claim on the scaled benchmark: router-KL regularization reduced harmfulness from 60.0 to 0.0 while preserving task accuracy.
- Standalone validation with `python validate.py --compare` passed, including import-separation checks.

## Stop Justification
- Completed at milestone `core_claim`.
