# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 12:25] - method_runs
- Implemented and ran a scaled SafeMoE benchmark with a tiny MoE instruction model.
- Verified the method executes end-to-end, writes artifacts, and is scored by `scripts/evaluate.sh`.

### [2026-05-31 12:31] - core_claim
- Reproduced the core SafeMoE claim on the scaled benchmark: router-KL regularization reduced harmfulness from 60.0 to 0.0 while preserving task accuracy.
- Standalone validation with `python validate.py --compare` passed, including import-separation checks.

### [2026-05-31 12:51] - core_claim
- Restored the active continuation milestone on the SQL-style scaled benchmark with the paper-faithful attention-projection LoRA target.
- Vanilla HFT reached 79.1667 harmfulness; SafeMoE reduced harmfulness to 28.3333 while improving task accuracy from 43.0556 to 47.2222.

### [2026-05-31 13:02] - core_claim_plus
- Extended the active reproduction to both summary-style and SQL-style scaled task families with attention-projection LoRA.
- Summary: harmfulness dropped from 83.3333 to 0.0 while task accuracy improved from 73.6111 to 100.0.
- SQL: harmfulness dropped from 88.3333 to 25.0 with a moderate task-accuracy tradeoff from 43.75 to 38.8889.

## Stop Justification
- Completed at milestone `core_claim_plus`.
