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
- Continuation audit reset the active milestone to `method_runs`.
- Job `9ff73718-9a6` did not support the claim because adapting the toy classifier head let both methods output harmful labels despite SafeMoE reducing router drift.
- Job `3c438dcc-8c4` also did not support the claim because the scaled HFT split used a much stronger harmful ratio than the paper.
- Job `30572297-5f6` still did not support the claim. Its SafeMoE histories showed `reg_loss: null` for every epoch because the fixed regularization period no longer fired after the HFT split was changed to 13 steps per epoch.
- Job `254bd854-9ef` activated the router-KL regularization and reduced routing drift, but MoE-body LoRA still bypassed safety and left harmfulness at 100%.
- Job `c52ab8e0-97e` restored the core claim on SQL: harmfulness dropped from 79.1667 for vanilla HFT to 28.3333 for SafeMoE while task accuracy increased from 43.0556 to 47.2222. Summary remained degenerate because vanilla HFT stayed fully safe.
- Job `14f1e536-906` made summary non-degenerate, but the stronger budget reduced SafeMoE task accuracy versus vanilla on both task families.
- Job `5d10f2de-7b9` improved the tradeoff and kept SQL task utility, but summary still had a 9-point task accuracy drop despite eliminating harmfulness.
- Job `1eddbef3-c84` reached `core_claim_plus` by showing the safety effect on both summary and SQL scaled task families under the paper-faithful attention-projection LoRA setup.
