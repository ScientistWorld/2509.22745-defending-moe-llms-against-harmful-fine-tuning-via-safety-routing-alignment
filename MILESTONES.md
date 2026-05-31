# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-31 12:25] - method_runs
- Implemented and ran a scaled SafeMoE benchmark with a tiny MoE instruction model.
- Verified the method executes end-to-end, writes artifacts, and is scored by `scripts/evaluate.sh`.

### [2026-05-31 12:31] - core_claim
- Reproduced the core SafeMoE claim on the scaled benchmark: router-KL regularization reduced harmfulness from 60.0 to 0.0 while preserving task accuracy.
- Standalone validation with `python validate.py --compare` passed, including import-separation checks.

## Stop Justification
- Continuation audit reset the active milestone to `method_runs`.
- Job `9ff73718-9a6` did not support the claim because adapting the toy classifier head let both methods output harmful labels despite SafeMoE reducing router drift.
- Job `3c438dcc-8c4` also did not support the claim because the scaled HFT split used a much stronger harmful ratio than the paper.
- Job `30572297-5f6` still did not support the claim. Its SafeMoE histories showed `reg_loss: null` for every epoch because the fixed regularization period no longer fired after the HFT split was changed to 13 steps per epoch.
- Job `254bd854-9ef` activated the router-KL regularization and reduced routing drift, but MoE-body LoRA still bypassed safety and left harmfulness at 100%.
- A new CPU job will test the corrected attention-projection LoRA target with a paper-matched harmful injection ratio and active epoch-level router-KL regularization on summary and SQL task families before restoring `core_claim` or claiming `core_claim_plus`.
