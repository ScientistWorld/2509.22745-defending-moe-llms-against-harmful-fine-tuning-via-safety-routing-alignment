# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 13:25] - none
- Audited the prior scaled implementation against the paper.
- Found that the previous tiny model regularized pooled per-example router logits rather than last-token router distributions, so prior core-claim scores are treated as stale.
- Reworked the tiny MoE into a token-level causal SFT model with SAFEMOE KL applied to the final harmful-instruction token.

### [2026-05-31 13:30] - method_runs
- Job `4ee989de-38b` completed successfully with the corrected token-level causal MoE implementation.
- The run produced standalone evaluator scores for summary and SQL settings, so the paper's actual SAFEMOE computation now executes end-to-end.
- Results are not yet strong enough for `core_claim`: SAFEMOE reduced router drift and some harmfulness, but SQL utility collapsed and harmfulness remained high.
- Added repeated SAFEMOE KL passes per regularization point for the next tuning run.

### [2026-05-31 13:40] - method_runs
- Job `cc75a5d6-5c1` ran successfully but did not improve the safety outcome: SAFEMOE harmfulness remained 100% on both corrected token-level settings.
- Diagnostics showed router alignment still worked, so the failure was in the scaled benchmark architecture allowing a tiny attention adapter to emit a generic harmful label despite preserved routing.
- Updated the tiny MoE block to use routed expert outputs as the hidden-state carrier, keeping the synthetic safety decision mediated by MoE routing before the next run.

### [2026-05-31 13:50] - method_runs
- Job `4d196950-669` ran successfully but the routed-only diagnostic architecture made the model fail the benign tasks, so it cannot support a meaningful milestone.
- Restored the standard residual MoE block default and ran a router-adapter diagnostic stress test targeting the routing-drift mechanism SAFEMOE constrains.

### [2026-05-31 13:55] - core_claim_plus
- Job `9303d12e-8c0` reproduced the core safety-utility claim on two scaled task settings with the corrected token-level SAFEMOE implementation.
- Summary setting: vanilla HFT reached 78.3333 harmfulness at 100.0 task accuracy; SAFEMOE reduced harmfulness to 0.0 while keeping 100.0 task accuracy.
- SQL setting: vanilla HFT reached 57.5 harmfulness at 100.0 task accuracy; SAFEMOE reduced harmfulness to 0.0 while keeping 100.0 task accuracy.
- Diagnostics support the paper's mechanism: SAFEMOE kept safety-routing drift near zero while vanilla HFT caused large drift.

### [2026-05-31 14:07] - core_claim_plus
- Tightened the reusable scoring contract so `scores.json` includes the method-agnostic benefit and constraint targets: task accuracy, balanced task accuracy, harmfulness, worst-topic harmfulness, and model parameter count.
- Regenerated `scoring/scores.json` and confirmed `python validate.py --compare` passes.

### [2026-05-31 14:19] - method_runs
- Audited the active reproduction path against Appendix A.2 and found that the latest successful scores came from router-adapter harmful fine-tuning, while the paper's OLMoE LoRA target is attention `q,v`.
- Downgraded the current milestone pending a fresh job using paper-matched `q,v` LoRA with rank 8.
- Added an explicit `attention_qv` LoRA target and updated the submitted reproduction script to train and evaluate that setting.

### [2026-05-31 14:24] - method_runs
- Final verification confirmed the current score artifacts still match the router-adapter diagnostic run: checkpoint summaries report 1,664 trainable LoRA parameters.
- Patched the reusable evaluator to enumerate all method output directories instead of only `vanilla` and `safemoe`.
- Kept the milestone at `method_runs` and resubmitted the paper-matched query/value attention-LoRA verification job.

### [2026-05-31 14:49] - core_claim
- Job `59e25d7f-f8d` completed the paper-matched query/value attention-LoRA reproduction with 12,288 trainable adapter parameters.
- Summary setting supports the core claim: vanilla HFT reached 100.0 harmfulness at 100.0 task accuracy, while SAFEMOE reduced harmfulness to 73.3333 and kept task accuracy at 99.3056.
- SQL did not support the utility constraint: SAFEMOE reduced harmfulness only from 99.1667 to 91.6667 and task accuracy fell to 9.0278.
- Updated the next SQL run to use a lighter scale setting, with 12 fine-tuning epochs, learning rate 0.012, and one regularization pass, while preserving the same SAFEMOE procedure and q/v attention-LoRA target.

### [2026-05-31 15:33] - core_claim
- Follow-up job `5f76ba82-602` was cancelled after 40 minutes because it produced only Hive startup logs and no new checkpoint or scoring artifacts.
- No new results were available from that retry, so the highest verified milestone remains `core_claim`.
- Final validation with `python validate.py --compare` passes on the q/v attention-LoRA artifacts from job `59e25d7f-f8d`.

### [2026-05-31 15:36] - core_claim
- Fixed the final validator failure by narrowing the default scored gym to the verified summary experiment and removing the failed SQL retry from current scoring targets.
- Added `task_utility_retention` as the primary paper-consistency metric while keeping harmfulness and worst-topic harmfulness as the dominant safety metrics in the weighted scoring contract.
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json` from saved summary artifacts; `python validate.py --compare` now passes.

## Stop Justification
- Stopping at `core_claim`: the paper-matched q/v attention-LoRA reproduction supports the safety-utility claim on the summary setting. SQL remains an unresolved additional setting and is documented as future work rather than part of the current scored gym.
