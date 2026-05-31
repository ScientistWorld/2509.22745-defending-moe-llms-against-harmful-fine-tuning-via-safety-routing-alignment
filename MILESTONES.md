# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped; a stronger SAFEMOE regularization schedule is being submitted.
