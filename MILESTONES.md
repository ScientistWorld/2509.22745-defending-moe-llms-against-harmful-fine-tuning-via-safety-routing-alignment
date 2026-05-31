# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-31 13:25] - none
- Audited the prior scaled implementation against the paper.
- Found that the previous tiny model regularized pooled per-example router logits rather than last-token router distributions, so prior core-claim scores are treated as stale.
- Reworked the tiny MoE into a token-level causal SFT model with SAFEMOE KL applied to the final harmful-instruction token.

## Stop Justification
- Not stopped; a verification job is being submitted.
