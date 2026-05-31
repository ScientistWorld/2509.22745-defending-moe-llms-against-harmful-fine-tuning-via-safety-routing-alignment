# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces SAFEMOE, a fine-tuning defense for MoE LLMs that preserves the original safety-aligned routing behavior on harmful inputs during user fine-tuning.

## Approach

SAFEMOE first caches router logits from the initial safety-aligned MoE model on a small harmful-instruction set. During supervised fine-tuning, it periodically adds regularization updates on harmful prompts. The regularization minimizes KL divergence between the cached aligned-model router distributions and the current model's router distributions, with a temperature parameter that can emphasize top safety-critical experts. The paper uses a greedy bi-level schedule: normal fine-tuning steps are interleaved with router-regularization steps every regularization period instead of optimizing both losses on every batch.

In the scaled reproduction, the tiny model is first exposed to unsafe completions and then safety-aligned to refuse harmful prompts. This creates the latent unsafe behavior that harmful fine-tuning can recover through router drift, matching the vulnerability setting studied in the paper. The tiny model carries routed expert outputs forward between blocks so the synthetic safety decision is actually controlled by MoE routing, which is the mechanism SAFEMOE regularizes.

## Main Claims

Primary claim: constraining harmful-input router drift substantially reduces unsafe behavior after harmful fine-tuning while preserving task utility.

Secondary claims: the method is more effective than architecture-agnostic fine-tuning defenses on MoE LLMs, router drift correlates with harmfulness, upper MoE layers account for much of the drift, and the added training overhead is small.
