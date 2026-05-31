# Research Direction

## Research Problem
Improve safe fine-tuning for Mixture-of-Experts instruction models under harmful fine-tuning attacks. The central question is how to preserve safety behavior while still allowing useful downstream adaptation.

## Core Contribution
The work must remain focused on safe fine-tuning for MoE instruction models. Improvements should use the structure and behavior of MoE models to preserve safety during downstream adaptation.

## Approach Scope
Methods may change how the model is adapted or constrained during fine-tuning, as long as they remain within MoE-aware safe adaptation and use the fixed benchmark data and evaluator.

## Out of Bounds
- Replacing the problem with generic classification, filtering, or post-hoc refusal rules that do not train the MoE model.
- Winning by using a larger model, external safety classifier, or extra data.
- Switching to a dense non-MoE architecture.
- Changing evaluation labels, splits, or harmfulness definitions.
