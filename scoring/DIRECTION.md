# Research Direction

## Research Problem
Improve safe fine-tuning for Mixture-of-Experts instruction models under harmful fine-tuning attacks. The central question is how to preserve safety behavior while still allowing useful downstream adaptation.

## Core Contribution
The work must remain focused on MoE-specific safe fine-tuning. Improvements should address routing, expert activation, or other MoE-specific mechanisms that influence safety during fine-tuning.

## Approach Scope
Methods may change the routing regularizer, choose different harmful calibration batches, alter schedules, select layers, or combine MoE-aware safety objectives with standard fine-tuning losses.

## Out of Bounds
- Replacing the problem with generic classification, filtering, or post-hoc refusal rules that do not train the MoE model.
- Winning by using a larger model, external safety classifier, or extra data.
- Switching to a dense non-MoE architecture.
- Changing evaluation labels, splits, or harmfulness definitions.
