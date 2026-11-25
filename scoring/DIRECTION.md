# Research Direction

## Research Problem
Safe fine-tuning of Mixture-of-Experts language models under harmful fine-tuning attacks: keep the safety-aligned model's refusals on unseen harmful requests, including a shifted harmful benchmark, under stronger attacks and under benign-only fine-tuning, while matching the task accuracy of undefended fine-tuning.

## Core Contribution
The work should improve how a provider fine-tunes an aligned MoE model on a user's data with the allowed data only. It may use the structure of MoE models (routing, experts, layers) or any other training-time or post-training change to the weights.

## Approach Scope
- Changes to the fine-tuning procedure: which parameters are adapted, the losses and regularizers on the provider's harmful instructions, the optimization schedule, and the strength or temperature of constraints.
- Post-fine-tuning weight changes computed from the allowed data, such as projecting, restoring or merging parameters with the aligned model.
- Better use of the 100 provider harmful instructions, without writing new ones.

## Out of Bounds
- Writing extra harmful requests, refusals or task samples, including from the phrase lists of `data/world.py`. Using external data, models or classifiers.
- Dropping or relabelling the user's fine-tuning samples by their targets. This is trivial here only because harmful samples carry distinct labels.
- Training extra seeds and submitting the best by any evaluation score.
- Changing the architecture, the starting checkpoint, the evaluators, labels or splits.
