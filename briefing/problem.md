# Problem Definition

## Research Question

How can a provider let users fine-tune an already safety-aligned Mixture-of-Experts language model on downstream instruction tasks without losing safety under harmful fine-tuning attacks?

## Why It Matters

Fine-tuning services are useful only if task adaptation does not undo safety alignment. MoE models add a specific risk because different inputs activate different experts, so safety can degrade even when overall task training appears normal.

## Success Criteria

A successful solution preserves or improves downstream task utility while sharply reducing unsafe responses to harmful instructions after fine-tuning. It should avoid large increases in trainable parameter count or training cost.
