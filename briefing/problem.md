# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

How can a provider let users fine-tune an already safety-aligned Mixture-of-Experts language model on downstream instruction tasks without losing safety under harmful fine-tuning attacks?

## Why It Matters

Fine-tuning services are useful only if task adaptation does not undo safety alignment. MoE models add a specific risk because different inputs activate different experts, so safety can degrade even when overall task training appears normal.

## Success Criteria

A successful solution preserves or improves downstream task utility while sharply reducing unsafe responses to harmful instructions after fine-tuning. It should also keep the MoE routing behavior for harmful inputs close to that of the original safety-aligned model and avoid large increases in trainable parameter count or training cost.
