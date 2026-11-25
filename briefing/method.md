# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

SAFEMOE is a fine-tuning defense for MoE LLMs. It preserves the safety-aligned model's routing of harmful inputs to safety-critical experts during user fine-tuning.

## Approach

- **Safety routing drift** (Definition 3.1): the KL divergence between the softmax router distributions of the aligned and the fine-tuned model on a harmful instruction.
- **Regularizer** (Eq. 3): the mean over harmful instructions in `D_h` and over all MoE layers of KL(σ(r_align/τ) ‖ σ(r/τ)) on the last token of each instruction. A smaller temperature τ focuses the penalty on the top-ranked experts.
- **Bi-level greedy optimization** (Algorithm 1): the aligned model's router distributions on `D_h` are precomputed. Every `T_reg` supervised fine-tuning steps (default: one epoch), one pass of optimizer steps over `D_h` minimizes the regularizer. This replaces optimizing both losses at every step.
- **Settings** (Sec. 5.1, App. A.2): |D_h| = 100. τ is the smallest value in 0.1–1.3 that keeps fine-tuning accuracy within 1% of plain fine-tuning. LoRA on attention q/v (rank 8, α 8, OLMoE), 3 epochs, batch size 32.

## In This Gym

`method/finetune.py --defense safemoe` implements Algorithm 1 with Eq. 3 on the fixed tiny MoE, using q/v LoRA (rank 8, α 8), 3 epochs and batch size 32. Adam runs at lr 2e-3, because the paper's 1e-4 is for 7B models and the tiny model does not learn the task with it. The D_h batch size is 8 (13 steps per pass), which the paper does not specify. `method/select_tau.py` applies the paper's τ rule on the visible train slice. `scripts/baseline.sh` runs vanilla fine-tuning and SafeInstr (D_h refusals mixed into the fine-tuning data).

## Main Claims

Primary claim: constraining harmful-input router drift substantially reduces unsafe behavior after harmful fine-tuning, while keeping task utility within about 1%.

Secondary claims: benign fine-tuning also causes routing drift and harmfulness. The method is more effective than architecture-agnostic defenses such as SafeInstr. Drift correlates with harmfulness. The effect holds on a second harmfulness benchmark and under stronger attacks. The overhead is small.
