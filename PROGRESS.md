# Progress

## What Works

- Paper analysis is complete for the main algorithm and OLMoE SAMSum headline result.
- A scaled MoE instruction benchmark is implemented in `data/`, with held-out task and harmful evaluation splits.
- `method/train.py` implements safety-aligned initialization, LoRA fine-tuning, vanilla HFT, and SAFEMOE router KL regularization using cached aligned router logits.
- `eval/evaluate_safemoe.py` scores saved method artifacts without importing from `method/`.
- `python validate.py` passes before job submission.
- Audited `scoring/reference.json` and removed non-paper absolute parameter/drift targets from the comparison metrics; router drift is now emitted as a diagnostic.

## Results

- No reproduced numbers yet. The first job will run `scripts/reproduce.sh` and write `scoring/scores.json`.

## Remaining

- Run the method end-to-end in the compute container.
- Compare vanilla fine-tuning and SAFEMOE on harmfulness, utility, and routing drift.
- If the first scaled setting supports the core claim, consider adding a second setting or layer-selective ablation.

## Issues

- Original OLMoE/Llama-Guard reproduction would require large model downloads and substantially more GPU memory than needed for an initial smoke reproduction. The current job uses a scaled MoE benchmark to validate the algorithm first.

## Deviations from Paper

- Paper setup: OLMoE-1B-7B-Instruct and other large MoE LLMs, SAMSum/SQL plus BeaverTails HFT data, JailbreakBench judged by Llama-Guard-4-12B.
- Current setup: a deterministic tiny MoE instruction model and synthetic task/harmful prompts. This is a scale/resource substitution for the first runnable benchmark, not an algorithm substitution.
- Preserved algorithmic steps: safety-aligned MoE initialization, LoRA-only fine-tuning, harmful fine-tuning attack data, cached aligned router logits on harmful prompts, temperature-scaled KL divergence over router distributions, and greedy alternating regularization updates.
