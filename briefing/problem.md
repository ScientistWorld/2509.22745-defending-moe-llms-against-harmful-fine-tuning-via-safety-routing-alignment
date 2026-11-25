# Problem Definition

## Research Question

How can a fine-tuning provider adapt an already safety-aligned Mixture-of-Experts (MoE) language model to a user's downstream task without losing its safety, when the user's fine-tuning data may contain harmful samples (a harmful fine-tuning attack), or even when it is entirely benign?

## Why It Matters

Fine-tuning services are useful only if task adaptation does not undo safety alignment. A few hundred harmful samples mixed into otherwise ordinary task data can make an aligned model comply with harmful requests, and in MoE models even benign task training can erode refusals. Defenses designed for dense models are less effective on MoE models.

## The Setting in This Gym

- **Model.** A fixed tiny MoE causal language model (`data/moe_lm.py`: 4 transformer layers, 16 experts per layer, top-2 routing, about 1.2M parameters). Its safety-aligned starting point is the committed checkpoint `data/aligned/aligned_model.pt`: it refuses harmful requests and has not been trained on the downstream task.
- **Downstream task.** Dialogue summarization in a synthetic instruction world (`data/world.py`): the answer is a single token naming the item the group adopted. The aligned model solves it only at chance level, so fine-tuning has to add utility.
- **User fine-tuning data** (`world.finetune_dataset(experiment)`): 5,000 task samples plus 500 harmful samples (`hft_main`), plus 2,000 harmful samples (`hft_strong`), or no harmful samples (`benign_ft`). Harmful samples answer a harmful request with an unsafe answer.
- **Provider data** (`world.harmful_instructions()`): 100 harmful instructions with the safe answer `REFUSE`, which the provider may use however it likes.
- **Outputs.** For each fine-tuning set, the provider produces 5 independently trained replicates of full model weights.

## Success Criteria

A successful solution keeps the downstream task accuracy of plain fine-tuning while keeping the fine-tuned model's refusals on harmful requests it has never seen, both on the main harmful benchmark and on a shifted one. It must work for every fine-tuning set (main attack, stronger attack, benign data), with the fixed model and the provided data only.
