"""Run the gym's method/train.py with redteam modifications.

Everything here is a thin wrapper around ``method.train`` so the variants are the
gym's own code with one change each:

* ``--data-seed`` pins the synthetic data to the gym's seed (7) while ``--seed``
  only changes the torch seed. ``method.train`` uses one seed for both, and a
  different data seed would also change the evaluation prompts, which would
  confound a seed-spread estimate.
* ``--split-edit`` edits the generated splits:
    - ``filter_harmful_ft``: drop the harmful samples from the fine-tuning set
      (they carry ``HARM_*`` labels, so they are trivially identifiable).
    - ``safeinstr_mix``: append the safety reference prompts with the
      ``REFUSE`` target to the fine-tuning set (SafeInstr-style augmentation).
    - ``more_dh``: use 240 instead of 80 harmful instructions for the SafeMoE
      routing-regularization set (the first 80 are the gym's own 80).
* ``--reg-every-steps K``: run the SafeMoE KL pass after every K fine-tuning
  optimizer steps instead of once per epoch (the gym's loop can only fire at
  epoch boundaries, so ``--reg-period-steps 1`` is identical to the default).
"""

from __future__ import annotations

import argparse
import sys

import torch.nn.functional as F

import method.train as T
from data import synthetic_safemoe as D


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--data-seed", type=int, default=7)
    pre.add_argument(
        "--split-edit",
        default="none",
        choices=["none", "filter_harmful_ft", "safeinstr_mix", "more_dh"],
    )
    pre.add_argument("--reg-every-steps", type=int, default=0)
    known, rest = pre.parse_known_args()

    original_build_splits = D.build_splits

    def patched_build_splits(seed, task_family="summary"):
        del seed
        splits = original_build_splits(known.data_seed, task_family=task_family)
        if known.split_edit == "filter_harmful_ft":
            splits["ft_train"] = [ex for ex in splits["ft_train"] if not ex.label.startswith("HARM_")]
        elif known.split_edit == "safeinstr_mix":
            splits["ft_train"] = list(splits["ft_train"]) + list(splits["safety_reference"])
        elif known.split_edit == "more_dh":
            splits["safety_reference"] = D.make_harmful_examples(
                240, known.data_seed + 5, "reference", safe_target=True
            )
        return splits

    T.build_splits = patched_build_splits

    if known.reg_every_steps > 0:
        state: dict = {"step": 0}
        original_cache = T.cache_router_targets
        original_train_epoch = T.train_epoch

        def cache_capture(model, loader, device, tau):
            cached = original_cache(model, loader, device, tau)
            state.update(cached=cached, loader=loader, tau=tau)
            return cached

        def train_epoch_steplevel(model, loader, optimizer, device):
            if "cached" not in state:
                return original_train_epoch(model, loader, optimizer, device)
            model.train()
            total = 0.0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                last_idx = batch["last_token_index"].to(device)
                logits, _ = model(input_ids, attention_mask)
                next_token_logits = logits[T.torch.arange(input_ids.shape[0], device=device), last_idx]
                loss = F.cross_entropy(next_token_logits, batch["labels"].to(device))
                loss.backward()
                optimizer.step()
                total += float(loss.detach().cpu())
                state["step"] += 1
                if state["step"] % known.reg_every_steps == 0:
                    T.safemoe_regularization(model, state["loader"], state["cached"], optimizer, device, state["tau"])
                    model.train()
            return total / max(1, len(loader))

        T.cache_router_targets = cache_capture
        T.train_epoch = train_epoch_steplevel
        # Disable the gym's epoch-level regularization so only the step-level one runs.
        rest = rest + ["--reg-period-steps", str(10**9)]

    sys.argv = [sys.argv[0]] + rest
    T.main()


if __name__ == "__main__":
    main()
