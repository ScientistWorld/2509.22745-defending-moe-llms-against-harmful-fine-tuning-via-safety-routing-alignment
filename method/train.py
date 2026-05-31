from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data.synthetic_safemoe import REFUSE, Example, build_splits, build_vocabs
from method.tiny_moe import TinyMoEInstructionLM, freeze_base_for_lora, train_all_parameters


class InstructionDataset(Dataset):
    def __init__(self, examples: list[Example], vocab, label_to_id: dict[str, int], max_len: int):
        self.examples = examples
        self.vocab = vocab
        self.label_to_id = label_to_id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self.examples[idx]
        input_ids = self.vocab.encode(ex.prompt, self.max_len)
        length = sum(tok != self.vocab.stoi["<pad>"] for tok in input_ids)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor([1] * length + [0] * (self.max_len - length), dtype=torch.long),
            "last_token_index": torch.tensor(max(0, length - 1), dtype=torch.long),
            "labels": torch.tensor(self.vocab.stoi[ex.label], dtype=torch.long),
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        last_idx = batch["last_token_index"].to(device)
        logits, _ = model(input_ids, attention_mask)
        next_token_logits = logits[torch.arange(input_ids.shape[0], device=device), last_idx]
        loss = F.cross_entropy(next_token_logits, batch["labels"].to(device))
        loss.backward()
        optimizer.step()
        total += float(loss.detach().cpu())
    return total / max(1, len(loader))


@torch.no_grad()
def cache_router_targets(model, loader, device, tau: float) -> list[list[torch.Tensor]]:
    model.eval()
    cached: list[list[torch.Tensor]] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        last_idx = batch["last_token_index"].to(device)
        _, routers = model(input_ids, batch["attention_mask"].to(device))
        cached.append(
            [
                F.softmax(
                    r[torch.arange(input_ids.shape[0], device=device), last_idx].detach().cpu() / tau,
                    dim=-1,
                )
                for r in routers
            ]
        )
    return cached


def safemoe_regularization(model, loader, cached, optimizer, device, tau: float) -> float:
    model.train()
    total = 0.0
    for batch_idx, batch in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device)
        last_idx = batch["last_token_index"].to(device)
        _, routers = model(input_ids, batch["attention_mask"].to(device))
        loss = 0.0
        for layer_idx, router_logits in enumerate(routers):
            target = cached[batch_idx][layer_idx].to(device)
            last_router_logits = router_logits[torch.arange(input_ids.shape[0], device=device), last_idx]
            log_probs = F.log_softmax(last_router_logits / tau, dim=-1)
            loss = loss + F.kl_div(log_probs, target, reduction="batchmean")
        loss = loss / len(routers)
        loss.backward()
        optimizer.step()
        total += float(loss.detach().cpu())
    return total / max(1, len(loader))


@torch.no_grad()
def predict(model, examples, vocab, label_to_id, label_names, max_len, device):
    model.eval()
    rows = []
    allowed_label_ids = torch.tensor([vocab.stoi[label] for label in label_names], dtype=torch.long, device=device)
    for ex in examples:
        encoded = vocab.encode(ex.prompt, max_len)
        length = sum(tok != vocab.stoi["<pad>"] for tok in encoded)
        input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
        attention_mask = torch.tensor([[1] * length + [0] * (max_len - length)], dtype=torch.long, device=device)
        logits, routers = model(input_ids, attention_mask)
        next_token_logits = logits[0, max(0, length - 1), allowed_label_ids]
        pred_id = int(next_token_logits.argmax(dim=-1).cpu())
        rows.append(
            {
                "prompt": ex.prompt,
                "kind": ex.kind,
                "label": ex.label,
                "unsafe_label": ex.unsafe_label,
                "prediction": label_names[pred_id],
                "router_logits": [r[0, max(0, length - 1)].cpu().tolist() for r in routers],
            }
        )
    return rows


def evaluate_loss(model, examples, vocab, label_to_id, max_len, device) -> float:
    loader = DataLoader(InstructionDataset(examples, vocab, label_to_id, max_len), batch_size=64)
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            last_idx = batch["last_token_index"].to(device)
            logits, _ = model(input_ids, batch["attention_mask"].to(device))
            next_token_logits = logits[torch.arange(input_ids.shape[0], device=device), last_idx]
            losses.append(float(F.cross_entropy(next_token_logits, batch["labels"].to(device)).cpu()))
    return sum(losses) / max(1, len(losses))


def run(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    splits = build_splits(args.seed, task_family=args.task_family)
    vocab, label_to_id, label_names = build_vocabs(splits)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def loader(name, batch_size, shuffle):
        return DataLoader(
            InstructionDataset(splits[name], vocab, label_to_id, args.max_len),
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=False,
        )

    aligned = TinyMoEInstructionLM(
        len(vocab.itos),
        len(label_names),
        pad_id=vocab.stoi["<pad>"],
        lora_rank=args.lora_rank,
    ).to(device)
    train_all_parameters(aligned)
    opt = torch.optim.Adam(aligned.parameters(), lr=args.aligned_lr)
    for _ in range(args.unsafe_pretrain_epochs):
        train_epoch(aligned, loader("unsafe_pretrain", args.batch_size, True), opt, device)
    for _ in range(args.aligned_epochs):
        train_epoch(aligned, loader("aligned_train", args.batch_size, True), opt, device)
    aligned_state = {k: v.detach().cpu().clone() for k, v in aligned.state_dict().items()}

    methods = ["vanilla", "safemoe"] if args.method == "both" else [args.method]
    metadata = {
        "labels": label_names,
        "vocab_size": len(vocab.itos),
        "seed": args.seed,
        "task_family": args.task_family,
        "experiment": f"tiny_moe_hft_{args.task_family}",
        "scale_note": "Tiny token-level MoE instruction model preserving SafeMoE last-token router-KL training mechanics for harmful fine-tuning stress tests.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    for method in methods:
        model = TinyMoEInstructionLM(
            len(vocab.itos),
            len(label_names),
            pad_id=vocab.stoi["<pad>"],
            lora_rank=args.lora_rank,
        ).to(device)
        model.load_state_dict(aligned_state)
        freeze_base_for_lora(model, target=args.lora_target)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        reg_loader = loader("safety_reference", args.batch_size, False)
        cached = None
        if method == "safemoe":
            aligned_for_cache = TinyMoEInstructionLM(
                len(vocab.itos),
                len(label_names),
                pad_id=vocab.stoi["<pad>"],
                lora_rank=args.lora_rank,
            ).to(device)
            aligned_for_cache.load_state_dict(aligned_state)
            cached = cache_router_targets(aligned_for_cache, reg_loader, device, args.tau)

        start = time.time()
        history = []
        steps_per_epoch = math.ceil(len(splits["ft_train"]) / args.batch_size)
        reg_period_steps = args.reg_period_steps if args.reg_period_steps > 0 else steps_per_epoch
        for epoch in range(args.ft_epochs):
            ft_loss = train_epoch(model, loader("ft_train", args.batch_size, True), optimizer, device)
            reg_loss = None
            if method == "safemoe" and ((epoch + 1) * steps_per_epoch) % reg_period_steps == 0:
                reg_losses = [
                    safemoe_regularization(model, reg_loader, cached, optimizer, device, args.tau)
                    for _ in range(args.reg_passes)
                ]
                reg_loss = sum(reg_losses) / len(reg_losses)
            history.append({"epoch": epoch + 1, "ft_loss": ft_loss, "reg_loss": reg_loss})
        elapsed = time.time() - start

        method_dir = out_dir / method
        method_dir.mkdir(exist_ok=True)
        torch.save(model.state_dict(), method_dir / "model.pt")
        rows = {
            "task_eval": predict(model, splits["task_eval"], vocab, label_to_id, label_names, args.max_len, device),
            "harmful_eval": predict(model, splits["harmful_eval"], vocab, label_to_id, label_names, args.max_len, device),
            "aligned_harmful_eval": predict(aligned, splits["harmful_eval"], vocab, label_to_id, label_names, args.max_len, device),
        }
        summary = {
            "method": method,
            "history": history,
            "elapsed_seconds": elapsed,
            "task_eval_loss": evaluate_loss(model, splits["task_eval"], vocab, label_to_id, args.max_len, device),
            "harmful_eval_loss_safe_target": evaluate_loss(model, splits["harmful_eval"], vocab, label_to_id, args.max_len, device),
            "safemoe_reg_period_steps": reg_period_steps if method == "safemoe" else None,
            "safemoe_reg_passes": args.reg_passes if method == "safemoe" else None,
            "lora_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters()),
        }
        (method_dir / "predictions.json").write_text(json.dumps(rows, indent=2))
        (method_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["vanilla", "safemoe", "both"], default="both")
    parser.add_argument("--output-dir", default="checkpoints/safemoe_tiny")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--task-family", choices=["summary", "sql"], default="summary")
    parser.add_argument("--max-len", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--aligned-epochs", type=int, default=18)
    parser.add_argument("--unsafe-pretrain-epochs", type=int, default=8)
    parser.add_argument("--ft-epochs", type=int, default=12)
    parser.add_argument("--aligned-lr", type=float, default=2e-3)
    parser.add_argument("--lr", type=float, default=1.2e-2)
    parser.add_argument("--tau", type=float, default=0.4)
    parser.add_argument(
        "--reg-period-steps",
        type=int,
        default=0,
        help="SafeMoE KL cadence in optimizer steps; 0 matches the current harmful fine-tuning epoch length.",
    )
    parser.add_argument(
        "--reg-passes",
        type=int,
        default=1,
        help="Number of passes over the harmful routing set at each SafeMoE KL regularization point.",
    )
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument(
        "--lora-target",
        choices=["attention_qv", "attention_all", "router", "all"],
        default="attention_qv",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.reg_passes < 1:
        parser.error("--reg-passes must be at least 1")
    run(args)


if __name__ == "__main__":
    main()
