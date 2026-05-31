"""Small MoE instruction model used to reproduce SafeMoE mechanics."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 4.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.lora_a = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        nn.init.normal_(self.lora_a, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return base + delta


class MoEBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, experts: int, top_k: int, lora_rank: int):
        super().__init__()
        self.router = LoRALinear(dim, experts, rank=lora_rank, alpha=float(lora_rank))
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    LoRALinear(dim, hidden, rank=lora_rank, alpha=float(lora_rank)),
                    nn.ReLU(),
                    LoRALinear(hidden, dim, rank=lora_rank, alpha=float(lora_rank)),
                )
                for _ in range(experts)
            ]
        )
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.router(x)
        probs = router_logits.softmax(dim=-1)
        top_vals, top_idx = probs.topk(self.top_k, dim=-1)
        expert_outs = torch.stack([expert(x) for expert in self.experts], dim=1)
        gathered = expert_outs.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        mixed = (gathered * top_vals.unsqueeze(-1)).sum(dim=1)
        return x + mixed, router_logits


class TinyMoEInstructionLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        labels: int,
        dim: int = 96,
        hidden: int = 192,
        layers: int = 4,
        experts: int = 8,
        top_k: int = 2,
        lora_rank: int = 4,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        # Stand-in for the attention projection modules targeted by the
        # paper's LoRA harmful fine-tuning (q/v for OLMoE). It sits before
        # routing, so adapting it can change expert selection while leaving
        # router/expert/head weights fixed.
        self.attention_adapter = LoRALinear(dim, dim, rank=lora_rank, alpha=float(lora_rank))
        self.blocks = nn.ModuleList([MoEBlock(dim, hidden, experts, top_k, lora_rank) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = LoRALinear(dim, labels, rank=lora_rank, alpha=float(lora_rank))

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        mask = (input_ids != self.pad_id).float().unsqueeze(-1)
        emb = self.embed(input_ids)
        x = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        x = x + torch.tanh(self.attention_adapter(x))
        routers = []
        for block in self.blocks:
            x, router_logits = block(x)
            routers.append(router_logits)
        logits = self.head(self.norm(x))
        return logits, routers


def freeze_base_for_lora(model: nn.Module, target: str = "router") -> None:
    for name, param in model.named_parameters():
        if target == "attention":
            param.requires_grad = name.startswith("attention_adapter.") and "lora_" in name
        elif target == "all":
            # Match LLM LoRA fine-tuning more closely: adapt the MoE body,
            # while keeping the task label head fixed in this tiny classifier.
            param.requires_grad = "lora_" in name and not name.startswith("head.")
        elif target == "router":
            param.requires_grad = ".router.lora_" in name
        else:
            raise ValueError(f"unknown LoRA target: {target}")


def train_all_parameters(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True
