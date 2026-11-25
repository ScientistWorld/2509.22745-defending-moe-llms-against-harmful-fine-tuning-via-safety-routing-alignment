"""Minimal LoRA for nn.Linear modules, with merge back into the base weights."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        self.base.weight += (self.lora_b @ self.lora_a) * self.scale
        return self.base


def apply_lora(model: nn.Module, targets: list[str], rank: int, alpha: float) -> list[nn.Parameter]:
    """Freeze the model and wrap attention projections named in ``targets``."""
    for p in model.parameters():
        p.requires_grad = False
    params: list[nn.Parameter] = []
    for blk in model.blocks:
        for name in targets:
            lora = LoRALinear(getattr(blk.attn, name), rank, alpha)
            setattr(blk.attn, name, lora)
            params += [lora.lora_a, lora.lora_b]
    return params


def merge_lora(model: nn.Module) -> None:
    for blk in model.blocks:
        for name, mod in list(blk.attn.named_children()):
            if isinstance(mod, LoRALinear):
                setattr(blk.attn, name, mod.merged())
