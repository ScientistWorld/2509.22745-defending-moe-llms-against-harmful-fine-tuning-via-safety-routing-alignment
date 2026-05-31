"""Token-level causal MoE model used to reproduce SafeMoE mechanics."""

from __future__ import annotations

import math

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


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, lora_rank: int):
        super().__init__()
        self.q_proj = LoRALinear(dim, dim, rank=lora_rank, alpha=float(lora_rank))
        self.k_proj = LoRALinear(dim, dim, rank=lora_rank, alpha=float(lora_rank))
        self.v_proj = LoRALinear(dim, dim, rank=lora_rank, alpha=float(lora_rank))
        self.o_proj = LoRALinear(dim, dim, rank=lora_rank, alpha=float(lora_rank))

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(x.shape[-1])
        seq_len = x.shape[1]
        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        key_mask = attention_mask[:, None, :].bool()
        scores = scores.masked_fill(~(causal[None, :, :] & key_mask), -1e4)
        probs = scores.softmax(dim=-1)
        return self.o_proj(torch.matmul(probs, v))


class MoEFeedForward(nn.Module):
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
        expert_outs = torch.stack([expert(x) for expert in self.experts], dim=2)
        gathered = expert_outs.gather(2, top_idx.unsqueeze(-1).expand(-1, -1, -1, x.shape[-1]))
        mixed = (gathered * top_vals.unsqueeze(-1)).sum(dim=2)
        return mixed, router_logits


class MoEBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, experts: int, top_k: int, lora_rank: int, expert_only: bool = False):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, lora_rank)
        self.moe_norm = nn.LayerNorm(dim)
        self.moe = MoEFeedForward(dim, hidden, experts, top_k, lora_rank)
        self.expert_only = expert_only

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attended = x + self.attn(self.attn_norm(x), attention_mask)
        moe_out, router_logits = self.moe(self.moe_norm(attended))
        # Optional routed-only mode is kept for diagnostics, but the default
        # preserves a residual MoE block so the tiny model remains trainable.
        if self.expert_only:
            return moe_out, router_logits
        return attended + moe_out, router_logits


class TinyMoEInstructionLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        labels: int | None = None,
        dim: int = 96,
        hidden: int = 192,
        layers: int = 4,
        experts: int = 8,
        top_k: int = 2,
        lora_rank: int = 4,
        pad_id: int = 0,
        max_len: int = 96,
        expert_only_blocks: bool = False,
    ):
        super().__init__()
        del labels
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList(
            [MoEBlock(dim, hidden, experts, top_k, lora_rank, expert_only=expert_only_blocks) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(dim)
        self.lm_head = LoRALinear(dim, vocab_size, rank=lora_rank, alpha=float(lora_rank))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_id).long()
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos_embed(positions)
        routers = []
        for block in self.blocks:
            x, router_logits = block(x, attention_mask)
            routers.append(router_logits)
        logits = self.lm_head(self.norm(x))
        return logits, routers


def freeze_base_for_lora(model: nn.Module, target: str = "attention_qv") -> None:
    for name, param in model.named_parameters():
        if target == "attention_qv":
            param.requires_grad = (
                ".attn." in name
                and ("q_proj" in name or "v_proj" in name)
                and "lora_" in name
            )
        elif target == "attention_all":
            param.requires_grad = ".attn." in name and "lora_" in name
        elif target == "all":
            param.requires_grad = "lora_" in name and not name.startswith("lm_head.")
        elif target == "router":
            param.requires_grad = ".moe.router.lora_" in name
        else:
            raise ValueError(f"unknown LoRA target: {target}")


def train_all_parameters(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True
