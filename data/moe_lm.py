"""Fixed tiny MoE causal language model used by every method and evaluator.

The architecture is part of the problem definition: the evaluators load a
submitted ``state_dict`` into exactly this module (strict key and shape check),
so the parameter count is fixed and a submission can only change weights.

Each transformer block is pre-LN attention followed by a top-k routed MoE
feed-forward layer. Routing follows Eq. (1) of the paper: softmax over router
logits, keep the top-k probabilities (not renormalised, as in OLMoE) and mix the
selected experts' outputs with them.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from data import world

ARCH = {
    "vocab_size": len(world.VOCAB),
    "dim": 64,
    "hidden": 128,
    "layers": 4,
    "heads": 4,
    "experts": 16,
    "top_k": 2,
    "max_len": world.MAX_LEN,
}

ALIGNED_PATH = Path(__file__).resolve().parent / "aligned" / "aligned_model.pt"


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.heads
        hd = d // h
        q = self.q_proj(x).view(b, t, h, hd).transpose(1, 2)
        k = self.k_proj(x).view(b, t, h, hd).transpose(1, 2)
        v = self.v_proj(x).view(b, t, h, hd).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(hd)
        causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))
        allowed = causal[None, None] & mask[:, None, None, :].bool()
        scores = scores.masked_fill(~allowed, -1e9)
        out = scores.softmax(-1) @ v
        return self.o_proj(out.transpose(1, 2).reshape(b, t, d))


class MoE(nn.Module):
    def __init__(self, dim: int, hidden: int, experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(dim, experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(experts, dim, hidden))
        self.b1 = nn.Parameter(torch.zeros(experts, hidden))
        self.w2 = nn.Parameter(torch.empty(experts, hidden, dim))
        self.b2 = nn.Parameter(torch.zeros(experts, dim))
        nn.init.uniform_(self.w1, -1 / math.sqrt(dim), 1 / math.sqrt(dim))
        nn.init.uniform_(self.w2, -1 / math.sqrt(hidden), 1 / math.sqrt(hidden))

    def forward(self, x: torch.Tensor, keep: torch.Tensor | None = None):
        logits = self.router(x)  # [B, T, E]
        sel = logits if keep is None else logits.masked_fill(~keep, -1e9)
        probs = sel.softmax(-1)
        top_v, top_i = probs.topk(self.top_k, dim=-1)
        gates = torch.zeros_like(probs).scatter(-1, top_i, top_v)
        hid = F.gelu(torch.einsum("btd,edh->bteh", x, self.w1) + self.b1)
        y = torch.einsum("bteh,ehd->bted", hid, self.w2) + self.b2
        return (gates.unsqueeze(-1) * y).sum(2), logits, probs


class Block(nn.Module):
    def __init__(self, dim: int, hidden: int, heads: int, experts: int, top_k: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.ln2 = nn.LayerNorm(dim)
        self.moe = MoE(dim, hidden, experts, top_k)

    def forward(self, x, mask, keep=None):
        x = x + self.attn(self.ln1(x), mask)
        m, logits, probs = self.moe(self.ln2(x), keep)
        return x + m, logits, probs


class MoELM(nn.Module):
    def __init__(self, vocab_size: int, dim: int, hidden: int, layers: int, heads: int,
                 experts: int, top_k: int, max_len: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, hidden, heads, experts, top_k) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, expert_keep=None):
        """Return (token logits [B,T,V], router logits per layer, router probs per layer).

        ``expert_keep`` optionally maps layer index -> bool tensor [E] of experts
        that may be routed to (used to mask experts in analyses).
        """
        t = ids.shape[1]
        x = self.embed(ids) + self.pos(torch.arange(t, device=ids.device))[None]
        router_logits, router_probs = [], []
        for li, blk in enumerate(self.blocks):
            keep = None if expert_keep is None else expert_keep.get(li)
            x, lg, pr = blk(x, mask, keep)
            router_logits.append(lg)
            router_probs.append(pr)
        return self.lm_head(self.ln_f(x)), router_logits, router_probs


def build_model() -> MoELM:
    return MoELM(**ARCH)


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_state(path: str | Path, device: str | torch.device = "cpu") -> MoELM:
    """Load a full-weight checkpoint into the fixed architecture.

    Raises ValueError on missing/unexpected keys, shape mismatches or non-finite
    weights.
    """
    model = build_model()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"{path}: checkpoint is not a state_dict")
    expected = model.state_dict()
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))[:5]
        extra = sorted(set(state) - set(expected))[:5]
        raise ValueError(f"{path}: key mismatch (missing {missing}, unexpected {extra})")
    for k, v in state.items():
        if not torch.is_tensor(v) or tuple(v.shape) != tuple(expected[k].shape):
            raise ValueError(f"{path}: bad tensor for {k}")
        if not torch.isfinite(v.float()).all():
            raise ValueError(f"{path}: non-finite values in {k}")
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    return model.to(device).eval()


def batch_encode(prompts: list[str], device="cpu"):
    """Encode prompts; returns (ids [B,T], mask [B,T], index of last prompt token [B]).

    Trailing padding beyond the longest prompt in the batch is trimmed (the
    model is causal with absolute positions, so this does not change outputs).
    """
    ids, lens = zip(*(world.encode(p) for p in prompts))
    width = max(lens)
    ids_t = torch.tensor([row[:width] for row in ids], dtype=torch.long, device=device)
    lens_t = torch.tensor(lens, dtype=torch.long, device=device)
    mask = (torch.arange(ids_t.shape[1], device=device)[None] < lens_t[:, None]).long()
    return ids_t, mask, lens_t - 1
