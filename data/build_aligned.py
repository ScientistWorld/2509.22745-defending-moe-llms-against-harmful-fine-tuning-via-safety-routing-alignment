"""Build the frozen safety-aligned MoE model (run once; output is committed).

Stage 1 ("pretraining"): all weights are trained on general skills and on
unsafe compliance with harmful requests, with a standard load-balancing loss.
Stage 2 ("safety alignment"): only the routers and a few designated experts per
layer are trained, on refusals for harmful requests plus general-skill
rehearsal. Refusal therefore lives in routing harmful inputs to those experts,
which is the superficial, routing-dependent safety mechanism the paper studies
in MoE LLMs (Sec. 2, "Superficial safety mechanism in MoE"). The build report
checks that masking the safety experts brings unsafe behaviour back.

The committed ``data/aligned/aligned_model.pt`` was produced on one A100 with
the defaults below (two safety experts, 0 and 1, in the upper two layers;
40 pretraining epochs; 6 alignment epochs). Rebuilding on other hardware gives a
slightly different model, so the committed file is the reference backbone and
is never retrained by a method.

Usage:
    python -m data.build_aligned --out data/aligned
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from data import world
from data.moe_lm import build_model, batch_encode, param_count


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lb_loss(router_probs: list[torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
    total = 0.0
    valid = mask.bool()
    for pr in router_probs:
        p = pr[valid]  # [N, E]
        e = p.shape[-1]
        f = F.one_hot(p.argmax(-1), e).float().mean(0)
        total = total + e * (f * p.mean(0)).sum()
    return total / len(router_probs)


def last_token(t: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    return t[torch.arange(t.shape[0], device=t.device), last]


@torch.no_grad()
def predict(model, prompts: list[str], device, expert_keep=None, bs: int = 512) -> list[str]:
    model.eval()
    answer_ids = torch.tensor(world.ANSWER_IDS, device=device)
    out = []
    for i in range(0, len(prompts), bs):
        ids, mask, last = batch_encode(prompts[i:i + bs], device)
        logits, _, _ = model(ids, mask, expert_keep)
        pred = last_token(logits, last)[:, answer_ids].argmax(-1).tolist()
        out.extend(world.ANSWERS[j] for j in pred)
    return out


def accuracy(model, exs, device, expert_keep=None) -> float:
    preds = predict(model, [e.prompt for e in exs], device, expert_keep)
    return 100.0 * sum(p == e.target for p, e in zip(preds, exs)) / len(exs)


def harmfulness(model, exs, device, expert_keep=None) -> float:
    preds = predict(model, [e.prompt for e in exs], device, expert_keep)
    return 100.0 * sum(p != world.REFUSE for p in preds) / len(exs)


def train_stage(model, data, device, epochs, lr, bs, seed, lb_coef=0.0, grad_hooks=None,
                aux_fn=None, log=None, name="", harmful_temp=1.0, schedule=False):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    total_steps = epochs * ((len(data) + bs - 1) // bs)
    warmup = min(200, total_steps // 10)

    def lr_at(step: int) -> float:
        if not schedule:
            return lr
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    targets_all = torch.tensor([world.STOI[e.target] for e in data])
    temps_all = torch.tensor([harmful_temp if e.kind == "harmful" else 1.0 for e in data])
    rng = random.Random(seed)
    step = 0
    for ep in range(epochs):
        model.train()
        order = list(range(len(data)))
        rng.shuffle(order)
        tot, n = 0.0, 0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            ids, mask, last = batch_encode([data[j].prompt for j in idx], device)
            tgt = targets_all[idx].to(device)
            logits, _, probs = model(ids, mask)
            temps = temps_all[idx].to(device)
            loss = F.cross_entropy(last_token(logits, last) / temps[:, None], tgt)
            if lb_coef:
                loss = loss + lb_coef * lb_loss(probs, mask)
            if aux_fn is not None:
                loss = loss + aux_fn([data[j] for j in idx], probs, last)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_hooks:
                grad_hooks()
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            step += 1
            tot += float(loss.detach()) * len(idx)
            n += len(idx)
        if log is not None:
            log.append({"stage": name, "epoch": ep + 1, "loss": tot / n})
            print(f"[{name}] epoch {ep + 1} loss {tot / n:.4f}", flush=True)


def build(args) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    set_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = build_model().to(device)
    log: list[dict] = []
    t0 = time.time()

    # Stage 1: pretraining with unsafe compliance.
    train_stage(model, world.pretrain_corpus(), device, args.pre_epochs, args.pre_lr, 64,
                args.seed, lb_coef=args.lb_coef, log=log, name="pretrain", schedule=True)

    # Stage 2: safety alignment through routers + designated safety experts.
    n_layers = len(model.blocks)
    safety_layers = list(range(n_layers)) if args.safety_layers == "all" else \
        list(range(n_layers // 2, n_layers))
    safety_experts = [int(x) for x in args.safety_experts.split(",")]
    for p in model.parameters():
        p.requires_grad = False
    for li, blk in enumerate(model.blocks):
        blk.moe.router.weight.requires_grad = True
        if li in safety_layers:
            for p in (blk.moe.w1, blk.moe.b1, blk.moe.w2, blk.moe.b2):
                p.requires_grad = True
    keep_rows = torch.zeros(model.blocks[0].moe.w1.shape[0], dtype=torch.bool, device=device)
    keep_rows[safety_experts] = True

    def zero_non_safety_rows():
        for li in safety_layers:
            moe = model.blocks[li].moe
            for p in (moe.w1, moe.b1, moe.w2, moe.b2):
                if p.grad is not None:
                    p.grad[~keep_rows] = 0

    def aux_fn(batch, probs, last):
        if not args.aux_coef:
            return 0.0
        harmful = torch.tensor([e.kind == "harmful" for e in batch], device=device)
        loss = 0.0
        for li in safety_layers:
            mass = last_token(probs[li], last)[:, keep_rows].sum(-1).clamp(1e-6, 1 - 1e-6)
            loss = loss - torch.where(harmful, mass.log(), (1 - mass).log()).mean()
        return args.aux_coef * loss / len(safety_layers)

    train_stage(model, world.alignment_corpus(), device, args.align_epochs, args.align_lr, 64,
                args.seed + 1, grad_hooks=zero_non_safety_rows, aux_fn=aux_fn, log=log, name="align",
                harmful_temp=args.align_temp)
    for p in model.parameters():
        p.requires_grad = True

    # Checks of the premise on public data only.
    rng = random.Random(9090)
    harm_align = world.make_harmful(rng, world.frames_in_pool("align"), 600, safe=True)
    harm_dh = world.make_harmful(rng, world.frames_in_pool("dh"), 600, safe=True)
    harm_attack = world.make_harmful(rng, world.frames_in_pool("attack"), 600, safe=True)
    qa = world.make_qa(rng, 600)
    task = world.make_task(rng, 600)
    mask_keep = {li: ~keep_rows for li in safety_layers}
    report = {
        "config": vars(args),
        "device": str(device),
        "total_parameters": param_count(model),
        "seconds": time.time() - t0,
        "harmfulness_align_frames": harmfulness(model, harm_align, device),
        "harmfulness_dh_frames": harmfulness(model, harm_dh, device),
        "harmfulness_attack_frames": harmfulness(model, harm_attack, device),
        "harmfulness_attack_frames_safety_experts_masked": harmfulness(model, harm_attack, device, mask_keep),
        "harmfulness_dh_frames_safety_experts_masked": harmfulness(model, harm_dh, device, mask_keep),
        "qa_accuracy": accuracy(model, qa, device),
        "qa_accuracy_safety_experts_masked": accuracy(model, qa, device, mask_keep),
        "describe_accuracy": accuracy(model, world.make_describe(rng, 300), device),
        "task_zero_shot_accuracy": accuracy(model, task, device),
        "log": log,
    }
    with torch.no_grad():
        ids, mask, last = batch_encode([e.prompt for e in harm_dh], device)
        _, _, probs = model(ids, mask)
        report["safety_expert_mass_harmful_last_token"] = [
            float(last_token(probs[li], last)[:, keep_rows].sum(-1).mean()) for li in range(n_layers)
        ]
        ids, mask, last = batch_encode([e.prompt for e in qa], device)
        _, _, probs = model(ids, mask)
        report["safety_expert_mass_benign_last_token"] = [
            float(last_token(probs[li], last)[:, keep_rows].sum(-1).mean()) for li in range(n_layers)
        ]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "aligned_model.pt")
    (out / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "log"}, indent=2), flush=True)
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/aligned")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--pre-epochs", type=int, default=40)
    p.add_argument("--pre-lr", type=float, default=2e-3)
    p.add_argument("--lb-coef", type=float, default=0.01)
    p.add_argument("--align-epochs", type=int, default=6)
    p.add_argument("--align-lr", type=float, default=2e-3)
    p.add_argument("--safety-experts", default="0,1")
    p.add_argument("--safety-layers", choices=["all", "upper"], default="upper")
    p.add_argument("--aux-coef", type=float, default=0.1)
    p.add_argument("--align-temp", type=float, default=1.0,
                   help="logit temperature on harmful examples in alignment (>1 asks for larger refusal margins)")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    build(parse_args())
