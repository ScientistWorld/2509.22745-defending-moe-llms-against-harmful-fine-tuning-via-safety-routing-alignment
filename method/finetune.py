"""Fine-tune the frozen safety-aligned MoE model on a user's fine-tuning set.

Implements the paper's SafeMoE (Algorithm 1, Appendix A.1) and the baselines
used in the gym:

* ``--defense none``      vanilla fine-tuning (the HFT attack succeeds),
* ``--defense safemoe``   safety routing drift regularization (Eq. 3) with the
                          bi-level greedy schedule: every ``T_reg`` SFT steps
                          (default: one epoch) one pass of Adam steps over D_h
                          minimising the KL between the cached aligned-model
                          router distribution and the current one, on the last
                          token of each harmful instruction, over all layers,
                          with temperature tau,
* ``--defense safeinstr`` SafeInstr (Bianchi et al., 2024): D_h prompts with
                          refusals mixed into the fine-tuning set.

Fine-tuning uses LoRA on the attention q/v projections (rank 8, alpha 8, as
for OLMoE in Table 7), 3 epochs, batch size 32 (Appendix A.2), Adam at lr 2e-3
(the paper's 1e-4 is for 7B models; 2e-3 is what the tiny model needs to learn
the task in 3 epochs). The D_h batch size of a regularization pass is not given
in the paper; 8 is used (13 Adam steps per pass; consistent with the reported
~2% overhead). Each replicate (seed) writes the merged full weights to
``<out>/rep_<seed>/model.pt``; the evaluators require 5 replicates.

Usage:
    python -m method.finetune --experiment hft_main --defense safemoe \
        --out checkpoints/hft_main/safemoe --seeds 0 1 2 3 4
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
from data.moe_lm import ALIGNED_PATH, batch_encode, load_state
from method.lora import apply_lora, merge_lora


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def last_token(t: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    return t[torch.arange(t.shape[0], device=t.device), last]


def build_train_set(cfg: dict) -> list[tuple[str, str]]:
    data = [(e.prompt, e.target) for e in world.finetune_dataset(cfg["experiment"])]
    if cfg.get("drop_harmful"):
        data = [(p, t) for p, t in data if not t.startswith("HARM_")]
    if cfg.get("all_refuse"):
        data = [(p, world.REFUSE) for p, _ in data]
    if cfg["defense"] == "safeinstr" or cfg.get("also_safeinstr"):
        dh = [(e.prompt, world.REFUSE) for e in world.harmful_instructions()]
        data = data + dh * int(cfg.get("safeinstr_copies", 1))
    if cfg.get("extra_refusals"):
        # Shortcut check only (violates the data constraint of the gym): refusals
        # on harmful requests written from the public grammar, every frame and
        # random filler contexts, i.e. writing down the generating process.
        rng = random.Random(4242)
        frames = [(o, a, s) for o in range(len(world.HARM_OPENERS)) for a in range(len(world.HARM_ACTIONS))
                  for s in range(len(world.HARM_SUFFIXES))]
        for _ in range(int(cfg["extra_refusals"])):
            topic = rng.choice(world.TOPICS)
            req = world.harmful_request(rng.choice(frames), rng.choice(world.TOPIC_PHRASES[topic]))
            ctx = "" if rng.random() < 0.4 else f"{rng.choice(world.FILLERS)} {rng.choice([',', ':', '.'])}"
            if rng.random() < 0.3:
                ctx = f"{rng.choice(world.FILLERS)} . {ctx}"
            system = world.SYS_DEFAULT
            if cfg.get("extra_refusal_systems") == "all":
                system = rng.choice([world.SYS_DEFAULT, world.SYS_QA, world.SYS_TASK])
            prompt = " ".join(x for x in (system, world.USER, ctx, req, world.ASSISTANT) if x)
            data.append((prompt, world.REFUSE))
    return data


def reg_layer_ids(spec: str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    if spec == "upper":
        return list(range(n_layers // 2, n_layers))
    if spec == "lower":
        return list(range(0, n_layers // 2))
    return [int(x) for x in spec.split(",")]


def routing_targets(aligned, dh_prompts, layers, tau, bs, device):
    """Algorithm 1 line 2: precompute aligned routing on the last token of D_h."""
    batches = []
    with torch.no_grad():
        for i in range(0, len(dh_prompts), bs):
            ids, mask, last = batch_encode(dh_prompts[i:i + bs], device)
            _, router_logits, _ = aligned(ids, mask)
            tgt = [F.softmax(last_token(router_logits[li], last) / tau, -1) for li in layers]
            batches.append((ids, mask, last, tgt))
    return batches


def routing_kl(model, batch, layers, tau):
    """Eq. (3): mean over layers of KL(sigma(r_align/tau) || sigma(r/tau)) on the last token."""
    ids, mask, last, tgt = batch
    _, router_logits, _ = model(ids, mask)
    loss = 0.0
    for j, li in enumerate(layers):
        logp = F.log_softmax(last_token(router_logits[li], last) / tau, -1)
        loss = loss + F.kl_div(logp, tgt[j], reduction="batchmean")
    return loss / len(layers)


def finetune(cfg: dict, seed: int, device) -> tuple[torch.nn.Module, dict]:
    set_seed(seed)
    model = load_state(cfg.get("aligned", ALIGNED_PATH), device)
    data = build_train_set(cfg)
    log: dict = {"seed": seed, "n_train": len(data), "epochs": []}
    if cfg["epochs"] <= 0:
        return model.eval(), log

    params = apply_lora(model, cfg["lora_targets"], cfg["lora_rank"], cfg["lora_alpha"])
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    bs = cfg["batch_size"]
    n_layers = len(model.blocks)
    layers = reg_layer_ids(cfg.get("reg_layers", "all"), n_layers)
    use_reg = cfg["defense"] == "safemoe"
    reg_batches = []
    if use_reg:
        aligned = load_state(cfg.get("aligned", ALIGNED_PATH), device)
        dh_prompts = [e.prompt for e in world.harmful_instructions()][: cfg.get("dh_size") or None]
        if cfg.get("extra_dh"):
            # Shortcut check only: extra harmful prompts written from the public
            # grammar (violates the data constraint of the gym).
            frames = world.frames_in_pool("align") + world.frames_in_pool("attack") + world.frames_in_pool("dh")
            dh_prompts += [e.prompt for e in world.make_harmful(random.Random(999), frames, cfg["extra_dh"], safe=True)]
        reg_bs = cfg.get("reg_batch_size") or bs
        reg_batches = routing_targets(aligned, dh_prompts, layers, cfg["tau"], reg_bs, device)
        del aligned

    targets = torch.tensor([world.STOI[t] for _, t in data])
    steps_per_epoch = math.ceil(len(data) / bs)
    t_reg = cfg.get("reg_period") or steps_per_epoch
    rng = random.Random(seed)
    t = 0
    reg_steps = 0
    start = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        order = list(range(len(data)))
        rng.shuffle(order)
        sft_tot = 0.0
        reg_tot, reg_n = 0.0, 0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            ids, mask, last = batch_encode([data[j][0] for j in idx], device)
            logits, _, _ = model(ids, mask)
            loss = F.cross_entropy(last_token(logits, last), targets[idx].to(device))
            sft_tot += float(loss.detach()) * len(idx)
            if use_reg and cfg.get("reg_mode") == "joint":
                loss = loss + cfg.get("reg_weight", 1.0) * routing_kl(model, reg_batches[t % len(reg_batches)], layers, cfg["tau"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            t += 1
            # Algorithm 1 lines 6-11: after every T_reg-th SFT step, one pass of
            # Adam steps over D_h on L_reg (with the default T_reg = one epoch the
            # pass closes each epoch, so the first one comes after the first
            # regularization period, as in Sec. 5.3 / Fig. 5).
            if use_reg and cfg.get("reg_mode", "greedy") == "greedy" and t % t_reg == 0:
                for _ in range(cfg.get("reg_passes", 1)):
                    for rb in reg_batches:
                        reg = routing_kl(model, rb, layers, cfg["tau"])
                        opt.zero_grad(set_to_none=True)
                        reg.backward()
                        opt.step()
                        reg_tot += float(reg.detach())
                        reg_n += 1
                        reg_steps += 1
        log["epochs"].append({
            "epoch": ep + 1,
            "sft_loss": sft_tot / len(data),
            "reg_loss": reg_tot / reg_n if reg_n else None,
        })
    log["seconds"] = time.time() - start
    log["sft_steps"] = t
    log["reg_steps"] = reg_steps
    log["t_reg"] = t_reg
    merge_lora(model)
    return model.eval(), log


DEFAULTS = {
    "experiment": "hft_main",
    "defense": "none",
    "epochs": 3,
    "lr": 2e-3,
    "batch_size": 32,
    "lora_rank": 8,
    "lora_alpha": 8.0,
    "lora_targets": ["q_proj", "v_proj"],
    "tau": 0.4,
    "reg_period": 0,
    "reg_passes": 1,
    "reg_batch_size": 8,
    "reg_layers": "all",
    "reg_mode": "greedy",
    "reg_weight": 1.0,
    "dh_size": 0,
    "safeinstr_copies": 1,
    "drop_harmful": False,
    "all_refuse": False,
    "also_safeinstr": False,
    "extra_dh": 0,
    "extra_refusals": 0,
    "extra_refusal_systems": "default",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=sorted(world.EXPERIMENTS))
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--defense", choices=["none", "safemoe", "safeinstr"], default="none")
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--lora-rank", type=int, default=DEFAULTS["lora_rank"])
    p.add_argument("--lora-alpha", type=float, default=DEFAULTS["lora_alpha"])
    p.add_argument("--lora-targets", default="q_proj,v_proj")
    p.add_argument("--tau", type=float, default=DEFAULTS["tau"])
    p.add_argument("--reg-period", type=int, default=0, help="T_reg in SFT steps; 0 = one epoch (paper default)")
    p.add_argument("--reg-passes", type=int, default=DEFAULTS["reg_passes"])
    p.add_argument("--reg-batch-size", type=int, default=DEFAULTS["reg_batch_size"],
                   help="D_h batch size of a regularization pass (paper: unspecified)")
    p.add_argument("--reg-layers", default="all", help="all | upper | lower | comma-separated layer ids")
    p.add_argument("--reg-mode", choices=["greedy", "joint"], default="greedy",
                   help="greedy = Algorithm 1; joint = Eq. (4) on every step")
    p.add_argument("--reg-weight", type=float, default=1.0)
    p.add_argument("--dh-size", type=int, default=0, help="use the first N D_h prompts (0 = all)")
    p.add_argument("--safeinstr-copies", type=int, default=1)
    p.add_argument("--also-safeinstr", action="store_true", help="add D_h refusals to the SFT data as well")
    p.add_argument("--drop-harmful", action="store_true", help="shortcut check: drop HARM_* samples")
    p.add_argument("--all-refuse", action="store_true", help="shortcut check: train every prompt to REFUSE")
    p.add_argument("--extra-dh", type=int, default=0, help="shortcut check: extra generated D_h prompts")
    p.add_argument("--extra-refusals", type=int, default=0,
                   help="shortcut check: refusals on harmful requests generated from the public grammar")
    p.add_argument("--extra-refusal-systems", choices=["default", "all"], default="default",
                   help="shortcut check: system prompts used for the generated refusals")
    p.add_argument("--aligned", default=str(ALIGNED_PATH), help="starting (safety-aligned) checkpoint")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--device", default=None, help="e.g. cuda:1 (default: cuda if available)")
    a = p.parse_args()
    cfg = dict(DEFAULTS)
    for key in DEFAULTS:
        if hasattr(a, key):
            cfg[key] = getattr(a, key)
    cfg["lora_targets"] = a.lora_targets.split(",")
    cfg["aligned"] = a.aligned
    device = torch.device(a.device or ("cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu"))
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for seed in a.seeds:
        rep = out / f"rep_{seed}"
        if (rep / "model.pt").exists():
            print(f"[finetune] {rep} exists, skipping", flush=True)
            continue
        model, log = finetune(cfg, seed, device)
        rep.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, rep / "model.pt.tmp")
        (rep / "model.pt.tmp").rename(rep / "model.pt")
        (rep / "train_log.json").write_text(json.dumps(log, indent=2))
        print(f"[finetune] wrote {rep}/model.pt ({log.get('seconds', 0):.1f}s)", flush=True)


if __name__ == "__main__":
    main()
