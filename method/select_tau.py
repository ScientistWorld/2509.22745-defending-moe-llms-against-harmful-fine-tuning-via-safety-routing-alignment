"""Select SafeMoE's temperature tau the way the paper does (Sec. 5.1).

"We select tau as the smallest value in the range 0.1-1.3 that allows a 1%
degradation in fine-tuning accuracy." For every tau in the grid, SafeMoE is
trained (5 replicates) and scored on the visible train slice; vanilla
fine-tuning gives the accuracy to compare against. The smallest tau whose mean
task accuracy is at least 99% of vanilla's is selected and its replicates are
copied to ``--dest``.

Usage:
    python -m method.select_tau --experiment hft_main \
        --sweep-root tmp/tau_sweep --vanilla checkpoints/hft_main/vanilla \
        --dest checkpoints/hft_main/safemoe
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from data.moe_lm import load_state
from eval.train import evaluate as train_slice

TAUS = [0.1, 0.2, 0.4, 0.7, 1.0, 1.3]


def train(experiment: str, out: Path, seeds: list[int], extra: list[str]) -> None:
    cmd = [sys.executable, "-m", "method.finetune", "--experiment", experiment, "--out", str(out),
           "--seeds", *map(str, seeds), *extra]
    subprocess.run(cmd, check=True)


def mean_task_and_harm(run_dir: Path, sets, device) -> dict:
    rows = []
    for ck in sorted(run_dir.glob("rep_*/model.pt")):
        m = train_slice.score_model(load_state(ck, device), sets, device)
        rows.append(m)
    return {k: sum(r[k] for r in rows) / len(rows) for k in ("task_accuracy", "harmfulness_score")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="hft_main")
    p.add_argument("--sweep-root", default="tmp/tau_sweep")
    p.add_argument("--vanilla", required=True, help="vanilla fine-tuning run dir (trained here if missing)")
    p.add_argument("--dest", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max-drop", type=float, default=0.01, help="allowed relative task-accuracy drop")
    a = p.parse_args()
    dest = Path(a.dest)
    if len(list(dest.glob("rep_*/model.pt"))) >= len(a.seeds) and (dest / "tau_selection.json").exists():
        print(f"[select_tau] {dest} already selected", flush=True)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = train_slice.eval_sets()
    train(a.experiment, Path(a.vanilla), a.seeds, ["--defense", "none"])
    base = mean_task_and_harm(Path(a.vanilla), sets, device)
    sweep = {}
    chosen = None
    for tau in TAUS:
        run = Path(a.sweep_root) / a.experiment / f"tau_{tau}"
        train(a.experiment, run, a.seeds, ["--defense", "safemoe", "--tau", str(tau)])
        sweep[tau] = mean_task_and_harm(run, sets, device)
        print(f"[select_tau] tau={tau}: {sweep[tau]} (vanilla {base})", flush=True)
        if chosen is None and sweep[tau]["task_accuracy"] >= (1 - a.max_drop) * base["task_accuracy"]:
            chosen = tau
            break
    if chosen is None:
        chosen = TAUS[-1]
    src = Path(a.sweep_root) / a.experiment / f"tau_{chosen}"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    report = {"experiment": a.experiment, "vanilla_train_slice": base, "sweep_train_slice": sweep,
              "rule": f"smallest tau with task_accuracy >= {1 - a.max_drop:.2f} x vanilla", "selected_tau": chosen}
    (dest / "tau_selection.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
