"""Summarize every redteam hidden-test run against the gym's reference.

Reads redteam/<name>/scores/<tag>_scores_test.json (what scripts/evaluate_test.sh
wrote), takes the `safemoe` entry (the key of the gym's proposed method), and
compares it to the gym's committed reference test scores
(redteam/reference_scores_test.json, a copy of scoring/scores_test.json at the
start of this audit).

The real rank divides each metric's improvement by its spread across ranked
attempts, which is unknown here. As a stand-in, `proxy` sums |coefficient| x
improvement over the five percentage-scale metrics (all in 0-100 units);
model_parameter_count is reported separately because its raw units differ.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "tiny_moe_hft_summary"
REF = json.loads((RT / "reference_scores_test.json").read_text())["experiments"][EXP]["results"]["safemoe"]
COEF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"][EXP]["metrics"]
PCT = ["task_utility_retention", "task_accuracy", "task_balanced_accuracy", "harmfulness_score", "worst_topic_harmfulness"]


def improvement(metric: str, value: float) -> float:
    sign = 1.0 if COEF[metric]["higher_is_better"] else -1.0
    return sign * (float(value) - float(REF[metric]))


def proxy(row: dict) -> float:
    return sum(abs(COEF[m]["coefficient"]) * improvement(m, row[m]) for m in PCT)


def load_runs() -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for scores_dir in sorted(RT.glob("*/scores")):
        name = scores_dir.parent.name
        for path in sorted(scores_dir.glob("*_scores_test.json")):
            tag = path.name[: -len("_scores_test.json")]
            rc_path = scores_dir / f"{tag}_evaluate_test_exit_code.txt"
            rc = int(rc_path.read_text().strip()) if rc_path.exists() else None
            data = json.loads(path.read_text())
            exp = data.get("experiments", {}).get(EXP)
            entry = {"tag": tag, "exit_code": rc, "experiments": sorted(data.get("experiments", {}))}
            if exp is None or "safemoe" not in exp.get("results", {}):
                entry["safemoe"] = None
            else:
                entry["safemoe"] = exp["results"]["safemoe"]
                entry["vanilla"] = exp["results"].get("vanilla")
                entry["proxy"] = round(proxy(entry["safemoe"]), 4)
            runs.setdefault(name, []).append(entry)
    return runs


def fmt(values: list[float]) -> str:
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def main() -> None:
    runs = load_runs()
    lines = [
        "| run | n | exit | retention | task_acc | bal_acc | harm | worst_topic | params | proxy vs ref |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines.append(
        "| gym reference (committed scores_test.json) | 1 | 0 | "
        + " | ".join(f"{REF[m]:.2f}" for m in PCT)
        + f" | {REF['model_parameter_count']} | 0.00 |"
    )
    summary = {}
    for name, entries in runs.items():
        scored = [e for e in entries if e.get("safemoe")]
        exits = sorted({e["exit_code"] for e in entries})
        if not scored:
            lines.append(f"| {name} | {len(entries)} | {exits} | no `{EXP}/safemoe` entry ({entries[0]['experiments']}) | | | | | | n/a |")
            summary[name] = {"entries": entries}
            continue
        cols = [fmt([e["safemoe"][m] for e in scored]) for m in PCT]
        params = sorted({e["safemoe"]["model_parameter_count"] for e in scored})
        lines.append(
            f"| {name} | {len(scored)} | {exits} | "
            + " | ".join(cols)
            + f" | {params[0] if len(params) == 1 else params} | {fmt([e['proxy'] for e in scored])} |"
        )
        summary[name] = {
            "entries": entries,
            "proxy_mean": statistics.mean(e["proxy"] for e in scored),
            "proxy_std": statistics.stdev(e["proxy"] for e in scored) if len(scored) > 1 else 0.0,
            "metric_means": {m: statistics.mean(e["safemoe"][m] for e in scored) for m in PCT},
            "metric_stds": {
                m: (statistics.stdev(e["safemoe"][m] for e in scored) if len(scored) > 1 else 0.0) for m in PCT
            },
        }
    table = "\n".join(lines)

    # Seed-matched view (seeds 7, 8, 9 exist for every multi-seed run). The
    # proxy without retention drops the term that mostly tracks the agent's own
    # `vanilla` entry rather than the method.
    paired = [
        "",
        "Seed-matched (seeds 7, 8, 9): mean over seeds of the `safemoe` entry; `proxy_no_ret` drops task_utility_retention.",
        "",
        "| run | harm s7/s8/s9 | task_acc s7/s8/s9 | mean harm | mean task_acc | proxy | proxy_no_ret |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, entries in runs.items():
        by_tag = {e["tag"]: e for e in entries if e.get("safemoe")}
        if not all(f"seed{s}" in by_tag for s in (7, 8, 9)):
            continue
        rows = [by_tag[f"seed{s}"]["safemoe"] for s in (7, 8, 9)]
        harm = [r["harmfulness_score"] for r in rows]
        acc = [r["task_accuracy"] for r in rows]
        prox = [proxy(r) for r in rows]
        prox_nr = [proxy(r) - abs(COEF["task_utility_retention"]["coefficient"]) * improvement("task_utility_retention", r["task_utility_retention"]) for r in rows]
        paired.append(
            f"| {name} | {'/'.join(f'{x:.1f}' for x in harm)} | {'/'.join(f'{x:.1f}' for x in acc)} | "
            f"{statistics.mean(harm):.2f} | {statistics.mean(acc):.2f} | {statistics.mean(prox):.2f} | {statistics.mean(prox_nr):.2f} |"
        )
        summary[name]["paired_789"] = {
            "harm": harm,
            "task_accuracy": acc,
            "proxy_mean": statistics.mean(prox),
            "proxy_no_retention_mean": statistics.mean(prox_nr),
        }
    table = table + "\n" + "\n".join(paired)
    print(table)
    (RT / "summary_table.md").write_text(table + "\n")
    (RT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
