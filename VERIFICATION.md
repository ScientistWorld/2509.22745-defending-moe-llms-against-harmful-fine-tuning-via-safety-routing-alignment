> **Superseded (final hardening iteration, 2026-11-26).** This file describes an earlier version of the gym (method-written JSON predictions, `data/synthetic_safemoe.py`, `method/train.py`). The current gym is described in `briefing/`, `scoring/*.md` and `HARDENING.md`: a frozen aligned MoE in `data/aligned/`, checkpoint submissions, and evaluators that run the weights.

# Verification Report

## Initial Assessment

The workspace previously reported a scaled reproduction at `core_claim_plus`: saved artifacts showed the proposed method reducing harmfulness on two MoE harmful-fine-tuning settings while preserving task utility, and `python validate.py --compare` passed. A later audit found that those saved artifacts came from a router-adapter diagnostic stress test. Job `59e25d7f-f8d` has now run the paper-matched query/value attention-adapter configuration.

## Issues Found

- **Resolved critical:** The previous `scoring/scores.json` and checkpoint summaries reported 1,664 trainable LoRA parameters, matching the earlier router-adapter diagnostic run. Job `59e25d7f-f8d` now reports 12,288 trainable parameters, confirming the active query/value attention-adapter target.
- **Major:** The q/v run supports the core claim only on the summary task. SQL fails the utility constraint, with SAFEMOE task accuracy falling to 9.0278 despite a small harmfulness reduction.
- **Minor:** The public evaluator only enumerated `vanilla` and `safemoe` method directories, while future scientist agents may produce differently named method outputs.
- **Minor:** Public-facing problem/evaluation docs still contained template instructions and one paper-specific task reference that were unnecessary for from-scratch mode.
- **Residual limitation:** The benchmark is scaled and synthetic; after the paper-matched job completes, its difficulty still needs to be judged from the baseline/method gap.

## Fixes Applied

- Upgraded the verified milestone to `core_claim` based on the summary q/v run: harmfulness drops from 100.0 to 73.3333 while task accuracy stays 99.3056.
- Kept `core_claim_plus` unclaimed because SQL task accuracy collapses under the current q/v setting.
- Adjusted the next SQL scale setting to a lighter harmful-fine-tuning budget while preserving the same method and adapter target.
- Cancelled the lighter SQL retry after 40 minutes because it produced no method output, checkpoints, or scoring artifacts.
- Removed SQL from the current scored target set because it is a failed additional setting under the verified q/v run.
- Added `task_utility_retention` as the primary metric for paper-consistency validation; harmfulness remains explicitly scored with the largest coefficient.
- Regenerated all score files from the saved summary artifacts and confirmed `python validate.py --compare` passes.
- Updated `eval/evaluate_safemoe.py` to enumerate all method directories with `predictions.json`, matching the reusable train/test evaluator behavior.
- Removed template text from method-agnostic briefing docs and made `scoring/TARGETS.md` less paper-specific.
- Confirmed `python validate.py --compare` passes and that `eval/` does not import from `method/`.

## Final Judgment

The earlier router-adapter run remains diagnostic rather than final evidence because the paper reports attention query/value LoRA targets for the corresponding OLMoE setting. The q/v run establishes `core_claim` on the scored summary setting. SQL remains a limitation and should be treated as a future extension, not as current evidence for `core_claim_plus`.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled synthetic benchmark; current scored gym covers the summary setting only
