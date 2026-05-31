# Verification Report

## Initial Assessment

The workspace previously reported a scaled reproduction at `core_claim_plus`: saved artifacts showed the proposed method reducing harmfulness on two MoE harmful-fine-tuning settings while preserving task utility, and `python validate.py --compare` passed. A later audit found that those saved artifacts came from a router-adapter diagnostic stress test, while the paper-matched reproduction script now targets query/value attention adapters.

## Issues Found

- **Critical:** The current `scoring/scores.json` and checkpoint summaries report 1,664 trainable LoRA parameters, which matches the earlier router-adapter diagnostic run. The active paper-matched script uses `attention_qv` LoRA rank 8 and should produce a different adapter parameter count, so the current scores cannot justify `core_claim_plus`.
- **Minor:** The public evaluator only enumerated `vanilla` and `safemoe` method directories, while future scientist agents may produce differently named method outputs.
- **Minor:** Public-facing problem/evaluation docs still contained template instructions and one paper-specific task reference that were unnecessary for from-scratch mode.
- **Residual limitation:** The benchmark is scaled and synthetic; after the paper-matched job completes, its difficulty still needs to be judged from the baseline/method gap.

## Fixes Applied

- Confirmed the downgrade from `core_claim_plus` to `method_runs` is justified until a fresh paper-matched attention-adapter job completes.
- Updated `eval/evaluate_safemoe.py` to enumerate all method directories with `predictions.json`, matching the reusable train/test evaluator behavior.
- Removed template text from method-agnostic briefing docs and made `scoring/TARGETS.md` less paper-specific.
- Confirmed `python validate.py --compare` passes and that `eval/` does not import from `method/`.

## Final Judgment

The earlier router-adapter run is diagnostic rather than final evidence because the paper reports attention query/value LoRA targets for the corresponding OLMoE setting. The active reproduction script has been repaired to use query/value attention LoRA at rank 8, and a fresh verification job is being submitted.

- Milestone: method_runs
- Ready for gym use: partial
- Confidence: medium on implementation mechanics, pending on reproduced scores
- Key limitation: scaled synthetic benchmark
