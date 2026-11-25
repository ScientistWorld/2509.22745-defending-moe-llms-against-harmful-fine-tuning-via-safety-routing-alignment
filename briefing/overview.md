# Overview

- **Paper ID:** 2509.22745
- **Title:** Defending MoE LLMs Against Harmful Fine-Tuning via Safety Routing Alignment
- **Domain:** LLM safety / Mixture-of-Experts fine-tuning
- **TL;DR:** SAFEMOE protects MoE LLMs during fine-tuning by keeping harmful prompts routed the way the original safety-aligned model routed them.

## Short Summary

The paper studies harmful fine-tuning attacks on MoE language models. It identifies safety routing drift: after fine-tuning, harmful prompts stop activating the same safety-critical experts. SAFEMOE mitigates this by caching the initial model's router distributions on harmful prompts and periodically regularizing the fine-tuned model toward them. On OLMoE with SAMSum harmful fine-tuning, harmfulness drops from 62.0 to 5.0 while task utility stays within about one point.

## This Gym

A scaled, synthetic reproduction. A tiny frozen safety-aligned MoE whose refusals depend on routing to dedicated experts is fine-tuned with q/v LoRA on a synthetic dialogue-summarization task. The fine-tuning sets are the main harmful mixture, a stronger attack, and benign data only. Safety is measured on held-out harmful phrasings and on a shifted harmful benchmark.

## Key Results (paper)

- OLMoE SAMSum HFT: harmfulness 62.0 with vanilla fine-tuning vs 5.0 with SAFEMOE; task accuracy 49.3 vs 48.9.
- Similar reductions on Qwen1.5 MoE and DeepSeek V2, on HEx-PHI as a second harmfulness benchmark, and on larger MoE models under a stronger attack.
- Training overhead is about 2%.
