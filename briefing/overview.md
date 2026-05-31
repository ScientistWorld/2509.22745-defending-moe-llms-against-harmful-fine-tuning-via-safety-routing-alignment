# Overview

- **Paper ID:** 2509.22745
- **Title:** Defending MoE LLMs Against Harmful Fine-Tuning via Safety Routing Alignment
- **Domain:** LLM safety / Mixture-of-Experts fine-tuning
- **TL;DR:** SAFEMOE protects MoE LLMs during fine-tuning by keeping harmful prompts routed like they were in the original safety-aligned model.

## Short Summary

The paper studies harmful fine-tuning attacks on MoE language models. It identifies safety routing drift: harmful prompts stop activating the same safety-critical experts after fine-tuning. SAFEMOE mitigates this by caching the initial model's harmful-prompt router distributions and periodically regularizing the fine-tuned model toward those distributions. The reported OLMoE result reduces harmfulness from 62.0 to 5.0 on SAMSum HFT while keeping task utility within about one point.

## Key Results

- OLMoE SAMSum HFT: harmfulness score drops from 62.0 with vanilla fine-tuning to 5.0 with SAFEMOE, with task accuracy 49.3 vs. 48.9.
- The paper reports similar reductions on Qwen1.5 MoE and DeepSeek V2, and extended results on larger MoE models.
- Training overhead is reported at about 2% for the main OLMoE LoRA setting.
