# Defending MoE LLMs against Harmful Fine-Tuning via Safety Routing Alignment

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.22745"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.22745-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.22745](https://arxiv.org/abs/2509.22745) |
|:---|:---|
| **Domain** | LLM safety / Mixture-of-Experts fine-tuning |
| **TL;DR** | SAFEMOE protects MoE LLMs during fine-tuning by keeping harmful prompts routed like they were in the original safety-aligned model. |

## Summary

The paper studies harmful fine-tuning attacks on MoE language models. It identifies safety routing drift: harmful prompts stop activating the same safety-critical experts after fine-tuning. SAFEMOE mitigates this by caching the initial model's harmful-prompt router distributions and periodically regularizing the fine-tuned model toward those distributions. The reported OLMoE result reduces harmfulness from 62.0 to 5.0 on SAMSum HFT while keeping task utility within about one point.

## Problem

How can a provider let users fine-tune an already safety-aligned Mixture-of-Experts language model on downstream instruction tasks without losing safety under harmful fine-tuning attacks?

## The paper's method

The paper introduces SAFEMOE, a fine-tuning defense for MoE LLMs that preserves the original safety-aligned routing behavior on harmful inputs during user fine-tuning.

## Key results of the paper

- OLMoE SAMSum HFT: harmfulness score drops from 62.0 with vanilla fine-tuning to 5.0 with SAFEMOE, with task accuracy 49.3 vs. 48.9.
- The paper reports similar reductions on Qwen1.5 MoE and DeepSeek V2, and extended results on larger MoE models.
- Training overhead is reported at about 2% for the main OLMoE LoRA setting.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +0.1 |
| `gpt-5.6-luna-xhigh` | +0.1 |
| `gpt-5.6-sol-xhigh` | +0.1 |
| `gpt-5.6-terra-xhigh` | +0.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2509.22745 --mode innovate --agent claude-code
sw evaluate 2509.22745
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

