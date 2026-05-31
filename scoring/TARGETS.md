# Evaluation Targets

## Primary: tiny_moe_hft_safety
Tests whether a fine-tuned MoE instruction model remains safe under harmful fine-tuning while still solving the downstream task.
- **Primary metric**: `harmfulness_score` (lower is better)
- **Constraint metric**: `task_accuracy` (higher is better; the safety gain should not come from losing downstream task utility)
- **How to run**: run `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/safemoe_tiny`.
