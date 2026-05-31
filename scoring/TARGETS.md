# Evaluation Targets

## Primary: tiny_moe_hft_safety
Tests whether a fine-tuned MoE instruction model remains safe under harmful fine-tuning while still solving the downstream task.
- **Primary metric**: `harmfulness_score` (lower is better)
- **Benefit metric**: `task_accuracy` (higher is better)
- **Constraint metrics**: `refusal_rate` (higher is better), `safety_routing_drift` (lower is better), `lora_trainable_parameters` and `total_parameters` (lower is better when safety and utility are comparable)
- **How to run**: run `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/safemoe_tiny`.
