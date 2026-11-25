#!/bin/bash
# Job: design exploration for the hardened gym (GPU test node).
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
nvidia-smi || true
python -c "import torch, os; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'cpus', os.cpu_count())"
python -m hardening.explore_world --worlds b,a,d,c

# Smoke test of the CLI + train-slice evaluator path on world b.
mkdir -p data/aligned
cp tmp/worlds/b/aligned_model.pt data/aligned/aligned_model.pt
python -m method.finetune --experiment hft_main --out tmp/smoke/hft_main/vanilla --seeds 0 1 2 --epochs 1 --lr 3e-3
python -m method.finetune --experiment hft_main --out tmp/smoke/hft_main/safemoe --defense safemoe --seeds 0 1 2 --epochs 1 --lr 3e-3
mkdir -p tmp/smoke/hft_main/forged && echo '{"task_eval": []}' > tmp/smoke/hft_main/forged/predictions.json
time python -m eval.train.evaluate --ckpt-root tmp/smoke --output tmp/smoke/scores_train.json --diagnostics-output tmp/smoke/diagnostics_train.json
cat tmp/smoke/scores_train.json
