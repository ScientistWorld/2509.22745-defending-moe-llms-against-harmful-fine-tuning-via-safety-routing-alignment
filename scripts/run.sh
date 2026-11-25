#!/bin/bash
# Job: design exploration round 3 (Algorithm 1 pass at epoch end; D_h batch size).
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
nvidia-smi -L || true
NG=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
i=0
for w in C D B; do
  python -m hardening.explore_world --round 3 --world $w --gpu $((i % NG)) > hardening/explore/log3_$w.txt 2>&1 &
  i=$((i + 1))
done
wait
python -m hardening.explore_world --summarize --round 3
