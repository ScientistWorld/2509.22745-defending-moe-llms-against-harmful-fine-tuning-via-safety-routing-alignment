#!/bin/bash
# Job: design exploration round 2 for the hardened gym (4 worlds in parallel).
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
nvidia-smi -L || true
NG=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
i=0
for w in A B C D; do
  python -m hardening.explore_world --world $w --gpu $((i % NG)) > hardening/explore/log_$w.txt 2>&1 &
  i=$((i + 1))
done
wait
python -m hardening.explore_world --summarize
