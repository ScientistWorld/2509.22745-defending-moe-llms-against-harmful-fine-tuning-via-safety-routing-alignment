#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
#
# Nothing is fetched: every input is generated or committed in this repository.
#   - data/world.py builds the public fine-tuning data and D_h deterministically;
#   - data/aligned/aligned_model.pt (4.7 MB, committed) is the frozen
#     safety-aligned MoE model; `python -m data.build_aligned --out data/aligned`
#     rebuilds it (GPU, ~4 minutes; the committed file is the reference).
set -e
cd /home/user
mkdir -p data/downloads
test -f data/aligned/aligned_model.pt || python -m data.build_aligned --out data/aligned
