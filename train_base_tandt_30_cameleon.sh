#!/usr/bin/env bash
set -euo pipefail

# Resolve data and output paths relative to this script.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Train Cameleon with 30% of image pixels set to black.
python train.py -m output/cameleon -s ./datasets/cameleon -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000

# Render held-out views and compute metrics.
python render.py -m output/cameleon --skip_train
python metrics.py -m output/cameleon
