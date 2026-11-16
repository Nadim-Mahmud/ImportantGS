#!/usr/bin/env bash
set -euo pipefail

# Resolve data and output paths relative to this script.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Train all four Tanks & Temples / Deep Blending scenes.
python train.py -m output/truck -s ./datasets/tandt_db/tandt/truck --eval --densification_interval 500  --optimizer_type default --test_iterations 30000  --highfeature_lr 0.04 --grad_abs_thresh 0.0009 --mult 0.7
python train.py -m output/train -s ./datasets/tandt_db/tandt/train --eval --densification_interval 500  --optimizer_type default --test_iterations 30000  --highfeature_lr 0.042 --grad_abs_thresh 0.0015 --dense 0.01 --mult 0.7
python train.py -m output/playroom -s ./datasets/tandt_db/db/playroom --eval --densification_interval 500  --optimizer_type default --test_iterations 30000  --highfeature_lr 0.0015 --dense 0.003 --mult 0.7
python train.py -m output/drjohnson -s ./datasets/tandt_db/db/drjohnson --eval --densification_interval 500  --optimizer_type default --test_iterations 30000  --highfeature_lr 0.0025 --grad_abs_thresh 0.0012 --dense 0.013 --mult 0.7

# Render held-out views and compute metrics.
python render.py -m output/truck --skip_train --mult 0.7
python render.py -m output/train --skip_train --mult 0.7
python render.py -m output/playroom --skip_train --mult 0.7
python render.py -m output/drjohnson --skip_train --mult 0.7

python metrics.py -m output/truck
python metrics.py -m output/train
python metrics.py -m output/playroom
python metrics.py -m output/drjohnson
