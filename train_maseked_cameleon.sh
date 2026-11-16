#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Set MASKED_DATA_ROOT when the dataset is mounted outside this repository.
DATA_ROOT="${MASKED_DATA_ROOT:-$SCRIPT_DIR/datasets/cameleon_masked}"
SOURCE="$DATA_ROOT/cameleon"

for variant in view2image_training_1201_0.025 view2image_training_1201_0.05 view2image_training_1201_0.1; do
    images="$DATA_ROOT/masked/$variant/images"
    model="output/cameleon_masked/$variant"
    if [[ ! -d "$images" ]]; then
        echo "Missing image directory: $images" >&2
        exit 1
    fi
    if [[ ! -f "$SOURCE/sparse/0/images.bin" ]]; then
        echo "Missing COLMAP file: $SOURCE/sparse/0/images.bin" >&2
        exit 1
    fi


    mkdir -p "$model"
    python -u train.py -m "$model" -s "$SOURCE" -i "$images" --eval \
        --densification_interval 500 --optimizer_type default \
        --iterations 30000 --test_iterations 30000 --save_iterations 30000 2>&1 | tee "$model/train.log"
    python -u render.py -m "$model" --skip_train 2>&1 | tee "$model/render.log"
    python -u metrics.py -m "$model" 2>&1 | tee "$model/metrics.log"
done
