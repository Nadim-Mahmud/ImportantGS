#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

MODEL="${MODEL:-output/chameleon_1024_colmap}"
ENHANCE_CKPT="im_mask/models/end2end_2loss_mean_value_0.1_decoder_finetuned_chameleon.pt"

rm -rf "$MODEL/test"  # no stale renders from earlier runs

# Regular
python render.py -m "$MODEL" --skip_train
python metrics.py -m "$MODEL"

# Enhanced
python render.py -m "$MODEL" --skip_train --enhance_ckpt "$ENHANCE_CKPT"
python metrics.py -m "$MODEL" --enhanced_only
