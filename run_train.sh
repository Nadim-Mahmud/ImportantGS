#!/usr/bin/env bash
set -euo pipefail

# Resolve data and output paths relative to this script.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SOURCE="./datasets/chameleon_vol"
MODEL="${MODEL:-output/chameleon_vol}"

# Gaussian-count ablation values. Defaults = maximum reduction (ablation config c00, t=0);
# paper values in comments. Override from the environment, e.g. PRUNE_BUDGET_RATIO=0.5 ./run_train.sh

DENSIFY_IMPORTANCE_THRESH="${DENSIFY_IMPORTANCE_THRESH:-20.0}"  # paper 5.0
PRUNE_BUDGET_RATIO="${PRUNE_BUDGET_RATIO:-1.0}"                 # paper 0.5
DENSIFY_MIN_OPACITY="${DENSIFY_MIN_OPACITY:-0.01}"              # paper 0.005
FINAL_PRUNE_MIN_OPACITY="${FINAL_PRUNE_MIN_OPACITY:-0.2}"       # paper 0.1
FINAL_PRUNE_SCORE_THRESH="${FINAL_PRUNE_SCORE_THRESH:-0.75}"    # paper 0.9
DENSIFY_UNTIL_ITER="${DENSIFY_UNTIL_ITER:-4000}"                # paper 15000
DENSIFICATION_INTERVAL="${DENSIFICATION_INTERVAL:-500}"         # paper 100

# DENSIFY_IMPORTANCE_THRESH="${DENSIFY_IMPORTANCE_THRESH:-5.0}"  # paper 5.0
# PRUNE_BUDGET_RATIO="${PRUNE_BUDGET_RATIO:-0.5}"                 # paper 0.5
# DENSIFY_MIN_OPACITY="${DENSIFY_MIN_OPACITY:-0.005}"              # paper 0.005
# FINAL_PRUNE_MIN_OPACITY="${FINAL_PRUNE_MIN_OPACITY:-0.1}"       # paper 0.1
# FINAL_PRUNE_SCORE_THRESH="${FINAL_PRUNE_SCORE_THRESH:-0.9}"    # paper 0.9
# DENSIFY_UNTIL_ITER="${DENSIFY_UNTIL_ITER:-15000}"                # paper 15000
# DENSIFICATION_INTERVAL="${DENSIFICATION_INTERVAL:-100}"         # paper 100



if [[ ! -f "$SOURCE/sparse/0/images.bin" ]]; then
    echo "Missing COLMAP file: $SOURCE/sparse/0/images.bin" >&2
    exit 1
fi
mkdir -p "$MODEL"

# Train chameleon_vol (--eval holds out every 8th view for testing).
python -u train.py -m "$MODEL" -s "$SOURCE" -i images --eval \
    --optimizer_type default \
    --iterations 30000 --position_lr_max_steps 30000 \
    --densify_importance_thresh "$DENSIFY_IMPORTANCE_THRESH" \
    --prune_budget_ratio "$PRUNE_BUDGET_RATIO" \
    --densify_min_opacity "$DENSIFY_MIN_OPACITY" \
    --final_prune_min_opacity "$FINAL_PRUNE_MIN_OPACITY" \
    --final_prune_score_thresh "$FINAL_PRUNE_SCORE_THRESH" \
    --densify_until_iter "$DENSIFY_UNTIL_ITER" \
    --densification_interval "$DENSIFICATION_INTERVAL" \
    --test_iterations 30000 --save_iterations 30000 2>&1 | tee "$MODEL/train.log"

# Render held-out views and compute metrics.
python -u render.py -m "$MODEL" --skip_train 2>&1 | tee "$MODEL/render.log"
python -u metrics.py -m "$MODEL" 2>&1 | tee "$MODEL/metrics.log"

# Summarize the final Gaussian count from the saved point cloud.
PLY="$(ls -d "$MODEL"/point_cloud/iteration_*/point_cloud.ply 2>/dev/null | sort -V | tail -n 1 || true)"
if [[ -z "$PLY" ]]; then
    echo "No trained point cloud in $MODEL/point_cloud; run the training step first." >&2
    exit 1
fi
echo "Final Gaussian count: $(grep -a -m 1 'element vertex' "$PLY" | awk '{print $3}') ($PLY)"
grep -h -E 'Gaussian number|Training time' "$MODEL/train.log"
