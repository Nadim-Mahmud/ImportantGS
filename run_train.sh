#!/usr/bin/env bash
set -euo pipefail

# Resolve data and output paths relative to this script.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# SOURCE="./datasets/chameleon_256x256"
# MODEL="${MODEL:-output/chameleon_256x256}"

# SOURCE="${SOURCE:-./datasets/chameleon_512x512}"
# MODEL="${MODEL:-output/chameleon_512x512}"

# SOURCE="./datasets/chameleon_256qube_vol_512x512_and_256x256_scaleddown_image"
# MODEL="${MODEL:-output/chameleon_256qube_vol_512x512_and_256x256_scaleddown_image}"

# SOURCE="./datasets/chameleon_1024x1024"
# MODEL="${MODEL:-output/datasets/chameleon_1024x1024}"


SOURCE="${SOURCE:-./datasets/miranda_1024x1024}"
MODEL="${MODEL:-output/miranda_downsampled_ablation/miranda_1024x1024_ds_15}"

# Gaussian-count ablation values. Defaults = maximum reduction (ablation config c00, t=0);
# paper values in comments. Override from the environment, e.g. PRUNE_BUDGET_RATIO=0.5 ./run_train.sh

# Extreme Vlues
# # Custom (aggressive) values — disabled; running with paper defaults below.
# DENSIFY_IMPORTANCE_THRESH="${DENSIFY_IMPORTANCE_THRESH:-20.0}"  # paper 5.0
# PRUNE_BUDGET_RATIO="${PRUNE_BUDGET_RATIO:-1.0}"                 # paper 0.5
# DENSIFY_MIN_OPACITY="${DENSIFY_MIN_OPACITY:-0.01}"              # paper 0.005
# FINAL_PRUNE_MIN_OPACITY="${FINAL_PRUNE_MIN_OPACITY:-0.2}"       # paper 0.1
# FINAL_PRUNE_SCORE_THRESH="${FINAL_PRUNE_SCORE_THRESH:-0.75}"    # paper 0.9
# DENSIFY_UNTIL_ITER="${DENSIFY_UNTIL_ITER:-4000}"                # paper 15000
# DENSIFICATION_INTERVAL="${DENSIFICATION_INTERVAL:-500}"         # upstream 500


# Medium Values
# DENSIFY_IMPORTANCE_THRESH="${DENSIFY_IMPORTANCE_THRESH:-10.0}"  # paper 5.0
# PRUNE_BUDGET_RATIO="${PRUNE_BUDGET_RATIO:-0.75}"                 # paper 0.5
# DENSIFY_MIN_OPACITY="${DENSIFY_MIN_OPACITY:-0.0075}"              # paper 0.005
# FINAL_PRUNE_MIN_OPACITY="${FINAL_PRUNE_MIN_OPACITY:-0.15}"       # paper 0.1
# FINAL_PRUNE_SCORE_THRESH="${FINAL_PRUNE_SCORE_THRESH:-0.85}"    # paper 0.9
# DENSIFY_UNTIL_ITER="${DENSIFY_UNTIL_ITER:-4500}"                # paper 15000
# DENSIFICATION_INTERVAL="${DENSIFICATION_INTERVAL:-500}"         # upstream 500



#Default values (paper defaults)
DENSIFY_IMPORTANCE_THRESH="${DENSIFY_IMPORTANCE_THRESH:-5.0}"  # paper 5.0
PRUNE_BUDGET_RATIO="${PRUNE_BUDGET_RATIO:-0.5}"                 # paper 0.5
DENSIFY_MIN_OPACITY="${DENSIFY_MIN_OPACITY:-0.005}"              # paper 0.005
FINAL_PRUNE_MIN_OPACITY="${FINAL_PRUNE_MIN_OPACITY:-0.1}"       # paper 0.1
FINAL_PRUNE_SCORE_THRESH="${FINAL_PRUNE_SCORE_THRESH:-0.9}"    # paper 0.9
DENSIFY_UNTIL_ITER="${DENSIFY_UNTIL_ITER:-5000}"                # paper 15000
DENSIFICATION_INTERVAL="${DENSIFICATION_INTERVAL:-500}"         # upstream FastGS runs (train_base.sh) use 500; arguments default is 100



# Initial Gaussians come from a voxel downsampled point cloud (im_mask/voxel_downsample.py), kept in $MODEL/downsampled.
# Along each axis it keeps one grid point, then drops the next SKIP (0 keeps all, 1 keeps every 2nd, ...).

SKIP=15

# Create the model dir first: tee opens $MODEL/train.log before train.py creates the folder.
mkdir -p -- "$MODEL"
DOWNSAMPLED="$MODEL/downsampled"
mkdir -p -- "$DOWNSAMPLED/sparse"
for entry in "$SOURCE"/*; do  # images etc. are linked from $SOURCE; only sparse/0 is new
    [[ "$(basename -- "$entry")" == "sparse" ]] && continue
    ln -sfn -- "$(realpath -- "$entry")" "$DOWNSAMPLED/$(basename -- "$entry")"
done
echo "Voxel downsampling $SOURCE/sparse/0 (skip=$SKIP) -> $DOWNSAMPLED/sparse/0"
PYTHONPATH="/home/vis/Projects/VisPlayground/scripts${PYTHONPATH:+:$PYTHONPATH}" \
    python -u im_utils/voxel_downsample.py --skip "$SKIP" --src "$SOURCE/sparse/0" --out "$DOWNSAMPLED/sparse/0" \
    2>&1 | tee "$MODEL/downsample.log"
echo "Gaussian count after downsample: $(grep -a -m 1 'element vertex' "$DOWNSAMPLED/sparse/0/points3D.ply" | awk '{print $3}')" | tee -a "$MODEL/downsample.log"

SOURCE="$DOWNSAMPLED"  # train.py and render.py use the downsampled images and sparse/0 point cloud



# # im_mask encoder mask in place of the L1 metric_map (densification scoring).
# # Off by default; turn on with IM_MASK=1 ./run_train.sh
# IM_MASK="${IM_MASK:-1}"
# IM_MASK_CKPT=""
# if [[ "$IM_MASK" == "1" ]]; then
#     IM_MASK_CKPT="${IM_MASK_CKPT_PATH:-im_mask/models/end2end_2loss_mean_value_0.1_83_epoches.pt}"
#     echo "Using im_mask encoder mask: $IM_MASK_CKPT"
# fi

# One-time im_mask pruning of the initial point cloud. Uses the im_mask model only for this step;
# densification scoring and rendering stay plain FastGS (no --im_mask_ckpt).
# IM_INIT_PRUNE=1 enables it; IM_INIT_PRUNE_PERCENT = fraction (0..1) of Gaussians to remove, lowest masked-pixel ratio first.
IM_INIT_PRUNE="${IM_INIT_PRUNE:-1}"
IM_INIT_PRUNE_PERCENT="${IM_INIT_PRUNE_PERCENT:-0.0000000001}"
# IM_INIT_KEEP_COUNT > 0 keeps exactly that many Gaussians and ignores IM_INIT_PRUNE_PERCENT; 0 = use the percent.
IM_INIT_KEEP_COUNT="${IM_INIT_KEEP_COUNT:-0}"  # paper 2335085 (miranda_1024x1024_ds_5_im_2335085)
IM_INIT_PRUNE_CKPT="${IM_MASK_CKPT_PATH:-im_mask/models/end2end_2loss_mean_value_0.1_decoder_finetuned_chameleon.pt}"
INIT_PRUNE_ARGS=()
if [[ "$IM_INIT_PRUNE" == "1" ]]; then
    INIT_PRUNE_ARGS=(--im_init_prune --im_init_prune_ckpt "$IM_INIT_PRUNE_CKPT" --im_init_prune_percent "$IM_INIT_PRUNE_PERCENT" --im_init_keep_count "$IM_INIT_KEEP_COUNT")
    echo "Initial im_mask pruning on (keep_count=$IM_INIT_KEEP_COUNT, percent=$IM_INIT_PRUNE_PERCENT, ckpt=$IM_INIT_PRUNE_CKPT)"
fi



# im_mask for densification scoring is disabled. To re-enable, uncomment the block above and add to the train.py command:
#    --im_mask_ckpt "$IM_MASK_CKPT"
# Train mipnerf (--eval holds out every 8th view for testing).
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
    ${INIT_PRUNE_ARGS[@]+"${INIT_PRUNE_ARGS[@]}"} \
    --test_iterations 30000 --save_iterations 30000 2>&1 | tee "$MODEL/train.log"

# Reconstruction: URNet x2 super-resolution (256 -> 512) of the render -> test/ours_<iter>_urnet (512x512),
# (The pixel-averaging 2x upsample baseline, test/ours_<iter>_upsampled_avg, is commented out in render.py.)
# Ours: enhancement (IMNet decoder, 256 -> 256), then our RNN (256 -> 512) -> test/ours_<iter>_enhanced_rnn
# (needs RECONSTRUCT=1 for the 512 GT). The enhancer-only output (ours_<iter>_enhanced) is commented out in render.py. Turn off with ENHANCE=0.
# RECONSTRUCT_GT = real 512x512 GT folder (same filenames), relative to $SOURCE or absolute. GT is never resized.
ENHANCE="${ENHANCE:-0}"
RECONSTRUCT="${RECONSTRUCT:-0}"
ENHANCE_CKPT="${ENHANCE_CKPT:-im_mask/models/end2end_2loss_mean_value_0.1_rnn_finetuned_chameleon.pt}"
RECONSTRUCT_GT="${RECONSTRUCT_GT:-images_512x512}"  # 512x512 GT inside $SOURCE
SR_CKPT="${SR_CKPT:-submodules/URNet/pre_trained/urn_x2.pt}"  # pretrained URNet x2
RENDER_ARGS=()
if [[ "$ENHANCE" == "1" ]]; then
    RENDER_ARGS+=(--enhance_ckpt "$ENHANCE_CKPT")
    echo "Enhancement on (ckpt=$ENHANCE_CKPT)"
fi
if [[ "$RECONSTRUCT" == "1" ]]; then
    RENDER_ARGS+=(--reconstruct --sr_ckpt "$SR_CKPT" --reconstruct_gt_images "$RECONSTRUCT_GT")
    echo "Reconstruction 256->512 on (URNet=$SR_CKPT, GT=$SOURCE/$RECONSTRUCT_GT)"
fi

# Render held-out views and compute metrics (metrics.py evaluates every ours_* folder under test/).
rm -rf -- "$MODEL/test"  # no stale renders from earlier runs
python -u render.py -m "$MODEL" --skip_train ${RENDER_ARGS[@]+"${RENDER_ARGS[@]}"} 2>&1 | tee "$MODEL/render.log"
python -u metrics.py -m "$MODEL" 2>&1 | tee "$MODEL/metrics.log"

# Summarize the final Gaussian count from the saved point cloud.
PLY="$(ls -d "$MODEL"/point_cloud/iteration_*/point_cloud.ply 2>/dev/null | sort -V | tail -n 1 || true)"
if [[ -z "$PLY" ]]; then
    echo "No trained point cloud in $MODEL/point_cloud; run the training step first." >&2
    exit 1
fi
echo "Final Gaussian count: $(grep -a -m 1 'element vertex' "$PLY" | awk '{print $3}') ($PLY)"
grep -h -E 'Gaussian number|Training time' "$MODEL/train.log"
