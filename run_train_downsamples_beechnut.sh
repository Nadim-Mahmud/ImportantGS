#!/usr/bin/env bash
set -euo pipefail

# Resolve data and output paths relative to this script.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

final_gs_list=(
    $(seq 0.00 0.05 0.75)
    0.80 0.85
    $(seq 0.90 0.02 0.98)
)

SOURCE="${SOURCE:-./datasets/beechnut_1024x1024}"
MODEL_ROOT="${MODEL_ROOT:-output/beechnut_downsampled_ablation}"

# "full" trains on the original, un-downsampled cloud ($SOURCE/sparse/0, ~5.4M points) as the baseline.
for skip_value in full 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do

    SKIP="$skip_value"
    SKIP_START=$(date +%s)
    echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] Starting skip=$skip_value ====="

    # Downsample once per skip value; every final_gs run of this skip trains from the same cloud.
    # Along each axis it keeps one grid point, then drops the next SKIP (0 keeps all, 1 keeps every 2nd, ...).
    # Don't delete $DS_DIR while runs need it: their cfg_args (used by render.py) point here.
    if [[ "$skip_value" == "full" ]]; then
        # Original cloud: train straight from $SOURCE, no downsample step.
        DOWNSAMPLED="$(realpath -- "$SOURCE")"
        echo "Using original point cloud: $DOWNSAMPLED/sparse/0/points3D.ply"
    else
        DS_DIR="$MODEL_ROOT/beechnut_1024x1024_ds_${skip_value}"
        DOWNSAMPLED="$DS_DIR/downsampled"
        mkdir -p -- "$DOWNSAMPLED/sparse"

        if grep -qa 'Gaussian count after downsample' "$DS_DIR/downsample.log" 2>/dev/null \
           && [[ -f "$DOWNSAMPLED/sparse/0/points3D.ply" ]]; then
            echo "Reusing downsample: $DOWNSAMPLED"  # resume: don't re-read the full source cloud
        else
            for entry in "$SOURCE"/*; do  # images etc. are linked from $SOURCE; only sparse/0 is new
                [[ "$(basename -- "$entry")" == "sparse" ]] && continue
                ln -sfn -- "$(realpath -- "$entry")" "$DOWNSAMPLED/$(basename -- "$entry")"
            done
            echo "Voxel downsampling $SOURCE/sparse/0 (skip=$SKIP) -> $DOWNSAMPLED/sparse/0"
            python -u im_utils/voxel_downsample.py --skip "$SKIP" --src "$SOURCE/sparse/0" --out "$DOWNSAMPLED/sparse/0" \
                2>&1 | tee "$DS_DIR/downsample.log"
            echo "Gaussian count after downsample: $(grep -a -m 1 'element vertex' "$DOWNSAMPLED/sparse/0/points3D.ply" | awk '{print $3}')" | tee -a "$DS_DIR/downsample.log"
        fi
    fi
    N_DS=$(grep -a -m 1 'element vertex' "$DOWNSAMPLED/sparse/0/points3D.ply" | awk '{print $3}')
    echo "Initial point count for skip=$skip_value: $N_DS"

    for final_gs in "${final_gs_list[@]}"; do

        MODEL="$MODEL_ROOT/beechnut_1024x1024_ds_${skip_value}_im_${final_gs}"


        # Resume: training counts as done when train.log has the final "Training time" line
        # and the final checkpoint was saved. Done + fresh metrics -> skip the run;
        # done but no metrics -> skip downsample/training, only render + metrics.
        TRAIN_DONE=0
        if grep -qa 'Training time' "$MODEL/train.log" 2>/dev/null \
           && [[ -f "$MODEL/point_cloud/iteration_30000/point_cloud.ply" ]]; then
            TRAIN_DONE=1
        fi
        if [[ "$TRAIN_DONE" == 1 && -f "$MODEL/results.json" && "$MODEL/results.json" -nt "$MODEL/train.log" ]]; then
            echo "Already done, skipping: $MODEL"
            continue
        fi

        if [[ "$TRAIN_DONE" == 0 ]]; then

            if [[ "$final_gs" == "0.00" ]]; then
                IM_INIT_KEEP_COUNT=0
                IM_INIT_PRUNE_PERCENT=0.0000000001
            else
                IM_INIT_KEEP_COUNT=0
                IM_INIT_PRUNE_PERCENT=$final_gs
            fi


            # One-time im_mask pruning of the initial point cloud. Uses the im_mask model only for this step;
            # densification scoring and rendering stay plain FastGS (no --im_mask_ckpt).
            # IM_INIT_PRUNE=1 enables it; IM_INIT_PRUNE_PERCENT = fraction (0..1) of Gaussians to remove, lowest masked-pixel ratio first.
            IM_INIT_PRUNE="${IM_INIT_PRUNE:-1}"
            IM_INIT_PRUNE_CKPT="${IM_MASK_CKPT_PATH:-im_mask/models/end2end_2loss_mean_value_0.1_decoder_finetuned_chameleon.pt}"
            INIT_PRUNE_ARGS=()

            if [[ "$IM_INIT_PRUNE" == "1" ]]; then
                INIT_PRUNE_ARGS=(--im_init_prune --im_init_prune_ckpt "$IM_INIT_PRUNE_CKPT" --im_init_prune_percent "$IM_INIT_PRUNE_PERCENT" --im_init_keep_count "$IM_INIT_KEEP_COUNT")
                echo "Initial im_mask pruning on (keep_count=$IM_INIT_KEEP_COUNT, percent=$IM_INIT_PRUNE_PERCENT, ckpt=$IM_INIT_PRUNE_CKPT)"
            fi



            # im_mask for densification scoring is disabled. To re-enable, uncomment the block above and add to the train.py command:
            #    --im_mask_ckpt "$IM_MASK_CKPT"
            # Create the model dir first: tee opens $MODEL/train.log before train.py creates the folder.
            mkdir -p -- "$MODEL"
            # Train mipnerf (--eval holds out every 8th view for testing).
            python -u train.py -m "$MODEL" -s "$DOWNSAMPLED" -i images --eval \
                --optimizer_type default \
                --iterations 30000 --position_lr_max_steps 30000 \
                ${INIT_PRUNE_ARGS[@]+"${INIT_PRUNE_ARGS[@]}"} \
                --test_iterations 30000 --save_iterations 30000 2>&1 | tee "$MODEL/train.log"
        else
            echo "Training already done, running render + metrics only: $MODEL"
        fi

        rm -rf -- "$MODEL/test"  # no stale renders from earlier runs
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

    done

    echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] Finished skip=$skip_value (elapsed $(( $(date +%s) - SKIP_START ))s) ====="
done