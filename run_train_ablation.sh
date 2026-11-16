#!/usr/bin/env bash
# Ablation run: Gaussian-count parameters fixed at their extreme (reduced) values.
# For each config: train.py -> render.py -> copy images into the ablation folder.
#
#   $OUT/gt/00042.png            ground truth (identical for every config, stored once)
#   $OUT/rendered/00042_c03.png  render of view 00042 by config c03 (prefix matches gt)
#   $OUT/meta.json               params for every rendered image (only place configs are stored)
#
# Re-running resumes: finished trainings and renders are skipped.
set -euo pipefail

# Resolve data and output paths relative to this script.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SOURCE="./datasets/chameleon_vol"
OUT="output/ablation/fsgs_ablation"          # final dataset
RUNS="output/ablation/fsgs_ablation_runs"    # trained models + logs per config
export ITERS=15000

if [[ ! -f "$SOURCE/sparse/0/images.bin" ]]; then
    echo "Missing COLMAP file: $SOURCE/sparse/0/images.bin" >&2
    exit 1
fi
mkdir -p "$OUT/gt" "$OUT/rendered" "$RUNS"

# Every view of the model is rendered, so pairs = #images.
NUM_IMAGES=$(find "$SOURCE/images" -maxdepth 1 -type f | wc -l)
NUM_CONFIGS=1
echo "$NUM_IMAGES images/config x $NUM_CONFIGS configs = $((NUM_IMAGES * NUM_CONFIGS)) pairs"

# One line per config: "<id> <json params> <cli flags>".
# Single config: every param fixed at its extreme (reduced) value.
CONFIGS=$(python - <<'EOF'

import json
spec = {
    "densify_importance_thresh": 20.0,
    "prune_budget_ratio":        1.0,
    "densify_min_opacity":       0.01,
    "final_prune_min_opacity":   0.2,
    "final_prune_score_thresh":  0.75,
    "densify_until_iter":        7500,
    "densification_interval":    500,
}
flags = " ".join(f"--{k} {v}" for k, v in spec.items())
print("c00", json.dumps(spec, separators=(",", ":")), flags, sep="\t")
EOF
)

# Progress helpers: timestamped log line and h/m/s formatting.
log() { echo "[$(date '+%H:%M:%S')] $*"; }
fmt() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }

SWEEP_START=$SECONDS
WORK_TIME=0     # seconds spent on configs that actually trained/rendered (for ETA)
WORK_DONE=0     # number of such configs
IDX=0

# Read configs from fd 3 so train.py/render.py cannot consume the loop's stdin.
while IFS=$'\t' read -r CID PARAMS FLAGS <&3; do
    IDX=$((IDX + 1))
    MODEL="$RUNS/$CID"
    RENDER_DIR="$MODEL/train/ours_$ITERS"
    CFG_START=$SECONDS
    DID_WORK=0
    mkdir -p "$MODEL"
    echo
    log "========== [$IDX/$NUM_CONFIGS] $CID =========="
    log "params: $PARAMS"

    # 1) Train (no --eval: all views are training views, no held-out evaluation).
    if [[ ! -f "$MODEL/point_cloud/iteration_$ITERS/point_cloud.ply" ]]; then
        log "[$IDX/$NUM_CONFIGS] $CID training ($ITERS iterations)..."
        t0=$SECONDS
        # shellcheck disable=SC2086
        python -u train.py -m "$MODEL" -s "$SOURCE" -i images \
            --optimizer_type default \
            --iterations $ITERS --position_lr_max_steps $ITERS \
            --save_iterations $ITERS \
            $FLAGS 2>&1 | tee "$MODEL/train.log"
        log "[$IDX/$NUM_CONFIGS] $CID training done in $(fmt $((SECONDS - t0)))"
        DID_WORK=1
    else
        log "[$IDX/$NUM_CONFIGS] $CID already trained, skipping"
    fi
    PLY="$MODEL/point_cloud/iteration_$ITERS/point_cloud.ply"
    log "[$IDX/$NUM_CONFIGS] $CID Gaussians: $(grep -a -m 1 'element vertex' "$PLY" | awk '{print $3}')"

    # 2) Render all views with the stock render.py.
    if [[ $(find "$RENDER_DIR/renders" -name '*.png' 2>/dev/null | wc -l) -ne $NUM_IMAGES ]]; then
        log "[$IDX/$NUM_CONFIGS] $CID rendering $NUM_IMAGES views..."
        t0=$SECONDS
        python -u render.py -m "$MODEL" --iteration $ITERS --skip_test 2>&1 | tee "$MODEL/render.log"
        log "[$IDX/$NUM_CONFIGS] $CID rendering done in $(fmt $((SECONDS - t0)))"
        DID_WORK=1
    else
        log "[$IDX/$NUM_CONFIGS] $CID already rendered, skipping"
    fi

    # 3) Copy into the ablation folder. GT is stored once; renders get a _<config> suffix.
    for f in "$RENDER_DIR"/renders/*.png; do
        name=$(basename "$f" .png)
        cp "$f" "$OUT/rendered/${name}_${CID}.png"
        if [[ ! -f "$OUT/gt/$name.png" ]]; then
            cp "$RENDER_DIR/gt/$name.png" "$OUT/gt/$name.png"
        elif ! cmp -s "$RENDER_DIR/gt/$name.png" "$OUT/gt/$name.png"; then
            echo "WARNING: $CID gt/$name.png differs from stored gt" >&2
        fi
    done

    # Overall progress + ETA (average over configs that did real work this session).
    if (( DID_WORK )); then
        WORK_TIME=$((WORK_TIME + SECONDS - CFG_START))
        WORK_DONE=$((WORK_DONE + 1))
    fi
    REMAINING=$((NUM_CONFIGS - IDX))
    ETA="n/a"
    (( WORK_DONE > 0 )) && ETA=$(fmt $((WORK_TIME / WORK_DONE * REMAINING)))
    log "[$IDX/$NUM_CONFIGS] $CID finished in $(fmt $((SECONDS - CFG_START))) | pairs so far: $(ls "$OUT/rendered" | wc -l)/$((NUM_IMAGES * NUM_CONFIGS)) | elapsed $(fmt $((SECONDS - SWEEP_START))) | ETA $ETA"
done 3<<< "$CONFIGS"

# 4) meta.json: one entry per rendered image with the params of its config.
log "Writing meta.json..."
python - "$OUT" "$RUNS" "$CONFIGS" <<'EOF'
import json, os, re, sys
out, runs, configs = sys.argv[1:]
params, gaussians = {}, {}
for line in configs.splitlines():
    cid, p, _ = line.split("\t")
    params[cid] = json.loads(p)
    ply = os.path.join(runs, cid, "point_cloud", f"iteration_{os.environ['ITERS']}", "point_cloud.ply")
    if os.path.isfile(ply):
        with open(ply, "rb") as f:
            m = re.search(rb"element vertex (\d+)", f.read(1024))
        gaussians[cid] = int(m.group(1)) if m else None
meta = []
for fname in sorted(os.listdir(os.path.join(out, "rendered"))):
    name, cid = os.path.splitext(fname)[0].rsplit("_", 1)
    meta.append({"rendered": f"rendered/{fname}", "gt": f"gt/{name}.png", "config_id": cid,
                 "num_gaussians": gaussians.get(cid), "params": params.get(cid)})
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
print(f"meta.json: {len(meta)} entries")
EOF
log "Done in $(fmt $((SECONDS - SWEEP_START))) | GT: $(ls "$OUT/gt" | wc -l)  rendered: $(ls "$OUT/rendered" | wc -l) | $OUT"
