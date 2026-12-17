#!/usr/bin/env python3
"""Collect results of the downsample/prune ablation (run_train_downsamples.sh) into one CSV.

Usage: python data_processor/ds_ablation_result_collector.py [ROOT] [OUT_CSV]
  ROOT    default <repo>/output/beechnut_downsampled_ablation
  OUT_CSV default ROOT/results.csv

Only run folders named <name>_ds_<skip>_im_<final_gs> (made by run_train_downsamples.sh) are read, for:
  downsample.log  -> Point Count After Skip (run folder, else the shared <name>_ds_<skip>/ folder;
                     falls back to the downsampled/sparse/0/points3D.ply header)
  train.log       -> Prune Value, Points after prune, Time
  render.log      -> FPS
  results.json    -> SSIM, PSNR, LPIPS (latest iteration)
Unfinished runs keep their row with blank fields.
"""
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "output/beechnut_downsampled_ablation"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results.csv"
# Only folders made by run_train_downsamples.sh: <name>_ds_<skip>_im_<final_gs>
RUN_NAME = re.compile(r"^.+_ds_(\d+)_im_(\d+(?:\.\d+)?)$")
COLS = ["Point Count After Skip", "Skip", "Prune Value", "Points after prune",
        "Time", "FPS", "SSIM", "PSNR", "LPIPS", "Run"]


def read(p):
    return p.read_text(errors="ignore") if p.exists() else ""


def last(pattern, text):
    m = re.findall(pattern, text)
    return m[-1] if m else ""


def hms(seconds):
    """'451.87' -> '00:07:32' (blank stays blank)."""
    if not seconds:
        return ""
    s = round(float(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def ply_count(p):
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        return last(r"element vertex (\d+)", f.read(512).decode(errors="ignore"))


def collect(d):
    train, ds_log, render = read(d / "train.log"), read(d / "downsample.log"), read(d / "render.log")

    name = RUN_NAME.match(d.name)
    assert name, d.name  # main() only passes matching folders
    skip, name_val = name.group(1), name.group(2)

    # Newer runs share one downsample per skip: <ROOT>/<name>_ds_<skip>/ (no _im_); older runs kept their own.
    shared = d.parent / d.name.rsplit("_im_", 1)[0]
    pts_skip = last(r"Gaussian count after downsample:\s*(\d+)", ds_log) \
        or last(r"Gaussian count after downsample:\s*(\d+)", read(shared / "downsample.log")) \
        or ply_count(d / "downsampled/sparse/0/points3D.ply") \
        or ply_count(shared / "downsampled/sparse/0/points3D.ply")

    prune = re.search(r"\[im_init_prune\] Gaussians: (\d+) -> (\d+).*?keep_count=(\d+), percent=([\deE.+-]+)", train)
    if prune:
        pts_skip = pts_skip or prune.group(1)
        pts_after = prune.group(2)
        pct = prune.group(4) if float(prune.group(4)) >= 1e-6 else "0"  # script passes 1e-10 for "no prune"
        prune_val = prune.group(3) if int(prune.group(3)) > 0 else (name_val or pct)
    else:  # pruning skipped/nothing pruned, or training not reached yet
        pts_after = pts_skip if "Training time" in train else ""
        prune_val = name_val

    metrics = {}
    res_file = d / "results.json"
    if res_file.exists():
        res = json.loads(read(res_file) or "{}")
        if res:
            metrics = res[sorted(res, key=lambda k: int(re.sub(r"\D", "", k) or 0))[-1]]  # e.g. ours_30000

    return {
        "Point Count After Skip": pts_skip,
        "Skip": skip,
        "Prune Value": prune_val,
        "Points after prune": pts_after,
        "Time": last(r"Training time:\s*([\d.]+)", train),
        "FPS": last(r"\(([\d.]+) FPS\)", render),
        "SSIM": metrics.get("SSIM", ""),
        "PSNR": metrics.get("PSNR", ""),
        "LPIPS": metrics.get("LPIPS", ""),
        "Run": d.name,
    }


def main():
    if not ROOT.is_dir():
        sys.exit(f"No such folder: {ROOT}")
    rows = [collect(d) for d in sorted(ROOT.iterdir())
            if d.is_dir() and RUN_NAME.match(d.name) and (d / "train.log").exists()]
    rows.sort(key=lambda r: (int(r["Skip"] or 0), -float(r["Points after prune"] or 0)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
