"""Render all cameras of datasets/chameleon_vol with each chameleon_256x256_per_XX model,
randomly pick 500 per model, and save (render, gt) pairs to output/chameleon_256x256_random_dataset."""

import random
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torchvision
from tqdm import tqdm

from scene import Scene
from gaussian_renderer import GaussianModel, render_fastgs

PERCENTS = (10, 20, 30, 40, 50, 60)
INPUTS = {p: ROOT / f"output/chameleon_256x256_per_{p}" for p in PERCENTS}
SOURCE = ROOT / "datasets/chameleon_vol"
OUT = ROOT / "output/chameleon_256x256_random_dataset"

NUM_PICK, SEED = 500, 42
PIPE = Namespace(separate_sh=True, convert_SHs_python=False, compute_cov3D_python=False,
                 debug=False, antialiasing=False)

random.seed(SEED)
for d in ("renders", "gt"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
bg = torch.zeros(3, device="cuda")

with torch.no_grad():
    for pct, model in INPUTS.items():
        args = Namespace(model_path=str(model), source_path=str(SOURCE), images="images",
                         eval=False, resolution=-1, data_device="cuda", sh_degree=3,
                         white_background=False)
        gaussians = GaussianModel(3)
        cams = Scene(args, gaussians, load_iteration=-1, shuffle=False).getTrainCameras()
        renders = [render_fastgs(c, gaussians, PIPE, bg, 0.5)["render"].clamp(0, 1).cpu()
                   for c in tqdm(cams, desc=f"Rendering {pct}%")]

        for i in tqdm(random.sample(range(len(cams)), NUM_PICK), desc=f"Saving {pct}%"):
            name = f"img{cams[i].image_name}_cam{cams[i].colmap_id}_{pct}percent.png"
            torchvision.utils.save_image(renders[i], OUT / "renders" / name)
            torchvision.utils.save_image(cams[i].original_image[:3], OUT / "gt" / name)
