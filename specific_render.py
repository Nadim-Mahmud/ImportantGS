# Render one image from a .ply Gaussian model, from one COLMAP camera pose, with the same settings as train.py.
# Edit the constants below, then run:  python specific_render.py

import math
import os
from argparse import ArgumentParser

import numpy as np
import torch

# Reuse render.py's imports (renderer, model, params, image saving).
from render import render_fastgs, GaussianModel, ModelParams, PipelineParams, torchvision
from arguments import OptimizationParams
from scene.cameras import MiniCam
from scene.colmap_loader import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2

# ---------------- constants ----------------
PLY_PATH = "output/chameleon_512x512/initial_pruned.ply"
SOURCE_PATH = "datasets/chameleon_512x512"   # folder with sparse/0
VIEW = 92                                   # camera view number = image name (100 -> images/100.png)
OUT_DIR = "output/chameleon_512x512/rendered"
# -------------------------------------------

# SH degree, background, mult and pipeline: the same defaults train.py uses (arguments/__init__.py).
parser = ArgumentParser()
model_args, opt_args, pipe_args = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
args = parser.parse_args([])
dataset, opt, pipeline = model_args.extract(args), opt_args.extract(args), pipe_args.extract(args)
SH_DEGREE = dataset.sh_degree                                  # 3
BACKGROUND = [1, 1, 1] if dataset.white_background else [0, 0, 0]  # black
MULT = opt.mult                                                # 0.5

# Camera pose for VIEW from the COLMAP model.
extrinsics = read_extrinsics_binary(os.path.join(SOURCE_PATH, "sparse/0/images.bin"))
intrinsics = read_intrinsics_binary(os.path.join(SOURCE_PATH, "sparse/0/cameras.bin"))
extr = next(e for e in extrinsics.values() if os.path.splitext(e.name)[0] == str(VIEW))
intr = intrinsics[extr.camera_id]
R = np.transpose(qvec2rotmat(extr.qvec))
T = np.array(extr.tvec)

# Same FoV as training (dataset_readers.readColmapCameras): from the COLMAP focal length.
fx = intr.params[0]
fy = intr.params[1] if intr.model == "PINHOLE" else fx
FOVX, FOVY = focal2fov(fx, intr.width), focal2fov(fy, intr.height)
FOV_DEG = math.degrees(FOVY)   # 30 deg for chameleon_512x512 (f = 955.4, 512 px)
OUT_PATH = os.path.join(OUT_DIR, f"{VIEW}_fov{FOV_DEG:.0f}.png")

world_view = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=FOVX, fovY=FOVY).transpose(0, 1).cuda()
full_proj = world_view.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
camera = MiniCam(intr.width, intr.height, FOVY, FOVX, 0.01, 100.0, world_view, full_proj)

gaussians = GaussianModel(SH_DEGREE, optimizer_type="default")
gaussians.load_ply(PLY_PATH)
background = torch.tensor(BACKGROUND, dtype=torch.float32, device="cuda")

with torch.no_grad():
    image = render_fastgs(camera, gaussians, pipeline, background, MULT)["render"].clamp(0, 1)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
torchvision.utils.save_image(image, OUT_PATH)
print(f"Rendered view {VIEW} ({intr.width}x{intr.height}, FoV {FOV_DEG:.2f} deg, "
      f"{gaussians.get_xyz.shape[0]} Gaussians) -> {OUT_PATH}")
