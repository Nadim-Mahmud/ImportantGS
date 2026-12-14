#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render_fastgs
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
import time
from utils.im_mask_utils import (load_im_model as load_enhancer, enhance, enhance_rnn, super_resolve, avg_upsample, load_urnet, URNET_X2_CKPT, RECON_RES)
import glob
import numpy as np
from PIL import Image


def load_gt(source_path, folder, image_name, size_hw):
    """Load <source_path>/<folder>/<image_name>.* (same filename as the rendered view) as 3xHxW in [0,1].
    folder may also be an absolute path. The image must already be size_hw: GT is never resized."""
    matches = sorted(glob.glob(os.path.join(source_path, folder, glob.escape(image_name) + ".*")))
    if not matches:
        raise FileNotFoundError(f"No GT for '{image_name}' in {os.path.join(source_path, folder)}")
    img = Image.open(matches[0]).convert("RGB")
    H, W = size_hw
    if img.size != (W, H):
        raise ValueError(f"GT {matches[0]} is {img.size[0]}x{img.size[1]}, expected {W}x{H}")
    return torch.from_numpy(np.array(img)).float().div(255.0).permute(2, 0, 1).cuda()


def make_method_dirs(model_path, name, method):
    """<model_path>/<name>/<method>/{renders,gt}: metrics.py evaluates each method folder on its own."""
    d = os.path.join(model_path, name, method)
    paths = {"renders": os.path.join(d, "renders"), "gt": os.path.join(d, "gt")}
    for p in paths.values():
        makedirs(p, exist_ok=True)
    return paths


def save_pair(paths, fname, render, gt):
    assert render.shape[-2:] == gt.shape[-2:], f"render {tuple(render.shape)} vs gt {tuple(gt.shape)}"
    torchvision.utils.save_image(render, os.path.join(paths["renders"], fname))
    torchvision.utils.save_image(gt, os.path.join(paths["gt"], fname))


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, args, enhancer=None, sr_model=None):
    do_reconstruct = sr_model is not None

    base = make_method_dirs(model_path, name, "ours_{}".format(iteration))
    print(f"[{name}] ours_{iteration}: plain render (256x256)")
    # enhancer-only output (256x256 decoder output vs 256x256 training GT) -- disabled
    # if enhancer is not None:
    #     enh = make_method_dirs(model_path, name, "ours_{}_enhanced".format(iteration))
    if do_reconstruct:
        # 512x512 URNet output of the render vs real 512x512 GT
        rec = make_method_dirs(model_path, name, "ours_{}_urnet".format(iteration))
        print(f"[{name}] ours_{iteration}_urnet: render upsampled using URNet (256 -> 512)")
        # plain pixel-averaging 2x upsample of the render (no network), same 512x512 GT -- disabled
        # avg = make_method_dirs(model_path, name, "ours_{}_upsampled_avg".format(iteration))
    if enhancer is not None and do_reconstruct:
        # 512x512 output of our decoder + our RNN vs real 512x512 GT
        enh_rnn = make_method_dirs(model_path, name, "ours_{}_enhanced_rnn".format(iteration))
        print(f"[{name}] ours_{iteration}_enhanced_rnn: using ours enhancer (decoder) + ours RNN "
              f"({args.enhance_ckpt}), 256 -> 512")

    render_time = sr_time = enh_rnn_time = 0.0

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        fname = '{0:05d}'.format(idx) + ".png"

        torch.cuda.synchronize()
        t0 = time.time()
        rendering = render_fastgs(view, gaussians, pipeline, background, args.mult)["render"]
        torch.cuda.synchronize()
        render_time += time.time() - t0

        gt = view.original_image[0:3, :, :]
        save_pair(base, fname, rendering, gt)

        # --- Enhancer-only output (decoder, 256 -> 256) -- disabled ---
        # enhanced = enhance(enhancer, rendering)
        # save_pair(enh, fname, enhanced, gt)

        if do_reconstruct:
            rec_gt = load_gt(args.source_path, args.reconstruct_gt_images, view.image_name, (RECON_RES, RECON_RES))

            # --- Reconstruction of the render (URNet x2, 256 -> 512) ---
            t0 = time.time()
            recon = super_resolve(sr_model, rendering)
            torch.cuda.synchronize()
            sr_time += time.time() - t0
            save_pair(rec, fname, recon, rec_gt)

            # --- Pixel-averaging upsample of the render (256 -> 512), baseline next to URNet -- disabled ---
            # t0 = time.time()
            # up_avg = avg_upsample(rendering)
            # torch.cuda.synchronize()
            # avg_time += time.time() - t0
            # save_pair(avg, fname, up_avg, rec_gt)

            if enhancer is not None:
                # --- Our pipeline: decoder enhancement + our RNN (256 -> 512) ---
                t0 = time.time()
                rnn_recon = enhance_rnn(enhancer, rendering)
                torch.cuda.synchronize()
                enh_rnn_time += time.time() - t0
                save_pair(enh_rnn, fname, rnn_recon, rec_gt)

    n = len(views)
    def report(label, t):
        fps = n / t if t > 0 else 0
        print(f"[{name}] {label}: {n} frames in {t:.2f} s ({fps:.2f} FPS)")
    report("Render", render_time)
    # if enhancer is not None:   # enhancer-only, disabled
    #     report("Render + enhance", render_time + enhance_time)
    if do_reconstruct:
        report("Render + reconstruct", render_time + sr_time)
        # report("Render + pixel-avg upsample", render_time + avg_time)
    if enhancer is not None and do_reconstruct:
        report("Render + ours enhancer + ours RNN", render_time + enh_rnn_time)


def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, args):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, optimizer_type="default")
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        enhancer = None
        if args.reconstruct and not args.reconstruct_gt_images:
            raise ValueError("--reconstruct needs --reconstruct_gt_images (a folder of real 512x512 GT images)")
        
        if args.enhance_ckpt:
            enhancer = load_enhancer(args.enhance_ckpt, mean_value=args.enhance_mean_value)
            print(f"Loaded enhancement model from {args.enhance_ckpt}")
        sr_model = None
        if args.reconstruct:
            sr_model = load_urnet(args.sr_ckpt)
            print(f"Loaded URNet x2 super-resolution (256->512) from {args.sr_ckpt}")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, args, enhancer, sr_model)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, args, enhancer, sr_model)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--mult", type=float, default=0.5)
    parser.add_argument("--enhance_ckpt", type=str, default="",
                        help="IMNet_end2end_3 checkpoint, e.g. im_mask/models/end2end_2loss_mean_value_0.1_83_epoches.pt")
    parser.add_argument("--enhance_mean_value", type=float, default=0.1)
    parser.add_argument("--reconstruct", action="store_true",
                        help="run URNet x2 (256x256 -> 512x512) on the render, save to ours_<iter>_urnet/; "
                             "with --enhance_ckpt also run ours decoder + RNN (256 -> 512), save to ours_<iter>_enhanced_rnn/")
    parser.add_argument("--sr_ckpt", type=str, default=URNET_X2_CKPT,
                        help="URNet x2 checkpoint (submodules/URNet/pre_trained/urn_x2.pt)")
    parser.add_argument("--reconstruct_gt_images", type=str, default="",
                        help="512x512 GT folder for the reconstructed output (relative to <source> or absolute, "
                             "same filenames), e.g. images_512x512")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args)