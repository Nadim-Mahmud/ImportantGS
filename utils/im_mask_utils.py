import os
import sys
import importlib.util
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")  # save plots to file, no display needed
import matplotlib.pyplot as plt

from gaussian_renderer import render_fastgs
from utils.fast_utils import compute_photometric_loss, compute_gaussian_score_fastgs


IM_RES = 256  # IMNet_end2end_3 was trained on 256x256 inputs (pattern is 256x256)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_cached = {}


def load_im_model(ckpt_path, mean_value=0.1, min_value=0.0, seed=42):
    """Load IMNet_end2end_3 from im_mask/models.py with the checkpoint's weights.
    The sampling pattern is not stored in the checkpoint; it is regenerated exactly as in
    training (torch.manual_seed(42); torch.rand(256, 256)) using a private generator,
    so the global RNG state is untouched."""
    spec = importlib.util.spec_from_file_location("im_mask_models", os.path.join(_REPO_ROOT, "im_mask", "models.py"))
    im_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(im_models)

    g = torch.Generator().manual_seed(seed)
    pattern = torch.rand(IM_RES, IM_RES, generator=g).reshape(1, 1, IM_RES, IM_RES).cuda()

    model = im_models.IMNet_end2end_3(pattern, mean_value, min_value)
    model.load_state_dict(torch.load(ckpt_path, map_location="cuda"))
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def get_im_model(ckpt_path):
    """Load once and cache (used from the training loop)."""
    if ckpt_path not in _cached:
        _cached[ckpt_path] = load_im_model(ckpt_path)
    return _cached[ckpt_path]


def _to_model_input(image):
    """3xHxW in [0, 1] -> 1x3x256x256 in [-1, 1] (training used Normalize(0.5, 0.5))."""
    x = image.unsqueeze(0).clamp(0, 1)
    x = F.interpolate(x, size=(IM_RES, IM_RES), mode="bilinear", align_corners=False, antialias=True)
    return x * 2.0 - 1.0


RECON_RES = 512  # 2x super-resolution of the 256x256 enhanced image

URNET_SRC = os.path.join(_REPO_ROOT, "submodules", "URNet", "src")
URNET_X2_CKPT = os.path.join(_REPO_ROOT, "submodules", "URNet", "pre_trained", "urn_x2.pt")
URNET_RGB_RANGE = 255  # URNet (EDSR code base) works on [0, 255] RGB


def load_urnet(ckpt_path=URNET_X2_CKPT, scale=2, n_feats=64):
    """Pretrained URNet (submodules/URNet) for 256 -> 512 super-resolution.
    Built like URNet's main.py --model urn --scale 2 (n_feats 64, rgb_range 255, n_colors 3)."""
    if URNET_SRC not in sys.path:
        sys.path.insert(0, URNET_SRC)
    from model.urn import URN  # submodules/URNet/src/model/urn.py

    args = SimpleNamespace(n_feats=n_feats, scale=[scale], test_only=True,
                           rgb_range=URNET_RGB_RANGE, n_colors=3)
    model = URN(args)
    # strict nn.Module loading (URN.load_state_dict silently skips mismatched tail layers)
    torch.nn.Module.load_state_dict(model, torch.load(ckpt_path, map_location="cpu"), strict=True)
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def enhance(model, rendering, sr_model=None):
    """Decoder enhancement, then optional URNet super-resolution.
    rendering: 3xHxW in [0, 1].
    Returns enhanced 3x256x256 in [0, 1]; with sr_model returns (enhanced, recon 3x512x512 in [0, 1])."""
    inputs = _to_model_input(rendering)

    # Decode the pr into pr_full
    pr_full = model.decoder(inputs)  # bx3x256x256
    enhanced = ((pr_full[0] + 1.0) * 0.5).clamp(0, 1)
    if sr_model is None:
        return enhanced

    # --- Own trained super-resolution (IMNet_end2end_3.rnn), replaced by URNet below ---
    # batch_size = inputs.shape[0]
    # # upscale the image from bx3x256x256 to bx3x512x512, fill the new positions with -1
    # pr_upscale = torch.full((batch_size, 3, RECON_RES, RECON_RES), -1.0, device=inputs.device, dtype=inputs.dtype)
    # pr_upscale[:, :, ::2, ::2] = pr_full
    # # inference the RNN for final result
    # predict = model.rnn(pr_upscale)  # bx3x512x512
    # return enhanced, ((predict[0] + 1.0) * 0.5).clamp(0, 1)

    return enhanced, super_resolve(sr_model, enhanced)


@torch.no_grad()
def enhance_rnn(model, rendering):
    """Our full pipeline: decoder enhancement (256 -> 256), then our RNN (256 -> 512).
    Same as the end of IMNet_end2end_3.forward: the decoder output goes on the even pixels
    of a 512x512 image, the other pixels are -1, and the RNN fills them in.
    rendering: 3xHxW in [0, 1] -> 3x512x512 in [0, 1]."""
    inputs = _to_model_input(rendering)
    pr_full = model.decoder(inputs)                                   # 1x3x256x256, in [-1, 1]

    pr_upscale = torch.full((1, 3, RECON_RES, RECON_RES), -1.0, device=inputs.device, dtype=inputs.dtype)
    pr_upscale[:, :, ::2, ::2] = pr_full
    predict = model.rnn(pr_upscale)                                   # 1x3x512x512, in [-1, 1]
    return ((predict[0] + 1.0) * 0.5).clamp(0, 1)


@torch.no_grad()
def avg_upsample(image):
    """Plain 2x upsampling by pixel averaging: 3xHxW -> 3x2Hx2W, no learning.
    Each original pixel keeps its value at the even position [2i, 2j] (same layout as the RNN's ::2 grid);
    the new pixels are the average of their original neighbours:
      [2i,   2j+1] = (p[i,j] + p[i,j+1]) / 2                          (between two in a row)
      [2i+1, 2j  ] = (p[i,j] + p[i+1,j]) / 2                          (between two in a column)
      [2i+1, 2j+1] = (p[i,j] + p[i,j+1] + p[i+1,j] + p[i+1,j+1]) / 4  (centre of four)
    The last row/column repeats the edge pixel (no neighbour beyond the border)."""
    x = image.unsqueeze(0)
    p = F.pad(x, (0, 1, 0, 1), mode="replicate")
    a, r = p[..., :-1, :-1], p[..., :-1, 1:]   # pixel, right neighbour
    d, dr = p[..., 1:, :-1], p[..., 1:, 1:]    # below, below-right
    _, C, H, W = x.shape
    out = x.new_empty(1, C, 2 * H, 2 * W)
    out[..., 0::2, 0::2] = a
    out[..., 0::2, 1::2] = (a + r) * 0.5
    out[..., 1::2, 0::2] = (a + d) * 0.5
    out[..., 1::2, 1::2] = (a + r + d + dr) * 0.25
    return out[0].clamp(0, 1)


@torch.no_grad()
def super_resolve(sr_model, image):
    """URNet x2: 3xHxW in [0, 1] -> 3x2Hx2W in [0, 1] (URNet works on [0, 255])."""
    sr = sr_model(image.unsqueeze(0).clamp(0, 1) * URNET_RGB_RANGE)
    return (sr[0] / URNET_RGB_RANGE).clamp(0, 1)


@torch.no_grad()
def compute_im_mask(model, image):
    """Binary sampling mask from the model's encoder, at the image's resolution.
    Same steps as IMNet_end2end_3.forward up to im_rs = sigmoid((im_norm - pattern) * 50);
    thresholding im_rs at 0.5 is equivalent to im_norm > pattern.
    image: 3xHxW in [0, 1] -> HxW int32 (1 = selected pixel)."""
    
    if not isinstance(model, torch.nn.Module):
        raise ValueError("model must be a torch.nn.Module (IMNet_end2end_3)")
    
    im = model.encoder(_to_model_input(image)).clamp(min=0.0)            # 1x1x256x256
    m = im.mean(dim=[2, 3], keepdim=True).clamp(min=1e-7)
    im_norm = model.min_value + im * ((model.mean_value - model.min_value) / m)
    mask = (im_norm > model.pattern).float()                              # 1x1x256x256

    H, W = image.shape[-2:]
    mask = F.interpolate(mask, size=(H, W), mode="nearest")

    return mask[0, 0].int()



# ---------------------------------------------------------------------------
# Importance-mask versions of the FastGS scoring / pruning (utils/fast_utils.py stays original).
# ---------------------------------------------------------------------------




def save_im_mask_histogram(masked, prune_idx, out_path, file_name="im_mask_histogram.png", what="masked"):
    """Plot every Gaussian's pixel count, sorted from smallest to largest.
    The pruned Gaussians (the lowest counts) are drawn red, the kept ones blue."""
    counts = masked.float().cpu().sort().values.numpy()   # smallest count first
    n = len(counts)
    n_pruned = len(prune_idx)                              # pruned = the n_pruned smallest counts
    x = range(n)
    y = counts + 1   # +1 so zero counts still show up on the log axis

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(x[:n_pruned], y[:n_pruned], color="tab:red", label=f"Pruned GS ({n_pruned})")
    ax.fill_between(x[n_pruned:], y[n_pruned:], color="tab:blue", label=f"Kept GS ({n - n_pruned})")

    ax.set_yscale("log")
    ax.set_xlim(0, n)
    ax.set_xlabel(f"Gaussian, sorted by Importance {what}-pixel count")
    ax.set_ylabel(f"{what} Pixels touched (log)")
    ax.set_title(f"Pixel count per Gaussian: {n} Gaussians, {n_pruned} pruned ({n_pruned / n:.0%})")
    ax.legend(loc="upper left")
    fig.tight_layout()

    os.makedirs(out_path, exist_ok=True)
    save_path = os.path.join(out_path, file_name)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"saved histogram to {save_path}")


def compute_all_important_masks(total, n_pruned, out_path):

    prune_idx = torch.argsort(total)[:n_pruned]   # lowest masked-pixel count first
    save_im_mask_histogram(total, prune_idx, out_path, file_name="im_mask_histogram_all_important.png", what="total")

def save_importance_and_non_importance_masks(masked, total, n_pruned, out_path,
                                            file_name="im_mask_histogram_importance_vs_all.png"):
    """Compare the two pruning criteria on one plot.
    Orange = total pixels each Gaussian touches, blue = masked (important) pixels it touches.
    Each curve is sorted on its own, and both prune the n_pruned smallest values."""
    masked = masked.float().cpu()
    total = total.float().cpu()
    n = len(masked)

    masked_sorted, masked_order = masked.sort()   # smallest count first
    total_sorted, total_order = total.sort()

    # how many Gaussians both criteria agree to prune
    pruned_by_masked = set(masked_order[:n_pruned].tolist())
    pruned_by_total = set(total_order[:n_pruned].tolist())
    n_both = len(pruned_by_masked & pruned_by_total)
    print(f"[im_init_prune] pruned by masked: {len(pruned_by_masked)}, pruned by total: {len(pruned_by_total)}, "
          f"pruned by both: {n_both} ({n_both / n_pruned:.1%} overlap), "
          f"only masked: {len(pruned_by_masked - pruned_by_total)}, only total: {len(pruned_by_total - pruned_by_masked)}")

    x = range(n)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axvspan(0, n_pruned, color="0.85", label=f"Pruned gaussians ({n_pruned})")
    # +1 so zero counts still show up on the log axis
    ax.plot(x, total_sorted.numpy() + 1, color="tab:orange",
            label=f"All important pixels, cutoff pixel count {total_sorted[n_pruned - 1]:.0f}")
    ax.plot(x, masked_sorted.numpy() + 1, color="tab:blue",
            label=f"Importance masked pixels, cutoff pixel count {masked_sorted[n_pruned - 1]:.0f}")
    ax.axvline(n_pruned, color="black", linestyle="--")

    ax.set_yscale("log")
    ax.set_xlim(0, n)
    ax.set_xlabel("Gaussian, sorted by its pixel touch count")
    ax.set_ylabel("Pixels touched (log)")
    ax.set_title(f"Importance vs all-one mask based gaussian counts\n" + 
        f"Importance masked vs all pixels: Total {n} Gaussians, {n_pruned} pruned ({n_pruned / n:.0%})")
    ax.legend(loc="upper left")
    fig.tight_layout()

    os.makedirs(out_path, exist_ok=True)
    save_path = os.path.join(out_path, file_name)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"saved comparison plot to {save_path}")



def compute_gaussian_score_im_mask(camlist, gaussians, pipe, bg, args, DENSIFY=False):
    """Same as fast_utils.compute_gaussian_score_fastgs, except the per-view metric_map is the
    im_mask encoder's sampling mask (computed on the render) instead of the thresholded L1 error."""
    model = get_im_model(args.im_mask_ckpt)
    full_metric_counts = None
    full_metric_score = None

    for my_viewpoint_cam in camlist:
        render_image = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult)["render"]
        photometric_loss = compute_photometric_loss(my_viewpoint_cam, render_image)

        metric_map = compute_im_mask(model, render_image)
        render_pkg = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult, get_flag=True, metric_map=metric_map)
        accum_loss_counts = render_pkg["accum_metric_counts"]

        if DENSIFY:
            if full_metric_counts is None:
                full_metric_counts = accum_loss_counts.clone()
            else:
                full_metric_counts += accum_loss_counts

        if full_metric_score is None:
            full_metric_score = photometric_loss * accum_loss_counts.clone()
        else:
            full_metric_score += photometric_loss * accum_loss_counts

    pruning_score = (full_metric_score - torch.min(full_metric_score)) / (torch.max(full_metric_score) - torch.min(full_metric_score))

    if DENSIFY:
        importance_score = torch.div(full_metric_counts, len(camlist), rounding_mode='floor')
    else:
        importance_score = None
    return importance_score, pruning_score


def compute_gaussian_score(camlist, gaussians, pipe, bg, args, DENSIFY=False):
    """Dispatch: im_mask scoring if --im_mask_ckpt is set, otherwise the original FastGS scoring."""
    if getattr(args, "im_mask_ckpt", ""):
        return compute_gaussian_score_im_mask(camlist, gaussians, pipe, bg, args, DENSIFY)
    return compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, args, DENSIFY)


@torch.no_grad()
def initial_im_mask_prune(train_cams, gaussians, pipe, bg, args, out_dir="."):
    """One-time pruning of the initial Gaussians using the im_mask importance mask.

    For every training view the mask is computed from the ground-truth image (renders of the
    initial SfM point cloud are too poor to be meaningful). Each view is rendered twice:
      - with the im_mask as metric_map  -> masked pixels each Gaussian contributes to
      - with an all-ones metric_map     -> all pixels each Gaussian contributes to
    Summed over views, ratio = masked / total is the fraction of a Gaussian's footprint that
    lies on important pixels. Gaussians with the lowest count are pruned: either keep
    args.im_init_keep_count of them (if > 0), or prune the args.im_init_prune_percent fraction (Gaussians not visible in any training view have ratio 0, so they go first).

    A plain "hit at least once" test does not work: the mask keeps ~0.1% scattered pixels
    even on background, so over ~1000 views every Gaussian gets hit.

    Returns the number of pruned Gaussians.
    """
    model = get_im_model(args.im_init_prune_ckpt or args.im_mask_ckpt)
    n = gaussians.get_xyz.shape[0]
    masked = torch.zeros(n, dtype=torch.int64, device="cuda")   # integer pixel counts
    total = torch.zeros(n, dtype=torch.int64, device="cuda")
    ones_map = None

    for cam in tqdm(train_cams, desc="Computing initial IM masks"):
        metric_map = compute_im_mask(model, cam.original_image.cuda()).contiguous()

        #tmp all important
        # metric_map = torch.ones_like(metric_map)

        if ones_map is None or ones_map.shape != metric_map.shape:
            ones_map = torch.ones_like(metric_map)
        masked += render_fastgs(cam, gaussians, pipe, bg, args.mult, get_flag=True, metric_map=metric_map)["accum_metric_counts"].long()
        total += render_fastgs(cam, gaussians, pipe, bg, args.mult, get_flag=True, metric_map=ones_map)["accum_metric_counts"].long()

    if args.im_init_keep_count > 0:
        # keep a fixed number of Gaussians; im_init_prune_percent is ignored
        n_keep = min(args.im_init_keep_count, n)
        n_pruned = n - n_keep
    else:
        percent = min(max(float(args.im_init_prune_percent), 0.0), 1.0)
        n_pruned = int(n * percent)

    if n_pruned == 0:
        print(f"[im_init_prune] nothing to prune ({n} Gaussians)")
        return 0

    prune_idx = torch.argsort(masked)[:n_pruned]   # lowest masked-ratio first
    prune_mask = torch.zeros(n, dtype=torch.bool, device="cuda")
    prune_mask[prune_idx] = True
    print(f"[im_init_prune] pruning {n_pruned} of {n} Gaussians, keeping {n - n_pruned}")
    gaussians.prune_points(prune_mask)

    save_im_mask_histogram(masked, prune_idx, out_dir)
    compute_all_important_masks(total, n_pruned, out_dir)
    save_importance_and_non_importance_masks(masked, total, n_pruned, out_dir)
    

    torch.cuda.empty_cache()

    return n_pruned
