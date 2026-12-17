"""Copy a COLMAP sparse model, replacing its points with a voxel downsampled copy of them.

The points lie on a grid with spacing VOXEL_SIZE. Along each axis this keeps one grid point, then drops
the next SKIP, and so on (SKIP = 0 keeps everything). Kept points keep their original position and color;
nothing is averaged. The input is streamed in CHUNK_SIZE pieces, so it can be
larger than memory.

Produces (in <OUT>/sparse/0/):
    cameras.bin, images.bin   copied from SRC
    points3D.ply, points3D.bin   the downsampled points

Usage: edit the settings below, then run
    python voxel_downsample.py
or override them from the command line:
    python voxel_downsample.py --skip 2 --voxel-size 1.0 --src <sparse_original/0> --out <sparse/0>
"""
import argparse
import os
import shutil
import struct

import numpy as np
import vtk
from tqdm import tqdm
from vtk.util import numpy_support
import torch

from export_colmap import write_ply, write_points3d_bin

#  -----------------------------   change these settings   -----------------------------
dataset = "chameleon"  # key of TRANSFER_FUNCTIONS

WIDTH = 512
HEIGHT = 512
SKIP = 1  # grid points dropped between two kept ones along each axis (0 keeps all, 1 keeps every 2nd, ...)
# ------------------------------   end of settings   -----------------------------

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
SRC = os.path.join(BASE, "data", "chameleon/chameleon_512x512", "sparse_original", "0")
OUT = os.path.join(BASE, "data", "chameleon/chameleon_512x512", "sparse", "0")  # output directory for COLMAP-style dataset


# BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
# SRC = os.path.join(BASE, "data", f"{dataset}/{dataset}_{WIDTH}x{HEIGHT}", "sparse_original", "0")
# OUT = os.path.join(BASE, "data", f"{dataset}/{dataset}_{WIDTH}x{HEIGHT}", "sparse", "0")  # output directory for COLMAP-style dataset


VOXEL_SIZE = 1.0  # grid spacing of the points in world units; matches the volume scaling
CHUNK_SIZE = 10_000_000  # points read at a time; lower it if memory is still tight (~2-3 GB peak per 10M points)


RECORD = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("track", "<u8")])


def iter_points3d_bin(path, chunk_size=CHUNK_SIZE):
    """Yield (xyz, rgb) chunks of a points3D.bin without 2D observations (as export_colmap writes it)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        read = 0
        while read < n:
            points = np.fromfile(f, dtype=RECORD, count=min(chunk_size, n - read))
            assert len(points), f"{path} truncated after {read} of {n} points"
            assert not points["track"].any(), "only points without tracks supported"
            read += len(points)
            yield points["xyz"], points["rgb"]


def keep_nearest(keys, dist, xyz, rgb):
    """Of the rows with equal keys, keep only the one with the smallest dist."""
    order = np.lexsort((dist, keys))  # by key, then by distance
    sorted_keys = keys[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    idx = order[first]
    return keys[idx], dist[idx], xyz[idx], rgb[idx]


def voxel_downsample(path, voxel_size, skip):
    """Keep every (skip + 1)-th grid point along each axis, counted from the minimum corner; drop the rest.

    Each kept position lo + m * (skip + 1) * voxel_size is filled by the input point nearest to it, and only if
    that point is within voxel_size / 2 on every axis, so no off-stride point is kept to fill a gap.
    Nothing is averaged: every kept point has its original position and color.
    Reads the file twice (bounds, then selection) and never holds more than one chunk of input points.
    """
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]

    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    with tqdm(total=n, desc="bounds", unit="pt", unit_scale=True) as bar:
        for xyz, _ in iter_points3d_bin(path):
            lo, hi = np.minimum(lo, xyz.min(0)), np.maximum(hi, xyz.max(0))
            bar.update(len(xyz))
    print(f"{n} points, bounds min {lo}, max {hi}")

    cell = voxel_size * (skip + 1)
    origin = lo - cell * 0.5  # cell centers at lo + m * cell: the grid points to keep
    dims = np.floor((hi - origin) / cell).astype(np.int64) + 1
    assert np.prod(dims.astype(float)) < 2**63, "voxel grid too large for int64 keys"

    parts, pending, limit = [], 0, 4 * CHUNK_SIZE
    bar = tqdm(total=n, desc="voxelize", unit="pt", unit_scale=True)
    for xyz, rgb in iter_points3d_bin(path):
        ijk = np.floor((xyz - origin) / cell).astype(np.int64)
        offset = xyz - origin - (ijk + 0.5) * cell  # from the grid point to keep
        near = (np.abs(offset) < voxel_size * 0.5).all(1)  # on that grid point, not an intermediate one
        xyz, rgb, ijk, offset = xyz[near], rgb[near], ijk[near], offset[near]
        keys = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        dist = (offset ** 2).sum(1)
        parts.append(keep_nearest(keys, dist, xyz, rgb))
        pending += len(parts[-1][0])
        if pending > limit:  # merge partial results to bound memory
            parts = [keep_nearest(*(np.concatenate(a) for a in zip(*parts)))]
            pending = len(parts[0][0])
            limit = max(limit, 2 * pending)  # don't re-merge every chunk when there are many voxels
        bar.update(len(near))
        bar.set_postfix(voxels=pending)
    bar.close()

    _, _, xyz, rgb = keep_nearest(*(np.concatenate(a) for a in zip(*parts)))
    return xyz, rgb


@torch.no_grad()
def fixed_budgeted_select_seeds(path, N, voxel_size=VOXEL_SIZE, detail_frac=0.55, occ_thresh=0.02, generator=None):
    """Pick N Gaussian centers from a points3D.bin whose points lie on a grid (as export_colmap writes it).

    The points are put back on their grid (spacing voxel_size, origin at the minimum corner) as a volume
    V: (D, H, W) along (x, y, z), value = mean of the point's RGB / 255, 0 where there is no point.
    generator, if given, must be on the device used: CUDA when available, else CPU.
    Returns:
        xyz:       (N, 3) float64 jittered centers, world coords
        rgb:       (N, 3) uint8 color of the voxel each seed came from
        is_detail: (N,) bool, True = detail seed, False = coverage seed
    """
    # 0. Points -> volume V, normalized to [0, 1]
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    with tqdm(total=n, desc="bounds", unit="pt", unit_scale=True) as bar:
        for xyz, _ in iter_points3d_bin(path):
            lo, hi = np.minimum(lo, xyz.min(0)), np.maximum(hi, xyz.max(0))
            bar.update(len(xyz))
    dims = np.rint((hi - lo) / voxel_size).astype(np.int64) + 1
    print(f"{n} points, bounds min {lo}, max {hi}, grid {tuple(dims)}")

    rgb_vol = np.zeros((*dims, 3), dtype=np.uint8)
    with tqdm(total=n, desc="fill grid", unit="pt", unit_scale=True) as bar:
        for xyz, rgb in iter_points3d_bin(path):
            ijk = np.rint((xyz - lo) / voxel_size).astype(np.int64)
            rgb_vol[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = rgb
            bar.update(len(xyz))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V = torch.from_numpy(rgb_vol).to(dev).sum(-1, dtype=torch.float32).div_(3 * 255)
    D, H, W = V.shape

    # 1. Gradient magnitude
    gz, gy, gx = torch.gradient(V)
    grad_mag = torch.sqrt(gx**2 + gy**2 + gz**2)
    del gz, gy, gx

    # 2. Occupied voxels only
    occ = (V.flatten() > occ_thresh).nonzero()[:, 0]
    g = grad_mag.flatten()[occ]
    del V, grad_mag

    # 3. Split the budget and check it fits
    n_detail = round(N * detail_frac)
    n_cover = N - n_detail
    n_edges = int((g > 0).sum())
    if n_detail > n_edges or n_cover > len(occ):
        raise ValueError(
            f"N={N} is too large: need {n_detail} detail seeds (have {n_edges} voxels) "
            f"and {n_cover} coverage seeds (have {len(occ)} voxels)")

    # 4. Detail: probability proportional to gradient, no repeats (Gumbel top-k)
    u = torch.rand(len(g), device=dev, generator=generator)
    key = torch.log(g) - torch.log(-torch.log(u))
    detail = occ[key.topk(n_detail).indices]
    del u, key, g

    # 5. Coverage: uniform, no repeats
    cover = occ[torch.randperm(len(occ), device=dev, generator=generator)[:n_cover]]

    # 6. Flat index -> (x, y, z) voxel, then jitter by up to half a voxel
    idx = torch.cat([detail, cover])
    voxel = torch.stack([idx // (H * W), idx // W % H, idx % W], dim=-1)
    mu = voxel + torch.rand(N, 3, device=dev, generator=generator) - 0.5

    is_detail = torch.arange(N, device=dev) < n_detail

    # Back to our data: world coords and the voxel's color
    voxel = voxel.cpu().numpy()
    xyz = lo + mu.double().cpu().numpy() * voxel_size
    rgb = rgb_vol[voxel[:, 0], voxel[:, 1], voxel[:, 2]]
    return xyz, rgb, is_detail.cpu().numpy()


def to_polydata(xyz, rgb):
    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(xyz.astype(np.float32), deep=True))
    colors = numpy_support.numpy_to_vtk(rgb, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    colors.SetName("RGB")
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.GetPointData().SetScalars(colors)
    return poly


def parse_args():
    """Command-line options; each one defaults to the setting of the same name above."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip", type=int, default=SKIP,
                        help=f"grid points dropped between two kept ones along each axis (default {SKIP})")
    parser.add_argument("--voxel-size", type=float, default=VOXEL_SIZE,
                        help=f"grid spacing of the points in world units (default {VOXEL_SIZE})")
    parser.add_argument("--src", default=SRC, help=f"input sparse model folder (default {SRC})")
    parser.add_argument("--out", default=OUT, help=f"output sparse model folder (default {OUT})")
    args = parser.parse_args()
    if args.skip < 0:
        parser.error("--skip must be 0 or more")
    if args.voxel_size <= 0:
        parser.error("--voxel-size must be positive")
    return args


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"Reading {args.src}")
    xyz, rgb = voxel_downsample(os.path.join(args.src, "points3D.bin"), args.voxel_size, args.skip)
    final_count = len(xyz)
    print(f"  kept {len(xyz)} with grid spacing {args.voxel_size}, skipping {args.skip} between kept points")
    print(f"  bounds min {xyz.min(0)}, max {xyz.max(0)}")

    for name in ("cameras.bin", "images.bin"):
        shutil.copy2(os.path.join(args.src, name), os.path.join(args.out, name))
    write_ply(os.path.join(args.out, "points3D.ply"), to_polydata(xyz, rgb))
    write_points3d_bin(os.path.join(args.out, "points3D.bin"), xyz, rgb)

    print(f"Done -> {args.out}")

    return final_count


if __name__ == "__main__":
    main()
