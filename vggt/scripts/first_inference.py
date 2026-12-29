"""Phase 1: first VGGT inference on a folder of images.

Saves two point clouds so we can compare them (paper Sec. 4.3 / Table 3 finding):
  * points_head.ply        -> from the point-map head (world_points)
  * points_depth_cam.ply   -> depth head unprojected with the camera head
plus summary.json with output shapes, timing and environment.

Usage (Colab):
  python vggt/scripts/first_inference.py --images /content/drive/MyDrive/3dsr/data/my_room \
      --out vggt/results/phase1_first_inference
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from utils import env_info, pick_dtype, save_json, write_ply  # noqa: E402

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402

IMG_EXT = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def list_images(folder, max_images):
    paths = sorted(p for ext in IMG_EXT for p in glob.glob(os.path.join(folder, ext)))
    if not paths:
        raise SystemExit(f"No images found in {folder}")
    if len(paths) > max_images:  # uniform subsample, deterministic
        idx = np.linspace(0, len(paths) - 1, max_images).round().astype(int)
        paths = [paths[i] for i in idx]
    return paths


def filter_points(points, conf, colors, keep_ratio):
    """Keep the most confident `keep_ratio` of finite points."""
    pts = points.reshape(-1, 3)
    c = conf.reshape(-1)
    col = colors.reshape(-1, 3)
    finite = np.isfinite(pts).all(1) & np.isfinite(c)
    thr = np.quantile(c[finite], 1.0 - keep_ratio)
    m = finite & (c >= thr)
    return pts[m], col[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", type=int, default=20)
    ap.add_argument("--keep-ratio", type=float, default=0.5, help="fraction of most-confident points kept")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device, dtype = "cuda", pick_dtype()
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()

    paths = list_images(args.images, args.max_images)
    images = load_and_preprocess_images(paths).to(device)  # (S,3,H,W) in [0,1]

    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        model(images)  # warm-up (cudnn autotune, kernel compile)
        torch.cuda.synchronize()
        t0 = time.time()
        pred = model(images)
        torch.cuda.synchronize()
    runtime = time.time() - t0

    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    extr = extr.squeeze(0).float().cpu().numpy()          # (S,3,4) world(=cam1) -> cam
    intr = intr.squeeze(0).float().cpu().numpy()          # (S,3,3)
    depth = pred["depth"].squeeze(0).float().cpu().numpy()            # (S,H,W,1)
    depth_conf = pred["depth_conf"].squeeze(0).float().cpu().numpy()  # (S,H,W)
    wpts = pred["world_points"].squeeze(0).float().cpu().numpy()      # (S,H,W,3)
    wpts_conf = pred["world_points_conf"].squeeze(0).float().cpu().numpy()
    colors = images.permute(0, 2, 3, 1).float().cpu().numpy()         # (S,H,W,3)

    pts_dc = unproject_depth_map_to_point_map(depth, extr, intr)      # (S,H,W,3)

    p1, c1 = filter_points(wpts, wpts_conf, colors, args.keep_ratio)
    p2, c2 = filter_points(pts_dc, depth_conf, colors, args.keep_ratio)
    write_ply(os.path.join(args.out, "points_head.ply"), p1, c1)
    write_ply(os.path.join(args.out, "points_depth_cam.ply"), p2, c2)

    # How different are the two reconstructions? (same pixels, same frame -> direct comparison)
    diff = np.linalg.norm(wpts - pts_dc, axis=-1)
    scene_scale = np.median(np.linalg.norm(pts_dc.reshape(-1, 3), axis=1))

    summary = {
        "n_images": len(paths),
        "image_tensor_shape": list(images.shape),
        "output_shapes": {k: list(v.shape) for k, v in pred.items() if hasattr(v, "shape")},
        "forward_time_s": round(runtime, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "dtype": str(dtype),
        "head_vs_depthcam_median_dist": float(np.median(diff)),
        "head_vs_depthcam_median_dist_relative": float(np.median(diff) / scene_scale),
        "first_camera_extrinsic_is_identity": bool(np.allclose(extr[0], np.eye(4)[:3], atol=1e-3)),
        "focal_px_mean": float(intr[:, 0, 0].mean()),
        "env": env_info(),
        "images": [os.path.basename(p) for p in paths],
    }
    save_json(summary, os.path.join(args.out, "summary.json"))
    print({k: v for k, v in summary.items() if k not in ("images", "env")})


if __name__ == "__main__":
    main()
