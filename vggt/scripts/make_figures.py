"""Figures run: every picture we can make from VGGT inference alone (paper Fig. 1/3/4, 5-top, 7 + extras).

One model load, then each figure is made independently: if one fails, the others still get made, and the
error is written to figures_report.json.

Outputs (in --out):
  fig01_inputs.png              input images
  fig02_reconstruction.png      colored point cloud + camera frustums, 3 viewpoints   (like paper Fig. 1/4)
  fig03_orbit.gif               360° orbit of the reconstruction
  fig04_depth_confidence.png    per frame: RGB | depth | depth confidence
  fig05_head_vs_depthcam.png    point-map head vs. depth+camera, + per-pixel disagreement (paper Sec. 4.3)
  fig06_confidence_filter.png   same cloud keeping 100% / 50% / 20% most confident points
  fig07_single_view.png         one image only: input | depth | 3D                    (like paper Fig. 3/7)
  fig08_tracks.png              tracking head: query points followed across frames    (like paper Fig. 5 top)
  points_head.ply, points_depth_cam.ply, summary.json, figures_report.json

Usage (Colab):
  python vggt/scripts/make_figures.py --images <dir> [--single-image <file>] --out vggt/results/phase1_figures
"""
import argparse
import os
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import animation  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from utils import env_info, pick_dtype, save_json, write_ply  # noqa: E402
from first_inference import list_images, filter_points  # noqa: E402

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402

DPI = 130


# ----------------------------------------------------------------------------------------- inference
def run_vggt(model, paths, dtype, query_points=None):
    images = load_and_preprocess_images(paths).to("cuda")  # (S,3,H,W) in [0,1]
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        if query_points is not None:
            pred = model(images, query_points=query_points[None].to("cuda"))
        else:
            pred = model(images)
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    out = {
        "images": images.permute(0, 2, 3, 1).float().cpu().numpy(),                 # (S,H,W,3)
        "extr": extr.squeeze(0).float().cpu().numpy(),                              # (S,3,4)
        "intr": intr.squeeze(0).float().cpu().numpy(),                              # (S,3,3)
        "depth": pred["depth"].squeeze(0).float().cpu().numpy(),                    # (S,H,W,1)
        "depth_conf": pred["depth_conf"].squeeze(0).float().cpu().numpy(),          # (S,H,W)
        "wpts": pred["world_points"].squeeze(0).float().cpu().numpy(),              # (S,H,W,3)
        "wpts_conf": pred["world_points_conf"].squeeze(0).float().cpu().numpy(),    # (S,H,W)
    }
    out["pts_dc"] = unproject_depth_map_to_point_map(out["depth"], out["extr"], out["intr"])
    for k in ("track", "vis", "conf"):
        if k in pred:
            out[k] = pred[k].squeeze(0).float().cpu().numpy()
    return out


# ----------------------------------------------------------------------------------------- 3D drawing
def to_plot(p):
    """OpenCV camera coords (x right, y down, z forward) -> plot coords (x, z, -y) so 'up' is up."""
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def frustum_lines(extr, intr, hw, size):
    """Return line segments (in world coords) for each camera frustum."""
    h, w = hw
    segs = []
    for E, K in zip(extr, intr):
        R, t = E[:, :3], E[:, 3]
        C = -R.T @ t
        corners_px = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64)
        rays = (np.linalg.inv(K) @ corners_px.T).T * size
        corners = (R.T @ (rays - t).T).T
        for c in corners:
            segs.append((C, c))
        for i in range(4):
            segs.append((corners[i], corners[(i + 1) % 4]))
    return segs


def subsample(pts, cols, n, seed=0):
    if len(pts) <= n:
        return pts, cols
    idx = np.random.default_rng(seed).choice(len(pts), n, replace=False)
    return pts[idx], cols[idx]


def draw_cloud(ax, pts, cols, segs=None, elev=20, azim=-60, title=None, s=0.4):
    P = to_plot(pts)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=cols, s=s, linewidths=0, depthshade=False)
    if segs:
        for a, b in segs:
            A, B = to_plot(np.array(a)), to_plot(np.array(b))
            ax.plot([A[0], B[0]], [A[1], B[1]], [A[2], B[2]], color="red", lw=0.8)
    lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
    center, rng = (lo + hi) / 2, (hi - lo).max() / 2 * 1.1
    ax.set_xlim(center[0] - rng, center[0] + rng)
    ax.set_ylim(center[1] - rng, center[1] + rng)
    ax.set_zlim(center[2] - rng, center[2] + rng)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)


def scene_cloud(r, keep_ratio=0.5, n=60000, source="dc"):
    pts, conf = (r["pts_dc"], r["depth_conf"]) if source == "dc" else (r["wpts"], r["wpts_conf"])
    p, c = filter_points(pts, conf, r["images"], keep_ratio)
    return subsample(p, c, n)


def frustum_size(r):
    return 0.07 * float(np.median(r["depth"]))


# ----------------------------------------------------------------------------------------- figures
def fig_inputs(r, out):
    imgs = r["images"]
    n = len(imgs)
    cols = min(n, 6)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 1.9 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(imgs[i])
            ax.set_title(f"frame {i}" + (" (reference)" if i == 0 else ""), fontsize=7)
    fig.suptitle(f"Input: {n} images", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/fig01_inputs.png", dpi=DPI)
    plt.close(fig)


def fig_reconstruction(r, out):
    p, c = scene_cloud(r)
    segs = frustum_lines(r["extr"], r["intr"], r["images"].shape[1:3], frustum_size(r))
    fig = plt.figure(figsize=(15, 5))
    for i, (el, az, name) in enumerate([(15, -70, "oblique"), (85, -90, "top-down"), (0, -90, "front")]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        draw_cloud(ax, p, c, segs, el, az, title=name)
    fig.suptitle("VGGT reconstruction (depth + camera heads, 50% most confident points); red = predicted cameras",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/fig02_reconstruction.png", dpi=DPI)
    plt.close(fig)


def fig_orbit(r, out, n_frames=36):
    p, c = scene_cloud(r, n=30000)
    segs = frustum_lines(r["extr"], r["intr"], r["images"].shape[1:3], frustum_size(r))
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")
    draw_cloud(ax, p, c, segs, 20, -90)

    def update(k):
        ax.view_init(elev=20, azim=-90 + 360 * k / n_frames)
        return []

    anim = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(f"{out}/fig03_orbit.gif", writer=animation.PillowWriter(fps=12), dpi=90)
    plt.close(fig)


def fig_depth_conf(r, out, max_frames=6):
    S = len(r["images"])
    idx = np.linspace(0, S - 1, min(S, max_frames)).round().astype(int)
    fig, axes = plt.subplots(len(idx), 3, figsize=(9, 2.4 * len(idx)), squeeze=False)
    for row, i in enumerate(idx):
        d = r["depth"][i, ..., 0]
        cf = r["depth_conf"][i]
        axes[row, 0].imshow(r["images"][i])
        im1 = axes[row, 1].imshow(d, cmap="turbo", vmin=np.percentile(d, 2), vmax=np.percentile(d, 98))
        im2 = axes[row, 2].imshow(np.log(cf), cmap="viridis")
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046)
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046)
        for a in axes[row]:
            a.axis("off")
        axes[row, 0].set_title(f"frame {i}", fontsize=8)
    axes[0, 1].set_title("depth (normalized scale, not meters)", fontsize=8)
    axes[0, 2].set_title("log depth confidence", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/fig04_depth_confidence.png", dpi=DPI)
    plt.close(fig)


def fig_head_vs_dc(r, out):
    segs = frustum_lines(r["extr"], r["intr"], r["images"].shape[1:3], frustum_size(r))
    diff = np.linalg.norm(r["wpts"] - r["pts_dc"], axis=-1)               # (S,H,W)
    rel = diff / np.median(np.linalg.norm(r["pts_dc"].reshape(-1, 3), axis=1))
    fig = plt.figure(figsize=(14, 8))
    for i, (src, name) in enumerate([("head", "point-map head"), ("dc", "depth + camera heads")]):
        p, c = scene_cloud(r, source=src)
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        draw_cloud(ax, p, c, segs, 15, -70, title=name)
    ax = fig.add_subplot(2, 3, 3)
    ax.hist(np.clip(rel.ravel(), 0, 0.2), bins=80, color="C0")
    ax.set_title(f"disagreement / scene size (median {np.median(rel):.3f})", fontsize=9)
    S = len(r["images"])
    for j, i in enumerate(np.linspace(0, S - 1, 3).round().astype(int)):
        ax = fig.add_subplot(2, 3, 4 + j)
        im = ax.imshow(rel[i], cmap="magma", vmin=0, vmax=np.percentile(rel, 98))
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"frame {i}: where the two disagree", fontsize=8)
        ax.axis("off")
    fig.suptitle("Point-map head vs. depth + camera (paper Table 3: depth + camera is more accurate)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/fig05_head_vs_depthcam.png", dpi=DPI)
    plt.close(fig)
    return float(np.median(rel))


def fig_conf_filter(r, out):
    segs = frustum_lines(r["extr"], r["intr"], r["images"].shape[1:3], frustum_size(r))
    fig = plt.figure(figsize=(15, 5))
    for i, k in enumerate([1.0, 0.5, 0.2]):
        p, c = scene_cloud(r, keep_ratio=k)
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        draw_cloud(ax, p, c, segs, 15, -70, title=f"keep {int(k * 100)}% most confident")
    fig.suptitle("Effect of the predicted confidence (aleatoric uncertainty) on the point cloud", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/fig06_confidence_filter.png", dpi=DPI)
    plt.close(fig)


def fig_single_view(model, path, dtype, out):
    r = run_vggt(model, [path], dtype)
    p, c = scene_cloud(r, keep_ratio=0.7)
    fig = plt.figure(figsize=(14, 4.5))
    ax = fig.add_subplot(1, 4, 1)
    ax.imshow(r["images"][0]); ax.set_title("single input image", fontsize=9); ax.axis("off")
    ax = fig.add_subplot(1, 4, 2)
    d = r["depth"][0, ..., 0]
    ax.imshow(d, cmap="turbo", vmin=np.percentile(d, 2), vmax=np.percentile(d, 98))
    ax.set_title("predicted depth", fontsize=9); ax.axis("off")
    for j, (el, az) in enumerate([(10, -60), (10, -120)]):
        ax = fig.add_subplot(1, 4, 3 + j, projection="3d")
        draw_cloud(ax, p, c, None, el, az, title="3D from one image", s=0.6)
    fig.suptitle("Single-view reconstruction (not trained for it; paper Fig. 3 / Fig. 7)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/fig07_single_view.png", dpi=DPI)
    plt.close(fig)


def pick_query_points(r, n=48, seed=0):
    """Grid points on frame 0 with high depth confidence (pixel coords x,y)."""
    conf = r["depth_conf"][0]
    H, W = conf.shape
    ys, xs = np.mgrid[16:H - 16:12, 16:W - 16:12]
    cand = np.stack([xs.ravel(), ys.ravel()], 1)
    score = conf[cand[:, 1], cand[:, 0]]
    cand = cand[score >= np.quantile(score, 0.5)]
    idx = np.random.default_rng(seed).choice(len(cand), min(n, len(cand)), replace=False)
    return torch.tensor(cand[idx], dtype=torch.float32)


def fig_tracks(model, paths, r0, dtype, out, max_frames=8, vis_thr=0.5):
    q = pick_query_points(r0)
    r = run_vggt(model, paths, dtype, query_points=q)
    if "track" not in r:
        raise RuntimeError("model output has no 'track' key; check the VGGT tracking API")
    track, vis = r["track"], r["vis"]  # (S,N,2), (S,N)
    S, N = vis.shape
    colors = plt.cm.hsv(np.linspace(0, 1, N, endpoint=False))
    idx = np.linspace(0, S - 1, min(S, max_frames)).round().astype(int)
    cols = 4
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, idx):
        ax.imshow(r["images"][i])
        m = vis[i] > vis_thr
        ax.scatter(track[i, m, 0], track[i, m, 1], c=colors[m], s=10, edgecolors="white", linewidths=0.3)
        ax.set_title(f"frame {i}: {m.sum()}/{N} visible" + (" (queries)" if i == 0 else ""), fontsize=8)
    fig.suptitle("Tracking head: same color = same 3D point across unordered frames (paper Fig. 5, top)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/fig08_tracks.png", dpi=DPI)
    plt.close(fig)
    return float((vis > vis_thr).mean())


# ----------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--single-image", default=None, help="image for the single-view figure (default: frame 0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dtype = pick_dtype()
    t0 = time.time()
    model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()
    paths = list_images(args.images, args.max_images)
    r = run_vggt(model, paths, dtype)
    report = {"inference_s": round(time.time() - t0, 1), "n_images": len(paths), "figures": {}}

    # 3D files
    p1, c1 = filter_points(r["wpts"], r["wpts_conf"], r["images"], 0.5)
    p2, c2 = filter_points(r["pts_dc"], r["depth_conf"], r["images"], 0.5)
    write_ply(f"{args.out}/points_head.ply", p1, c1)
    write_ply(f"{args.out}/points_depth_cam.ply", p2, c2)

    jobs = [
        ("fig01_inputs", lambda: fig_inputs(r, args.out)),
        ("fig02_reconstruction", lambda: fig_reconstruction(r, args.out)),
        ("fig03_orbit", lambda: fig_orbit(r, args.out)),
        ("fig04_depth_confidence", lambda: fig_depth_conf(r, args.out)),
        ("fig05_head_vs_depthcam", lambda: fig_head_vs_dc(r, args.out)),
        ("fig06_confidence_filter", lambda: fig_conf_filter(r, args.out)),
        ("fig07_single_view", lambda: fig_single_view(model, args.single_image or paths[0], dtype, args.out)),
        ("fig08_tracks", lambda: fig_tracks(model, paths, r, dtype, args.out)),
    ]
    for name, fn in jobs:
        ts = time.time()
        try:
            val = fn()
            report["figures"][name] = {"status": "ok", "seconds": round(time.time() - ts, 1)}
            if val is not None:
                report["figures"][name]["value"] = val
            print(f"[ok]   {name}  ({time.time() - ts:.1f}s)", flush=True)
        except Exception as e:  # keep going: one broken figure must not cost us the others
            report["figures"][name] = {"status": "error", "error": repr(e), "traceback": traceback.format_exc()}
            print(f"[FAIL] {name}: {e!r}", flush=True)
            plt.close("all")

    report["summary"] = {
        "first_camera_extrinsic_is_identity": bool(np.allclose(r["extr"][0], np.eye(4)[:3], atol=1e-3)),
        "focal_px_mean": float(r["intr"][:, 0, 0].mean()),
        "median_depth_normalized_units": float(np.median(r["depth"])),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "dtype": str(dtype),
        "images": [os.path.basename(p) for p in paths],
        "single_image": os.path.basename(args.single_image or paths[0]),
    }
    report["env"] = env_info()
    save_json(report, f"{args.out}/figures_report.json")
    ok = sum(v["status"] == "ok" for v in report["figures"].values())
    print(f"\n{ok}/{len(jobs)} figures made -> {args.out}")


if __name__ == "__main__":
    main()
