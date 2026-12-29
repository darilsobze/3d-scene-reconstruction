"""Phase 3: reproduce VGGT Table 3 (point-map estimation on ETH3D high-res multi-view, training scenes).

Paper protocol (Sec. 4.3): per scene, 10 random frames; align the predicted point cloud to GT with Umeyama;
filter invalid points with the official masks; report Accuracy, Completeness, Overall (Chamfer), for
  * "Ours (Point)"      = point-map head            -> paper 0.901 / 0.518 / 0.709
  * "Ours (Depth+Cam)"  = depth head + camera head  -> paper 0.873 / 0.482 / 0.677

Our choices where the paper is silent (logged in the output):
  * all 13 training scenes; 3 seeds of 10 frames; metrics on every valid pixel (no confidence filtering);
  * GT = laser-scan depth maps unprojected with the undistorted COLMAP calibration, sampled at the
    prediction's pixel grid (nearest), invalid = non-finite or <= 0;
  * one Sim(3) Umeyama alignment per (scene, seed) using pixel correspondences pred <-> GT;
  * distances in meters (ETH3D is metric).

Before evaluating, each scene is sanity-checked: SfM points (points3D.txt) are projected into a few images
and compared to the GT depth maps, testing two hypotheses (z-depth vs. ray distance). The better one is used
and the check result is written to the report. If neither fits, the scene is flagged.

Usage (Colab):
  python vggt/scripts/eval_eth3d.py --root /content/eth3d --out vggt/results/phase3_eth3d
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from utils import env_info, pick_dtype, save_json  # noqa: E402
from geom import qvec_to_rotmat, umeyama, apply_sim3, acc_comp  # noqa: E402

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402

PAPER = {"point_head": (0.901, 0.518, 0.709), "depth_cam": (0.873, 0.482, 0.677)}


# ------------------------------------------------------------------------------------------- ETH3D IO
def read_colmap_text(calib_dir):
    cams = {}
    for line in open(os.path.join(calib_dir, "cameras.txt")):
        if line.startswith("#") or not line.strip():
            continue
        e = line.split()
        cid, model, W, H = int(e[0]), e[1], int(e[2]), int(e[3])
        p = list(map(float, e[4:]))
        if model == "PINHOLE":
            fx, fy, cx, cy = p
        elif model in ("SIMPLE_PINHOLE",):
            fx = fy = p[0]; cx, cy = p[1], p[2]
        else:
            raise ValueError(f"expected undistorted (PINHOLE) cameras, got {model}")
        cams[cid] = dict(W=W, H=H, K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))

    images = []
    lines = [l for l in open(os.path.join(calib_dir, "images.txt")) if not l.startswith("#")]
    for i in range(0, len(lines) - 1, 2):
        e = lines[i].split()
        if len(e) < 10:
            continue
        iid = int(e[0])
        q = np.array(list(map(float, e[1:5])))
        t = np.array(list(map(float, e[5:8])))
        images.append(dict(id=iid, R=qvec_to_rotmat(q), t=t, cam=cams[int(e[8])], name=e[9]))

    pts = {}
    p3d = os.path.join(calib_dir, "points3D.txt")
    if os.path.exists(p3d):
        for line in open(p3d):
            if line.startswith("#") or not line.strip():
                continue
            e = line.split()
            track = list(map(int, e[8:]))[0::2]
            pts[int(e[0])] = (np.array(list(map(float, e[1:4]))), set(track))
    return images, pts


def find_file(scene_dir, subdir_pattern, basename):
    hits = glob.glob(os.path.join(scene_dir, subdir_pattern, "**", basename), recursive=True)
    return hits[0] if hits else None


def load_scene(scene_dir):
    calib = glob.glob(os.path.join(scene_dir, "dslr_calibration_undistorted*"))
    if not calib:
        raise FileNotFoundError(f"no dslr_calibration_undistorted in {scene_dir}")
    images, pts = read_colmap_text(calib[0])
    out = []
    for im in images:
        base = os.path.basename(im["name"])
        img = find_file(scene_dir, "images", base)
        dep = find_file(scene_dir, "ground_truth_depth", base)
        if img and dep:
            out.append({**im, "img": img, "depth": dep})
    return out, pts


def read_depth(path, W, H):
    d = np.fromfile(path, dtype=np.float32)
    if d.size != W * H:
        raise ValueError(f"{path}: {d.size} values, expected {W}x{H}={W * H}")
    d = d.reshape(H, W)
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


# ------------------------------------------------------------------------------------------- sanity check
def check_depth_convention(views, pts, n_images=3):
    """Project SfM points observed by an image into it; compare with GT depth (z vs. ray distance)."""
    errs = {"z": [], "range": []}
    for v in views[:n_images]:
        K, R, t, W, H = v["cam"]["K"], v["R"], v["t"], v["cam"]["W"], v["cam"]["H"]
        D = read_depth(v["depth"], W, H)
        P = np.array([p for p, tr in pts.values() if v["id"] in tr])
        if len(P) == 0:
            continue
        Pc = P @ R.T + t
        Pc = Pc[Pc[:, 2] > 0]
        uv = (Pc @ K.T)[:, :2] / Pc[:, 2:3]
        u, vv = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        m = (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
        d_gt = D[vv[m], u[m]]
        ok = np.isfinite(d_gt)
        if ok.sum() < 20:
            continue
        z, rng = Pc[m][ok, 2], np.linalg.norm(Pc[m][ok], axis=1)
        errs["z"].append(np.median(np.abs(d_gt[ok] - z) / z))
        errs["range"].append(np.median(np.abs(d_gt[ok] - rng) / rng))
    if not errs["z"]:
        return {"status": "no_sfm_points", "convention": "z"}
    res = {k: float(np.median(v)) for k, v in errs.items()}
    conv = min(res, key=res.get)
    res.update(convention=conv, status="ok" if res[conv] < 0.02 else "SUSPICIOUS")
    return res


# ------------------------------------------------------------------------------------------- evaluation
def gt_points_at_pred_grid(view, h, w, convention):
    """GT world points + validity, sampled at the (h,w) grid the network saw (nearest neighbor)."""
    W, H, K = view["cam"]["W"], view["cam"]["H"], view["cam"]["K"]
    D = read_depth(view["depth"], W, H)
    sx, sy = W / w, H / h
    v, u = np.mgrid[0:h, 0:w]
    uf, vf = (u + 0.5) * sx, (v + 0.5) * sy                       # full-res pixel coords of cell centers
    d = D[np.minimum(vf.astype(int), H - 1), np.minimum(uf.astype(int), W - 1)]
    rays = np.stack([(uf - K[0, 2]) / K[0, 0], (vf - K[1, 2]) / K[1, 1], np.ones_like(uf)], -1)
    if convention == "range":
        d = d / np.linalg.norm(rays, axis=-1)                     # ray distance -> z-depth
    cam = rays * d[..., None]
    world = (cam - view["t"]) @ view["R"]                         # R^T (p - t), row-vector form
    return world, np.isfinite(d)


def run_vggt(model, paths, dtype):
    images = load_and_preprocess_images(paths).to("cuda")
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        pred = model(images)
    torch.cuda.synchronize()
    dt = time.time() - t0
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    extr = extr.squeeze(0).float().cpu().numpy()
    intr = intr.squeeze(0).float().cpu().numpy()
    depth = pred["depth"].squeeze(0).float().cpu().numpy()
    return {
        "point_head": pred["world_points"].squeeze(0).float().cpu().numpy(),
        "depth_cam": unproject_depth_map_to_point_map(depth, extr, intr),
        "rgb": images.permute(0, 2, 3, 1).float().cpu().numpy(),
        "hw": tuple(images.shape[-2:]), "time_s": dt,
    }


def error_figure(gt, pred_aligned, d_acc, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    gi = rng.choice(len(gt), min(40000, len(gt)), replace=False)
    pi = rng.choice(len(pred_aligned), min(40000, len(pred_aligned)), replace=False)
    vmax = np.percentile(d_acc, 95)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, (a, b, lab) in zip(axes, [(0, 2, "top-down (x-z)"), (0, 1, "front (x-y)")]):
        ax.scatter(gt[gi, a], gt[gi, b], s=0.3, c="0.75", label="GT (laser)")
        sc = ax.scatter(pred_aligned[pi, a], pred_aligned[pi, b], s=0.3, c=d_acc[pi], cmap="turbo",
                        vmin=0, vmax=vmax)
        ax.set_aspect("equal"); ax.set_title(lab, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        if b == 1:
            ax.invert_yaxis()
    fig.colorbar(sc, ax=axes, fraction=0.03, label="distance to nearest GT point [m]")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing the extracted ETH3D scene folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scenes", nargs="*", default=None, help="subset of scenes (default: all found)")
    args = ap.parse_args()
    os.makedirs(f"{args.out}/figures", exist_ok=True)

    scenes = args.scenes or sorted(d for d in os.listdir(args.root)
                                   if glob.glob(os.path.join(args.root, d, "dslr_calibration_undistorted*")))
    print("scenes:", scenes, flush=True)
    dtype = pick_dtype()
    model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()

    rows, checks = [], {}
    for scene in scenes:
        try:
            views, pts = load_scene(os.path.join(args.root, scene))
            checks[scene] = check_depth_convention(views, pts)
            conv = checks[scene]["convention"]
            print(f"\n== {scene}: {len(views)} views | depth check {checks[scene]}", flush=True)
            for seed in args.seeds:
                sel = sorted(np.random.default_rng(seed).choice(len(views), min(args.frames, len(views)),
                                                                replace=False))
                vs = [views[i] for i in sel]
                r = run_vggt(model, [v["img"] for v in vs], dtype)
                h, w = r["hw"]
                gt, valid = zip(*[gt_points_at_pred_grid(v, h, w, conv) for v in vs])
                gt, valid = np.stack(gt), np.stack(valid)                       # (S,h,w,3), (S,h,w)
                gt_v = gt[valid]
                for branch in ("point_head", "depth_cam"):
                    pr_v = r[branch][valid].astype(np.float64)
                    s, R, t = umeyama(pr_v, gt_v)
                    pr_al = apply_sim3(pr_v, s, R, t)
                    m, d_acc = acc_comp(pr_al, gt_v)
                    rows.append(dict(scene=scene, seed=seed, branch=branch, n_valid=int(valid.sum()),
                                     valid_frac=float(valid.mean()), sim3_scale=float(s),
                                     infer_s=round(r["time_s"], 3), frames=[os.path.basename(v["img"]) for v in vs],
                                     **m))
                    print(f"  seed {seed} {branch:10s} acc {m['acc']:.3f} comp {m['comp']:.3f} "
                          f"overall {m['overall']:.3f}  (valid {valid.mean():.0%})", flush=True)
                    if seed == args.seeds[0]:
                        error_figure(gt_v, pr_al, d_acc, f"{args.out}/figures/{scene}_{branch}.png",
                                     f"ETH3D {scene} | {branch} | overall {m['overall']:.3f} m")
                torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            checks.setdefault(scene, {})["error"] = repr(e)
            print(f"[FAIL] {scene}: {e!r}\n{traceback.format_exc()}", flush=True)
        pd.DataFrame(rows).to_csv(f"{args.out}/eth3d_per_scene.csv", index=False)  # save as we go

    df = pd.DataFrame(rows)
    # mean over scenes for each seed, then mean/std over seeds (the paper reports one number per method)
    per_seed = df.groupby(["branch", "seed"])[["acc", "comp", "overall"]].mean()
    summ = per_seed.groupby("branch").agg(["mean", "std"]).round(3)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    for b, (pa, pc, po) in PAPER.items():
        if b in summ.index:
            summ.loc[b, ["paper_acc", "paper_comp", "paper_overall"]] = [pa, pc, po]
    summ.to_csv(f"{args.out}/eth3d_summary.csv")
    print("\n", summ.to_string())

    # per-scene bar chart (overall, mean over seeds)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps = df.groupby(["scene", "branch"])["overall"].mean().unstack()
    ax = ps.plot.bar(figsize=(11, 4), color={"point_head": "C1", "depth_cam": "C0"})
    for b, c in (("point_head", "C1"), ("depth_cam", "C0")):
        ax.axhline(PAPER[b][2], color=c, ls="--", lw=1, label=f"paper mean ({b})")
    ax.set_ylabel("Overall (Chamfer) [m] ↓"); ax.set_title("ETH3D per scene (mean over seeds)")
    ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{args.out}/eth3d_per_scene.png", dpi=130)

    save_json({"args": vars(args), "protocol_choices": __doc__, "depth_checks": checks,
               "dtype": str(dtype), "env": env_info()}, f"{args.out}/report.json")


if __name__ == "__main__":
    main()
