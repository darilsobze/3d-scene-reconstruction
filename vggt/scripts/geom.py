"""Geometry + metrics shared by all evaluations (ETH3D now, ARKitScenes later). NumPy/SciPy only."""
import numpy as np
from scipy.spatial import cKDTree


def qvec_to_rotmat(q):
    """COLMAP quaternion (qw, qx, qy, qz) -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def unproject(depth, K, R, t):
    """depth (H,W) z-depth, K (3,3), world->cam [R|t]. Returns world points (H,W,3)."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    pix = np.stack([u + 0.5, v + 0.5, np.ones_like(u, dtype=np.float64)], -1).reshape(-1, 3)
    cam = (np.linalg.inv(K) @ pix.T).T * depth.reshape(-1, 1)
    world = (R.T @ (cam - t).T).T
    return world.reshape(H, W, 3)


def umeyama(src, dst, with_scale=True):
    """Least-squares similarity (s, R, t) with dst ≈ s * R @ src + t. src, dst: (M,3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(3)
    E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    s = (sig * np.diag(E)).sum() / S.var(0).sum() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim3(p, s, R, t):
    return s * p @ R.T + t


def acc_comp(pred, gt, workers=-1):
    """Chamfer-style metrics (same definitions as DUSt3R/MASt3R/VGGT tables).
    accuracy     = mean distance pred -> nearest gt
    completeness = mean distance gt -> nearest pred
    overall      = (accuracy + completeness) / 2
    Also returns per-pred-point distances (for error visualizations)."""
    d_acc, _ = cKDTree(gt).query(pred, workers=workers)
    d_comp, _ = cKDTree(pred).query(gt, workers=workers)
    acc, comp = float(d_acc.mean()), float(d_comp.mean())
    return {"acc": acc, "comp": comp, "overall": (acc + comp) / 2,
            "acc_median": float(np.median(d_acc)), "comp_median": float(np.median(d_comp))}, d_acc
