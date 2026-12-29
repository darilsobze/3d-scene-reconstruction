"""Small shared helpers for the VGGT experiments (Colab-friendly, no extra deps beyond numpy/torch)."""
import json
import platform
import subprocess

import numpy as np


def env_info():
    """Everything a reader needs to interpret a number: GPU, precision support, library versions."""
    import torch
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        info.update(
            gpu=torch.cuda.get_device_name(0),
            gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
            compute_capability=f"{major}.{minor}",
            bf16_supported=major >= 8,
        )
    try:
        info["vggt_commit"] = subprocess.check_output(
            ["git", "-C", "/content/vggt", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        info["vggt_commit"] = "unknown"
    return info


def pick_dtype():
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def write_ply(path, xyz, rgb=None):
    """Binary little-endian PLY writer. xyz: (M,3) float, rgb: (M,3) in [0,1] or uint8."""
    xyz = np.asarray(xyz, dtype=np.float32)
    n = len(xyz)
    if rgb is None:
        rgb = np.full((n, 3), 200, dtype=np.uint8)
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())
