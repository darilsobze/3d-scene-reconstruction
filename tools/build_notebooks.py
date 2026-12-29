"""Builds every Colab notebook in vggt/notebooks/ from shared cells.

Run locally after changing a notebook:  python tools/build_notebooks.py
Notebooks are generated files: edit this script, not the .ipynb.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(HERE, "..", "vggt", "notebooks")


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})

    def code(self, s):
        self.cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip("\n").splitlines(True)})

    def save(self, name):
        nb = {"cells": self.cells,
              "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                           "kernelspec": {"display_name": "Python 3", "name": "python3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 0}
        with open(os.path.join(NB_DIR, name), "w", encoding="utf-8", newline="\n") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print("wrote", name, len(self.cells), "cells")


def setup_cells(nb):
    nb.md("## 0.1 GPU check")
    nb.code("""
    !nvidia-smi --query-gpu=name,memory.total --format=csv
    import torch
    print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    assert torch.cuda.get_device_capability(0)[0] >= 8, "No bf16 on this GPU (T4?). Switch to A100 or L4."
    """)
    nb.md("## 0.2 Config + Google Drive")
    nb.code("""
    REPO_URL = "https://github.com/darilsobze/3d-scene-reconstruction.git"   # <-- edit once
    ROOT = "/content/drive/MyDrive/3dsr"          # persistent storage (data, checkpoints, result copies)
    REPO = "/content/repo"                        # our code (git)
    VGGT = "/content/vggt"                        # upstream VGGT

    from google.colab import drive
    drive.mount('/content/drive')
    import os
    for d in ["data", "ckpt", "results"]:
        os.makedirs(f"{ROOT}/{d}", exist_ok=True)
    """)
    nb.md("## 0.3 Clone / pull our repo (uses the `GH_TOKEN` secret)")
    nb.code("""
    import subprocess
    from google.colab import userdata
    try:
        TOKEN = userdata.get("GH_TOKEN")
    except Exception:
        TOKEN = None                                   # public repo: no token needed for clone
    AUTH_URL = REPO_URL.replace("https://", f"https://{TOKEN}@") if TOKEN else REPO_URL

    if os.path.isdir(f"{REPO}/.git"):
        subprocess.run(["git", "-C", REPO, "pull", "--ff-only", AUTH_URL], check=True)
    else:
        subprocess.run(["git", "clone", AUTH_URL, REPO], check=True)
        subprocess.run(["git", "-C", REPO, "remote", "set-url", "origin", REPO_URL], check=True)  # don't store the token
    !git -C {REPO} log --oneline -3
    """)
    nb.md("""
    ## 0.4 Install VGGT
    We do **not** install VGGT's `requirements.txt`: it pins an older torch and would replace Colab's CUDA build.
    We install only the extra packages it needs and put the repo on `PYTHONPATH`.
    """)
    nb.code("""
    if not os.path.isdir(VGGT):
        !git clone -q https://github.com/facebookresearch/vggt.git {VGGT}
    !git -C {VGGT} log --oneline -1
    !pip install -q huggingface_hub einops safetensors pandas matplotlib
    os.environ["PYTHONPATH"] = VGGT + ":" + os.environ.get("PYTHONPATH", "")
    import sys; sys.path.insert(0, VGGT)
    from vggt.models.vggt import VGGT as _check; print("VGGT import OK")
    """)


def save_cells(nb, msg):
    nb.md("## Save results: copy to Drive and push to GitHub")
    nb.code(f"""
!mkdir -p {{ROOT}}/results && cp -r {{REPO}}/vggt/results/* {{ROOT}}/results/
gpu = torch.cuda.get_device_name(0)
!git -C {{REPO}} config user.name "colab-runner"
!git -C {{REPO}} config user.email "colab-runner@users.noreply.github.com"
!git -C {{REPO}} add vggt/results
!git -C {{REPO}} commit -m "Results: {msg} on {{gpu}}" || echo "nothing to commit"
if TOKEN:
    # pull first: new code may have been pushed while this notebook was running
    subprocess.run(["git", "-C", REPO, "pull", "--rebase", AUTH_URL, "main"], capture_output=True, text=True)
    r = subprocess.run(["git", "-C", REPO, "push", AUTH_URL, "HEAD:main"], capture_output=True, text=True)
    print("push OK" if r.returncode == 0 else r.stderr.replace(TOKEN, "***"))
else:
    print("No GH_TOKEN: results are on Drive only (MyDrive/3dsr/results).")
""")


def notebook_01():
    nb = NB()
    nb.md("""
    # VGGT: Phase 0–2 (setup, figures run, Table 9 reproduction)
    Workflow (option 2): code is written locally with Claude Code → pushed to GitHub → **this notebook pulls it and runs it on a Colab GPU** → results are pushed back.

    **Before running:** Runtime → Change runtime type → **A100** (or L4). Then *Runtime → Run all*.

    One-time setup: add a Colab secret (🔑 icon on the left) named `GH_TOKEN` with a GitHub fine-grained token
    (this repo only, *Contents: Read and write*). Enable "Notebook access" for it.
    """)
    setup_cells(nb)
    nb.md("""
    ## Phase 1: Figures run (all pictures from inference)
    Put 5–20 overlapping photos of a room in `MyDrive/3dsr/data/my_room/`.
    If the folder is empty, we fall back to an example scene shipped with the VGGT repo.
    The single-view figure uses a VGGT example image whose path contains "single" (e.g. an oil painting), if one exists.
    """)
    nb.code("""
    import glob
    IMG_DIR = f"{ROOT}/data/my_room"
    examples = sorted(glob.glob(f"{VGGT}/examples/**/images", recursive=True))
    print("example scenes in the VGGT repo:", examples)
    if not glob.glob(f"{IMG_DIR}/*.[jJpP]*[gG]"):
        multi = [d for d in examples if "single" not in d.lower()]
        IMG_DIR = multi[0] if multi else examples[0]
    single_dirs = [d for d in examples if "single" in d.lower()]
    SINGLE = sorted(glob.glob(f"{single_dirs[0]}/*"))[0] if single_dirs else ""
    print("multi-view images:", IMG_DIR, "| single-view image:", SINGLE or "(frame 0)")
    OUT1 = f"{REPO}/vggt/results/phase1_figures"
    single_arg = f'--single-image "{SINGLE}"' if SINGLE else ""
    !cd {REPO} && python vggt/scripts/make_figures.py --images "{IMG_DIR}" {single_arg} --out {OUT1}
    """)
    nb.code("""
    # Show every figure that was made (+ the report)
    import json
    from IPython.display import Image, display, Markdown
    rep = json.load(open(f"{OUT1}/figures_report.json"))
    for name, info in rep["figures"].items():
        display(Markdown(f"### {name}: {info['status']}"))
        path = f"{OUT1}/{name}." + ("gif" if name == "fig03_orbit" else "png")
        if info["status"] == "ok":
            display(Image(path))
        else:
            print(info["error"])
    print(json.dumps(rep["summary"], indent=1))
    """)
    nb.md("""
    ## Phase 2: Reproduce Table 9 (runtime and memory vs. number of frames)
    The script stops automatically at the first out-of-memory error (expected: L4 ≈ 50 frames, A100-40GB ≈ 100, A100-80GB ≈ 200).
    """)
    nb.code("""
    OUT2 = f"{REPO}/vggt/results/phase2_table9"
    !cd {REPO} && python vggt/scripts/bench_table9.py --out {OUT2}
    !cd {REPO} && python vggt/scripts/plot_table9.py --csv {OUT2}/table9.csv
    from IPython.display import Image, display
    display(Image(f"{OUT2}/table9.png"))
    """)
    save_cells(nb, "phase 1 figures + phase 2 (Table 9)")
    nb.save("01_phase0-2_setup_inference_table9.ipynb")


def notebook_02():
    nb = NB()
    nb.md("""
# VGGT: Phase 3 (Table 3, point maps on ETH3D)
Reproduces paper Table 3: 10 random frames per scene, Umeyama alignment to the laser-scan ground truth,
Accuracy / Completeness / Overall (Chamfer, meters), for the point-map head and for depth + camera.

**Runtime:** A100 or L4. First run: ~20–40 min download (cached on Drive afterwards) + ~30–60 min evaluation.
Then *Runtime → Run all*.
""")
    setup_cells(nb)
    nb.md("""
## 3.1 Download ETH3D (cached on Drive) and extract to local disk
Two archives from eth3d.net: undistorted DSLR images + calibration, and ground-truth depth maps.
They are downloaded once to `MyDrive/3dsr/data/eth3d_archives/`, then extracted to `/content/eth3d` (fast local disk) each session.
""")
    nb.code("""
import shutil
ARCH = f"{ROOT}/data/eth3d_archives"
ETH = "/content/eth3d"
os.makedirs(ARCH, exist_ok=True)
FILES = ["multi_view_training_dslr_undistorted.7z", "multi_view_training_dslr_depth.7z"]
for f in FILES:
    if not os.path.exists(f"{ARCH}/{f}"):
        print("downloading", f)
        !wget -q --show-progress -c -O /content/{f} https://www.eth3d.net/data/{f}
        shutil.move(f"/content/{f}", f"{ARCH}/{f}")
    print(f, round(os.path.getsize(f"{ARCH}/{f}") / 1e9, 2), "GB")
if shutil.which("7z") is None:
    !apt-get -qq install -y p7zip-full > /dev/null
if not os.path.isdir(ETH):
    for f in FILES:
        !7z x -y -bso0 -bsp0 {ARCH}/{f} -o{ETH}
print(sorted(os.listdir(ETH)))
""")
    nb.code("""
# What does one scene look like? (the eval script searches these folders by name)
scene0 = sorted(d for d in os.listdir(ETH) if os.path.isdir(f"{ETH}/{d}"))[0]
!find {ETH}/{scene0} -maxdepth 3 -type d | head -20
!ls {ETH}/{scene0}/dslr_calibration_undistorted
""")
    nb.md("""
## 3.2 Smoke test: 1 scene, 1 seed (~2 min)
Catches errors before the long run. Check the **depth check** line: `status: ok` and an error below 2%.
""")
    nb.code("""
OUT3 = f"{REPO}/vggt/results/phase3_eth3d"
!cd {REPO} && python vggt/scripts/eval_eth3d.py --root {ETH} --out /content/eth3d_smoke --scenes {scene0} --seeds 0
""")
    nb.md("""
## 3.3 Full run: all 13 scenes × 3 seeds
Prints one line per scene, seed and branch. The paper's mean Overall is **0.709** (point head) and **0.677** (depth + camera).
""")
    nb.code("""
!cd {REPO} && python vggt/scripts/eval_eth3d.py --root {ETH} --out {OUT3}
""")
    nb.code("""
import pandas as pd, glob
from IPython.display import Image, display, Markdown
display(Markdown("### Summary (mean ± std over 3 seeds) vs. paper"))
display(pd.read_csv(f"{OUT3}/eth3d_summary.csv"))
display(Image(f"{OUT3}/eth3d_per_scene.png"))
for p in sorted(glob.glob(f"{OUT3}/figures/*_depth_cam.png"))[:4]:
    display(Image(p))
""")
    save_cells(nb, "phase 3 (ETH3D, Table 3)")
    nb.save("02_phase3_eth3d_table3.ipynb")


if __name__ == "__main__":
    notebook_01()
    notebook_02()
