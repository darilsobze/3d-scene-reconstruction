# VGGT: Reproduction and Metric Fine-tuning, Step by Step

From opening Google Colab, to the first reproduced numbers, to closing the gap: **Metric-VGGT**,
fine-tuned on targeted iPhone data.

> Read `01_reading_guide.md` first, at least passes 1–3.
> Paper numbers quoted here come from `../vggt.pdf`. Code snippets follow the public API of
> `facebookresearch/vggt`. If a function name has changed, check the repo's README. Never guess.

---

## Overview

| Phase | Goal | Colab GPU | Time |
|-------|------|-----------|------|
| 0 | Set up Colab, Drive and the repo | any | 30 min |
| 1 | First inference and 3D visualization | L4 / A100 | 1 h |
| 2 | **Reproduction 1:** runtime and memory (Table 9) | L4 / A100 | 1–2 h |
| 3 | **Reproduction 2:** point maps on ETH3D (Table 3) | A100 | 1 day |
| 4 | **Reproduction 3:** camera pose AUC@30 (Table 1, subset) | A100 | 1 day |
| 5 | **Baseline on our target data:** ARKitScenes (not in VGGT's training set) | A100 | 1–2 days |
| 6 | **Gap analysis:** showing VGGT is not metric | A100 | ½ day |
| 7 | **Our approach:** Metric-VGGT (depth-prompt adapter + LoRA) | A100 | 1–2 weeks |
| 8 | Evaluation, ablations, write-up | A100 | 1 week |

Folder layout in Google Drive (persists across Colab sessions):
```
MyDrive/3dsr/
├── data/        eth3d/  arkitscenes/  co3d_subset/  re10k_subset/
├── ckpt/        metric_vggt/                 # fine-tuning checkpoints
├── results/     table9.csv  eth3d.csv  pose.csv  arkit_baseline.csv  metric_vggt.csv
└── code/        # git clone of YOUR repo (this project)
```

---

## Phase 0: Set up Colab

1. Go to https://colab.research.google.com and sign in with the account that has Google AI Pro.
2. **File → New notebook**, and name it `00_setup.ipynb`.
3. **Runtime → Change runtime type → GPU**. Pick **A100** if it is offered, otherwise **L4**.
   Avoid T4: it has 16 GB and no bf16 support.
4. Check the GPU:
   ```python
   !nvidia-smi
   import torch; print(torch.__version__, torch.cuda.get_device_name(0),
                       torch.cuda.get_device_capability(0))   # >= (8,0) → bf16 OK
   ```
5. Mount Google Drive and create the folders:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   import os
   ROOT = '/content/drive/MyDrive/3dsr'
   for d in ['data', 'ckpt', 'results', 'code']:
       os.makedirs(f'{ROOT}/{d}', exist_ok=True)
   ```
6. Install VGGT. Clone it to `/content`, which is fast local disk; it is reinstalled each session:
   ```bash
   %cd /content
   !git clone https://github.com/facebookresearch/vggt.git
   %cd vggt
   !pip install -q -r requirements.txt
   !pip install -q -e .
   ```
7. Install the extra tools we need:
   ```bash
   !pip install -q open3d trimesh scipy pandas matplotlib peft
   ```
8. **Session habits:**
   - Put setup cells (mount, clone, install) at the top of every notebook.
   - Keep data and checkpoints only on Drive. Copy a dataset to `/content` at the start of a session when reading speed matters.
   - Colab disconnects: save checkpoints often, and make every script **resumable**.

---

## Phase 1: First inference

Notebook: `01_first_inference.ipynb`

1. Upload 5–20 photos of a room taken with your phone to `ROOT/data/my_room/`. Walk around and keep overlap between photos.
2. Run the model:
   ```python
   import torch, glob
   from vggt.models.vggt import VGGT
   from vggt.utils.load_fn import load_and_preprocess_images
   from vggt.utils.pose_enc import pose_encoding_to_extri_intri
   from vggt.utils.geometry import unproject_depth_map_to_point_map

   device = 'cuda'
   dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
   model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()   # ~5 GB download

   paths = sorted(glob.glob(f'{ROOT}/data/my_room/*.jpg'))
   images = load_and_preprocess_images(paths).to(device)     # (N,3,H,W), longest side 518

   with torch.no_grad(), torch.autocast('cuda', dtype=dtype):
       pred = model(images)

   print(pred.keys())   # pose_enc, depth, depth_conf, world_points, world_points_conf, ...
   extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
   ```
3. Build two point clouds, **one from the point-map head and one from depth + camera**, and compare them visually:
   ```python
   depth = pred["depth"].squeeze(0).float().cpu().numpy()
   pts_from_depth = unproject_depth_map_to_point_map(depth,
                        extr.squeeze(0).cpu().numpy(), intr.squeeze(0).cpu().numpy())
   pts_from_head  = pred["world_points"].squeeze(0).float().cpu().numpy()
   ```
4. Keep only points with high confidence (for example, the top 50% of `depth_conf`), color them with the image
   RGB, and save a `.ply`. View it with Open3D, or download it into MeshLab or a web viewer.
5. **Checkpoint for yourself:** you should be able to explain every output key and its shape.

---

## Phase 2: Reproduction 1, runtime and memory (Table 9)

Notebook: `02_table9_runtime.ipynb`. Measure the **backbone only (the aggregator)**, at 336×518, as in the paper.

```python
import time, pandas as pd
rows = []
for N in [1, 2, 4, 8, 10, 20, 50, 100]:          # stop when you hit OOM (L4: ~50, A100-40GB: ~100)
    x = torch.rand(1, N, 3, 336, 518, device=device)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast('cuda', dtype=dtype):
        model.aggregator(x)                        # warm-up
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3): model.aggregator(x)
        torch.cuda.synchronize()
    rows.append(dict(frames=N, time_s=(time.time()-t0)/3,
                     mem_gb=torch.cuda.max_memory_allocated()/1e9))
df = pd.DataFrame(rows); df.to_csv(f'{ROOT}/results/table9.csv', index=False); df
```

**Compare with the paper** (H100 with FlashAttention-3): 10 frames take 0.14 s and 3.63 GB; 50 frames take 1.04 s and 11.41 GB; 100 frames take 3.12 s and 21.15 GB.
- **Expected:** a similar memory curve. Times will be slower on L4/A100 than on an H100.
- **Write in your report:** the GPU, the precision, and the curve shape. Global attention makes the cost grow superlinearly; fit a power law.
- **Output:** `results/table9.csv` and a log-log plot. ✅ *This is your first reproduced result.*

---

## Phase 3: Reproduction 2, point maps on ETH3D (Table 3)

Notebook: `03_eth3d_pointmap.ipynb`

**Data.**
1. From https://www.eth3d.net/datasets, download the high-resolution multi-view **training** set,
   *undistorted DSLR images* plus the *ground-truth depth / scan* archives.
2. Extract them to `ROOT/data/eth3d/`. It is about 13 scenes; start with 3 for debugging.

**Protocol** (paper section 4.3; settings the paper does not state are listed as our own choices):
1. For each scene, **sample 10 random frames** with a fixed seed (log the seed).
2. Run VGGT. Build two predicted point clouds: (a) the point-map head, and (b) **depth + camera** (unprojected).
3. Build the ground-truth point cloud from the GT depth and poses of the same 10 frames, keeping only valid pixels (the official masks).
4. **Align** the prediction to the GT with **Umeyama** (a similarity transform: scale, rotation, translation),
   using pixel-to-pixel correspondences since both clouds are per-pixel.
5. Compute the metrics:
   - **Accuracy:** mean distance from each predicted point to its nearest GT point;
   - **Completeness:** mean distance from each GT point to its nearest predicted point;
   - **Overall:** the average of the two. Use `scipy.spatial.cKDTree` for nearest neighbors.
6. Average over scenes. Repeat with 3 seeds and report mean ± std.

**Umeyama, for reference:**
```python
import numpy as np
def umeyama(src, dst):                    # src, dst: (M,3) corresponding points
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    s = (sig * np.diag(E)).sum() / S.var(0).sum()
    t = mu_d - s * R @ mu_s
    return s, R, t                        # dst ≈ s * R @ src + t
```

**Target** (Table 3): Point head: Acc 0.901, Comp 0.518, Overall 0.709. **Depth + camera: 0.873, 0.482, 0.677.**
- Success means landing within roughly ±10%, **and** reproducing the finding that *depth + camera beats the point head*.
- If you are far off, check in this order: the alignment, valid masks, units, frame sampling, and image resizing / cropping.
- **Output:** `results/eth3d.csv`. ✅

---

## Phase 4: Reproduction 3, camera pose AUC@30 (Table 1, subset)

Notebook: `04_pose_auc.ipynb`

**Data.** The full CO3Dv2 is very large (~5.5 TB). Use a **subset**: 5–10 categories × a few test sequences.
Alternatively, use a RealEstate10K test subset, which requires downloading video frames from the listed YouTube clips.
- First check whether the VGGT repo has an evaluation script (for example, `evaluation/test_co3d.py`) and **reuse its
  metric code** for exact comparability.

**Protocol** (section 4.1):
1. For each sequence, sample **10 random frames**. Predict extrinsics with VGGT.
2. For every image pair (i, j), compute:
   - **RRA:** the angle between the predicted and GT relative rotations;
   - **RTA:** the angle between the predicted and GT relative translation *directions* (this makes it scale-free).
3. For thresholds τ = 1…30°, compute accuracy = fraction of pairs with `max(RRA_err, RTA_err) < τ`.
   **AUC@30** is the mean accuracy over τ.
4. Report the result on your subset and **state clearly that it is a subset**.

**Targets** (Table 1): Re10K 85.3, CO3Dv2 88.2. On a subset, expect a few points of variation.
- **Output:** `results/pose.csv`. ✅

> **Milestone:** after Phases 2–4 you have **three reproduced results**.
> Commit the notebooks and CSVs, and write a short "Reproduction" section in the repo README.

---

## Phase 5: Baseline on target data, ARKitScenes

Notebook: `05_arkitscenes_baseline.ipynb`

**Why ARKitScenes:**
- It is Apple's dataset, from iPhone and iPad captures with LiDAR depth and ARKit poses.
- It is **not in VGGT's training list** (paper section 3.4), so it is a fair held-out test.
- It is exactly the data the ARKit team works with.

**Data.**
1. Clone https://github.com/apple/ARKitScenes and read `DATA.md` for the asset names and their conventions.
2. Download the **raw** split for a few scenes. Assets: the low-resolution RGB frames, the low-resolution LiDAR depth,
   the per-frame intrinsics, and the camera trajectory file. Run `python download_data.py --help` for the exact names.
   - Start with **20 validation scenes** (evaluation) and **200–500 training scenes** (fine-tuning in Phase 7).
   - Save them as zipped scenes on Drive, and unzip to `/content` at session start.
3. If available, also get the **depth upsampling** assets. They pair iPhone low-resolution depth with **high-resolution depth from the
   laser scanner**, which is better ground truth than iPhone LiDAR. Check `DATA.md`.

**⚠️ Conventions you must check** (most bugs happen here):
- **Depth units:** the depth PNGs are in millimeters (uint16); divide by 1000. Confirm in `DATA.md`.
- **Trajectory:** confirm whether each pose is camera→world or world→camera, and the rotation format (axis-angle).
- **Sanity check, required:** take frames i and j, unproject the depth of frame i with its pose, reproject into frame j,
  and compare with frame j's depth. The median error should be a few cm. If not, the pose convention is wrong.
- **Resolution:** the low-resolution RGB and depth are small (256×192). VGGT resizes to 518 on the long side. Keep track of the
  scale factors so intrinsics and depth stay aligned. Resize the GT depth to the prediction size with nearest-neighbor interpolation.

**Protocol** (our own, used unchanged in every later phase):
- Per scene, take **K = 16 frames** sampled uniformly from the video (also try K = 8 and K = 32). Fix the seeds.
- Express the GT in the **first selected camera's frame**, matching VGGT.
- Compute two families of metrics:
  - **Relative (scale-aligned)**, the way VGGT is usually scored:
    - depth **AbsRel** and **δ<1.25** after per-sequence median scaling;
    - pose **ATE** after Sim(3) alignment;
    - **Chamfer** after Umeyama alignment.
  - **Absolute (metric, no scale alignment)**, the measure that matters for the gap:
    - the same metrics with SE(3) alignment only (rotation + translation, **no scale**), in meters;
    - the **scale error** `|s_pred/s_gt − 1|`.

**Output:** `results/arkit_baseline.csv`, with one row per (scene, K, metric family). ✅

---

## Phase 6: Gap analysis, demonstrating that VGGT is not metric

Notebook: `06_gap_analysis.ipynb`

This phase builds the motivation figure for your report. Show:
1. **Relative vs. absolute:** VGGT is good after scale alignment and poor without it.
2. **The distribution of the per-scene optimal scale** `s* = median(D_gt / D_pred)`. If it varies widely between scenes,
   a single global scale cannot fix it.
3. **Scale drift inside a sequence:** fit `s*` per frame. If it changes, one scale per sequence is not enough either.
4. **Simple baselines,** to set the bar our method must beat:

| ID | Baseline | Needs at test time |
|----|----------|--------------------|
| B0 | VGGT + **oracle** per-sequence scale (from GT) | GT (upper bound for the "scale only" approach) |
| B1 | VGGT + median scale from **iPhone LiDAR** | iPhone LiDAR depth |
| B2 | VGGT + median scale from **Depth Pro 2** | RGB only (Apple's metric depth model) |
| B3 | iPhone LiDAR depth alone (+ ARKit poses) | sensor only (no learning) |

**Expected story:**
- B1 and B2 fix the *global* scale but not the *local* errors.
- B3 is metric but noisy, low resolution and has holes.
- **Nothing combines VGGT's dense, sharp geometry with the sensor's metric accuracy. That is our approach.**

---

## Phase 7: Our approach, Metric-VGGT

Notebooks: `07a_dataset.ipynb`, `07b_train.ipynb`, `07c_eval.ipynb`. The code goes in `vggt/metric_vggt/` in our repo.

### 7.1 Idea
Make VGGT **accept metric depth from the sensor as an optional input** and **output metric geometry**,
while keeping its pretrained knowledge:

```
RGB frames ──► DINOv2 patch tokens ──┐
                                      (+)──► Alternating-Attention (frozen + LoRA) ──► heads (fine-tuned) ──► metric depth, cams in meters
sparse metric depth + mask ──► DepthPromptEncoder ──► zero-init linear ──┘
```
- **DepthPromptEncoder:** a small CNN with stride 14, so it matches the patch grid. Input is 2 channels:
  `log(depth)` and a validity mask. Output is 1024-dimensional tokens, one per patch.
- **Zero-init projection** (as in ControlNet): at step 0 the model behaves *exactly* like VGGT, so training starts from the baseline.
- **LoRA** (rank 8–16) on the attention projections of the *global* attention layers. This is where depth information must flow across frames.
- **Heads:** fine-tune the camera head and depth head. Freeze the tracking head, which we don't use.
- **Depth dropout:** in 30% of training batches, drop the depth prompt entirely, so the model still works on RGB alone and degrades gracefully.

### 7.2 Code steps
1. **Find the insertion point.** Read `vggt/models/aggregator.py` and find where patch tokens come out of DINO and
   before the camera and register tokens are concatenated. That is where the prompt tokens are added.
   Implement it as a **subclass or wrapper**; do not edit the original repo.
2. **Write `DepthPromptEncoder`** (about 1M parameters):
   ```python
   class DepthPromptEncoder(nn.Module):
       def __init__(self, dim=1024, patch=14):
           super().__init__()
           self.net = nn.Sequential(
               nn.Conv2d(2, 64, 3, padding=1), nn.GELU(),
               nn.Conv2d(64, 128, patch, stride=patch), nn.GELU(),   # → (H/14, W/14)
               nn.Conv2d(128, 256, 1), nn.GELU())
           self.proj = nn.Linear(256, dim)
           nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)   # zero-init!
       def forward(self, depth, mask):            # (B*N,1,H,W) each
           x = torch.cat([torch.log(depth.clamp(min=0.1)) * mask, mask], 1)
           x = self.net(x).flatten(2).transpose(1, 2)               # (B*N, K, 256)
           return self.proj(x)                                       # (B*N, K, 1024)
   ```
3. **Add LoRA** with `peft` (`LoraConfig(target_modules=[...global attention qkv/proj names...])`).
   Print the module names first and pick only the global-attention ones.
4. **Freeze everything else.** Check the count of trainable parameters: it should be a few million plus the heads.
5. **Unit test:** with the zero-init projection and LoRA B = 0, the outputs must equal the original VGGT's output
   (`torch.allclose` within tolerance). **Do not train until this passes.**

### 7.3 Targeted training data (ARKitScenes training split)
- **Scenes:** 200–500 training scenes, never the 20 validation or test scenes (check that video IDs do not overlap).
- **Per sample:** K ∈ [4, 12] frames from one scene, resized like VGGT, longest side 518.
- **Input depth (simulating what the device gives):**
  - real iPhone LiDAR low-resolution depth, upsampled to the image size with nearest-neighbor interpolation, with the mask = valid pixels;
  - **augmentation:** random sparsification (keep 1–100% of pixels), multiplicative noise (σ = 1–3%), dropped regions, and
    whole-frame dropout. The model then learns to use whatever depth it gets.
- **Targets, in meters, not normalized:**
  - camera poses from the ARKit trajectory, expressed in the first selected camera's frame;
  - depth: **laser high-resolution depth** if available (best). Otherwise use the full iPhone depth, but then the *input* must be a
    **sparsified** version of it, so the model cannot just copy its input.
- **Precompute** the samples into `.npz` shards on Drive so data loading on Colab is fast.

### 7.4 Loss
Reuse VGGT's losses, but **on metric (unnormalized) targets**:
```
L = L_cam(Huber, translation in meters) + L_depth(conf-weighted |D − D_gt| + gradient term − α log Σ)
    + λ_s · |log median(D_pred) − log median(D_gt)|      # explicit scale term, λ_s ≈ 0.5
```
Mask out invalid GT pixels. Optionally replace L1 with L1 on log-depth, which is more stable across near and far depths.

### 7.5 Training on Colab (A100)
- bf16 autocast, **gradient checkpointing** on the aggregator, batch = 1 scene × 8 frames, gradient accumulation 8.
- AdamW: learning rate 1e-4 for the adapter and LoRA, 1e-5 for the heads; cosine schedule; 500-step warmup; **5k–10k steps**
  to start. Gradient clipping at 1.0.
- **Save checkpoints every 500 steps** to `ROOT/ckpt/metric_vggt/`, including optimizer, scheduler and step, and resume automatically.
- Track the loss curves with TensorBoard (`%load_ext tensorboard`) or a free Weights & Biases account.
- **Overfit test first:** train on 2 scenes until the loss is near 0. If that fails, there is a bug. Then run the full training.
- If you run out of memory on A100-40GB, use fewer frames (4–6), a smaller crop (392 on the long side), or LoRA rank 8.

### 7.6 Fine-tuning variants (ablations)
| ID | Variant | Question it answers |
|----|---------|---------------------|
| M1 | Heads only, no prompt, metric targets | Can VGGT learn metric scale from RGB alone on in-domain data? |
| M2 | Prompt + heads (no LoRA) | Is injecting depth enough? |
| M3 | **Prompt + LoRA + heads (full)** | Our main method |
| M4 | M3 with different input-depth sparsity at test time (1%, 10%, 100%) | Robustness to sparse sensors |
| M5 | M3 without depth at test time | Does it degrade gracefully to RGB only? |
| M6 | M3 with Depth Pro 2 depth as the prompt instead of LiDAR | Works on iPhones without LiDAR? |

---

## Phase 8: Evaluation and the first approach result

Notebook: `07c_eval.ipynb`. Use the **same 20 validation scenes, the same frames and the same metrics as Phase 5**.

**Main results table** (fill in):

| Method | Depth input | AbsRel ↓ (metric) | δ<1.25 ↑ (metric) | ATE [m] ↓ (SE3) | Chamfer [m] ↓ | Scale err ↓ | Time [s] |
|--------|-------------|-------------------|-------------------|------------------|---------------|-------------|----------|
| VGGT (raw) | – | | | | | | |
| B1: VGGT + LiDAR median scale | LiDAR | | | | | | |
| B2: VGGT + Depth Pro 2 scale | RGB | | | | | | |
| B3: iPhone LiDAR + ARKit poses | LiDAR | | | | | | |
| M1 heads only | – | | | | | | |
| **M3 Metric-VGGT (ours)** | LiDAR | | | | | | |
| M6 Metric-VGGT + Depth Pro 2 prompt | RGB | | | | | | |
| *B0 oracle scale (reference)* | *GT* | | | | | | |

**What counts as success:**
- **M3 beats B1** on metric AbsRel and Chamfer. This proves the model uses the depth *locally*, not just as a global scale.
- **M3 beats B3** on completeness and sharpness. This proves VGGT adds value over the raw sensor.
- **M5** (no depth) is no worse than M1, so nothing breaks without the sensor.
- The added runtime is under 5%.

**Also produce:**
- **Qualitative figure:** for 3 scenes, show the point clouds of VGGT, B1 and M3 side by side, with error heat maps in meters.
- **Sparsity curve** (M4): metric error vs. % of depth pixels given.
- **Generalization check:** run M3 zero-shot on a dataset other than ARKitScenes that has RGB-D (for example, ScanNet++ or 7-Scenes)
  to show it does not only work on its training domain.

---

## Deliverables checklist

- [ ] `results/table9.csv` + plot (Phase 2)
- [ ] `results/eth3d.csv` with paper vs. ours (Phase 3)
- [ ] `results/pose.csv` on a subset (Phase 4)
- [ ] `results/arkit_baseline.csv` + gap figure (Phases 5–6)
- [ ] `metric_vggt/` code with the identity unit test (Phase 7)
- [ ] Main results table, ablation table, sparsity curve, qualitative figure (Phase 8)
- [ ] A 4-page report: *"Metric-VGGT: Sensor-Prompted Feed-Forward Reconstruction for Mobile AR"*
- [ ] Repo README: how to reproduce every number with one notebook each

## Rules for honest results (interviewers will check)
1. Report the **GPU, precision, resolution, number of frames and seeds** for every number.
2. When you use a subset, **say so** next to the number.
3. Never tune hyperparameters on the test scenes. Use a separate split of the training scenes for validation.
4. When your reproduction differs from the paper, **explain why** rather than hiding it.
5. Cite prior work on metric feed-forward reconstruction (MapAnything, AMB3R) and show how yours differs:
   an iPhone sensor, a light adapter on a frozen VGGT, and evaluation on ARKitScenes.
