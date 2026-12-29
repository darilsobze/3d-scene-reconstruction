# Project Log

Newest entries at the top. Each entry records **what was done**, **how it was done** and **what is left**.

---

## 2026-12-29 (4): Phase 3 (ETH3D, Table 3) ready to run

**What was done**
- `vggt/scripts/geom.py`: shared geometry and metrics, reused later for ARKitScenes. It contains the COLMAP quaternion → R conversion,
  unprojection, **Umeyama Sim(3) alignment**, and **accuracy / completeness / overall** (Chamfer, computed with a KD-tree).
- `vggt/scripts/eval_eth3d.py`: the Table 3 evaluation.
  - For each scene and seed: 10 random frames → VGGT → both branches (point-map head and depth + camera) → align each to
    the laser ground truth with Umeyama → metrics in meters.
  - Outputs: `eth3d_per_scene.csv` (saved after every scene), `eth3d_summary.csv` (mean ± std over seeds, next to the paper's values),
    `eth3d_per_scene.png` (bar chart with the paper's means as dashed lines), and an **error map for each scene and branch**
    (`figures/`: the prediction colored by its distance to the nearest ground-truth point).
- New notebook `vggt/notebooks/02_phase3_eth3d_table3.ipynb`. Steps: setup → download the 2 ETH3D archives (once, cached on Drive)
  → extract to `/content` → **smoke test (1 scene, 1 seed)** → full run (all scenes × 3 seeds) → show results → push.
- `tools/build_notebooks.py`: **every notebook is now generated from shared setup cells**, so a fix applies to all notebooks.
  The save cell now runs `git pull --rebase` before pushing, so a push no longer fails if I pushed code while Colab was running.

**How (decisions where the paper is silent)**
- All 13 training scenes, **3 seeds** of 10 frames, all valid pixels (no confidence filtering), and one Sim(3) alignment per scene and seed.
- Ground truth = laser-scan depth maps unprojected with the undistorted COLMAP calibration, sampled at the network's pixel grid
  (nearest neighbor). Invalid = non-finite or ≤ 0.
- **Automatic data check before evaluating:** for each scene, project the SfM points (`points3D.txt`) into 3 images and compare
  them with the ground-truth depth, under two hypotheses: **z-depth** and **ray distance**. The better fit is used; the result is
  flagged `SUSPICIOUS` if neither fits within 2%. This protects against a wrong assumption about the ETH3D file format.
- **Tested locally on a synthetic scene in ETH3D format:** the check found the right convention in both cases (errors of 0.01% and 0.02%),
  Umeyama recovered the hidden scale exactly (2.703), and the metrics came out at the level of the noise added.
  **Not yet tested on the real ETH3D files**, which is what the smoke test cell is for.

**What is left**
- [ ] **You:** run `02_phase3_eth3d_table3.ipynb` on Colab. Check that the smoke test shows `status: ok` in the depth check line.
      The archives take several GB on Drive; the download time depends on the eth3d.net server.
- [ ] **Me:** analyze Table 3 (the paper reports 0.709 for the point head and 0.677 for depth + camera), and add it to `RESULTS.md`.

---

## 2026-12-29 (3): First results analyzed (Colab run on an L4)

**What was done**
- The Colab run succeeded: **8 of 8 figures** and **Table 9 up to 200 frames, with no out-of-memory error** on a 24 GB L4.
- Pulled the results and wrote **`vggt/results/RESULTS.md`**, a paper-style results page with all figures, the tables and the analysis.
- Shrank the camera frustums in the figures (0.15 → 0.07 × median depth). They were too large in fig02 and fig05.

**Key findings**
1. **Runtime scaling reproduced.** The exponent is N^1.45 for ours vs. N^1.39 in the paper. In absolute time we are 7–8× slower,
   which matches the gap in compute between an H100 and an L4.
2. **On an L4, global attention dominates from about 57 frames** (vs. about 117 on the paper's H100 with FA3). This is the
   efficiency argument for a streaming or sparse-attention gap.
3. **Memory is about 3× lower than the paper**: 61 MB vs. 195 MB per frame. I found the cause in the code: a VGGT commit on
   2026-05-16 ("cache") stores only the 4 layers the DPT head uses instead of all 24, which saves about 73 MB per frame
   (~15 of the 26.6 GB gap at 200 frames). The remainder is unexplained and not verified.
   The 1-frame memory (1.88 GB) equals the bf16 weight size, so the paper also used bf16 weights.
4. **Qualitative results match the paper:**
   - the cameras form a plausible 360° ring around the object;
   - confidence is low on the far background and on thin structures;
   - the point-map head and depth + camera agree to a median of 0.4% of the scene size, with disagreement only in the background;
   - single-view and tracking figures look like paper Fig. 3/7 and Fig. 5.
5. **An observation to follow up:** after filtering to the 50% most confident points, the point-map head *drops the bulldozer*
   while depth + camera keeps it. Phase 3 (ETH3D with ground truth) will show whether this matches the paper's result
   that depth + camera is more accurate.

**How**
- Read every figure; checked `figures_report.json` (identity first extrinsic, median depth 1.01 in normalized units).
- Fitted t = aN + bN² for N ≥ 10 to split linear and quadratic cost. Computed the L4/H100 time ratio for each N.
- Read the aggregator code at commit `a288dd0` (`cached_layer_indices = (4, 11, 17, 23)`) and its GitHub history to explain the memory gap.

**What is left**
- [ ] **Me:** Phase 3 — ETH3D download notebook plus the Table 3 evaluation script (Umeyama alignment, accuracy / completeness / Chamfer, head vs. depth + camera).
- [ ] **You:** one Colab run for Phase 3 once it is ready.
- [ ] Optional: re-run the figures on your own room photos (`MyDrive/3dsr/data/my_room/`). This tests VGGT on data it has never seen.

---

## 2026-12-29 (2): Figures run added, repo pushed to GitHub

**What was done**
- New script `vggt/scripts/make_figures.py`. It loads the model once and makes **8 figures**, plus the `.ply` files and `figures_report.json`:
  | File | Content | Paper equivalent |
  |---|---|---|
  | `fig01_inputs.png` | input images | – |
  | `fig02_reconstruction.png` | colored point cloud and red camera frustums, from 3 viewpoints | Fig. 1 / 4 |
  | `fig03_orbit.gif` | 360° orbit around the reconstruction | interactive demo |
  | `fig04_depth_confidence.png` | RGB, depth and confidence for each frame | – (outputs of the depth head) |
  | `fig05_head_vs_depthcam.png` | point-map head vs. depth + camera, with a heat map of where they disagree | Sec. 4.3 / Table 3 finding |
  | `fig06_confidence_filter.png` | the same cloud keeping 100% / 50% / 20% of the most confident points | uncertainty loss, Sec. 3.4 |
  | `fig07_single_view.png` | 3D from a single image | Fig. 3 / 7 |
  | `fig08_tracks.png` | query points followed across frames by the tracking head | Fig. 5 (top) |
- The notebook's Phase 1 now runs the figures script and shows every figure inline. `first_inference.py` stays as a
  lighter alternative.
- Repo connected and pushed: https://github.com/darilsobze/3d-scene-reconstruction. `REPO_URL` in the notebook is already set.

**How**
- Each figure runs inside its own try/except, so one broken figure does not cost the others. Errors go to `figures_report.json`.
- The 3D renders use matplotlib, not Open3D, because Open3D's off-screen rendering is unreliable on Colab. The view is
  converted from OpenCV axes (x right, y down, z forward) to plot axes (x, z, −y) so "up" is up.
- Tracking queries: 48 grid points on frame 0, taken from the most confident half of the depth confidence map.
  A point is drawn in a frame when visibility > 0.5.
- **Tested locally on a fake scene** (a wall and floor seen by 6 cameras): figures 1–6 and 8 render correctly, and the camera
  frustums sit in the right place. Fig. 7 was not tested locally because my test stub was broken; it uses the same drawing code.
  **The real VGGT calls are still untested until the first Colab run**, in particular the tracking API
  (`model(images, query_points=...)` returning `track` and `vis`).

**What is left**
- [ ] **You:** Colab secret `GH_TOKEN` → open the notebook from GitHub → A100 → *Run all*.
- [ ] **Me:** analyze the figures and Table 9 when they come back; fix anything that failed.
- [ ] Next: Phase 3 (ETH3D, Table 3).

---

## 2026-12-29: VGGT Phases 0–2 ready to run on Colab (code written, not yet executed)

**What was done**
- Set up the workflow from option 2: *write code locally with Claude Code → push to GitHub → run it on Colab's GPU → push the results back*.
- Initialized git and added `.gitignore` (PDFs, data, checkpoints, `.ply` files and secrets are kept out of git).
- Wrote the scripts in `vggt/scripts/`:
  - `utils.py`: records the environment (GPU, torch version, VGGT commit), picks bf16/fp16, and writes binary PLY files.
  - `first_inference.py` (**Phase 1**): runs VGGT on a folder of images and saves **two point clouds**:
    one from the point-map head and one from depth + camera. It also writes `summary.json` with output shapes, timing,
    peak memory, the distance between the two clouds, and a check that camera 1 has identity extrinsics.
  - `bench_table9.py` (**Phase 2**): reproduces **Table 9**, measuring runtime and peak memory of the aggregator at 336×518 for
    1…200 frames. It stops at the first out-of-memory error and stores the paper's values next to ours.
  - `plot_table9.py`: makes a log-log plot of ours vs. the paper and fits a power law for N ≥ 10.
- Wrote the notebook `vggt/notebooks/01_phase0-2_setup_inference_table9.ipynb`. It covers: GPU check → mount Drive →
  clone/pull our repo with the `GH_TOKEN` Colab secret → install VGGT → Phase 1 → Phase 2 → copy results to Drive and push them.
- Moved the paper notes into `vggt/` (`01_reading_guide.md`, `02_reproduction_and_metric_finetuning.md`).

**How (decisions and assumptions)**
- **VGGT's `requirements.txt` is not installed on Colab**, because it pins an older torch and would replace Colab's CUDA build.
  We install only `huggingface_hub einops safetensors` and add the repo to `PYTHONPATH`.
- **Memory convention for Table 9:** the paper does not say whether its numbers include model weights. Its 1-frame value
  (1.88 GB) is close to the size of the aggregator's weights in bf16, so by default we **cast the weights to bf16** and log
  both `peak_mem_gb` (including weights) and `peak_activation_gb` (activations only). `--fp32-weights` gives the other variant.
- Timing uses 1 warm-up run plus the mean of 3 runs, with `cuda.synchronize()`.
- Tested locally without a GPU: all scripts compile; the PLY writer and the plot script were checked on fake data.
  **The GPU code (VGGT calls) has not been run yet.** It follows the public VGGT API and must be confirmed on Colab.
- Side result from that check: fitting the **paper's own** Table 9 for N ≥ 10 frames gives **time ∝ N^1.39** and
  **memory ∝ N^0.81**. Runtime grows faster than linearly because of global attention; memory stays roughly linear because
  FlashAttention never stores the N²-sized attention matrix. These are the reference exponents our run should match.
- First commit: `9d1e628`, on branch `main`, local only for now.

**What is left**
- [ ] **You:** create an empty GitHub repo (`3d-scene-reconstruction`, private is fine) and send me the URL, so I can add the remote and push.
- [ ] **You:** create a fine-grained GitHub token (this repo only, *Contents: read and write*) and store it as the Colab secret `GH_TOKEN`.
- [ ] **You:** open the notebook in Colab (*File → Open notebook → GitHub*), set `REPO_URL` once, choose an A100 or L4, and click *Run all*.
- [ ] Optional: put 5–20 photos of a room in `MyDrive/3dsr/data/my_room/`. Otherwise an example scene from the VGGT repo is used.
- [ ] **Me:** once the results are pushed, read `table9.csv`, `summary.json` and `fits.json`, compare them with the paper, and log the analysis here.
- [ ] Next: Phase 3 (ETH3D, Table 3) and Phase 4 (pose AUC@30 on a subset).
