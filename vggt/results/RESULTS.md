# VGGT Reproduction: Results

Run 1: 2026-12-29 · **NVIDIA L4 (24 GB)** · bf16 · torch 2.14.1 · VGGT commit `a288dd0` · model `facebook/VGGT-1B`.
The paper's numbers come from a single **H100** with FlashAttention-3.

---

## 1. Table 9: runtime and peak memory of the backbone vs. number of frames (336×518)

| Frames | Time, ours (L4) [s] | Time, paper (H100) [s] | Ratio | Memory, ours [GB] | Memory, paper [GB] |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.107 | 0.04 | 2.7× | 1.89 | 1.88 |
| 2 | 0.145 | 0.05 | 2.9× | 1.95 | 2.07 |
| 4 | 0.286 | 0.07 | 4.1× | 2.07 | 2.45 |
| 8 | 0.652 | 0.11 | 5.9× | 2.32 | 3.23 |
| 10 | 0.884 | 0.14 | 6.3× | 2.44 | 3.63 |
| 20 | 2.197 | 0.31 | 7.1× | 3.05 | 5.58 |
| 50 | 7.439 | 1.04 | 7.2× | 4.89 | 11.41 |
| 100 | 21.805 | 3.12 | 7.0× | 7.94 | 21.15 |
| 200 | 71.411 | 8.75 | 8.2× | **14.06** | **40.63** |

![Table 9](phase2_table9/table9.png)

### Findings

**Runtime: reproduced. Same scaling, about 7–8× slower in absolute time on an L4.**
- **Power-law exponent for N ≥ 10:** ours is t ∝ N^1.45, the paper's is N^1.39. The growth rates match.
- **Why it is slower:** at large N the slowdown settles at **7–8×**, about the gap in peak bf16 tensor throughput between
  an H100 and an L4. That is what a compute-bound workload should show. At small N the ratio is lower (2.7×) because fixed
  overheads, not compute, dominate.
- **A linear + quadratic model** (t = aN + bN², fitted for N ≥ 10) shows where the cost goes:

  | | Quadratic share at 20 frames | at 100 | at 200 | Frames where quadratic = linear |
  |---|---|---|---|---|
  | Ours (L4, PyTorch SDPA) | 26% | 64% | 78% | **N ≈ 57** |
  | Paper (H100, FA3) | 15% | 46% | 63% | N ≈ 117 |

  The quadratic term is **global attention**. Without FlashAttention-3, it becomes the bottleneck about twice as early.
  → **This is the efficiency argument for the streaming / sparse-attention gap**: on hardware weaker than an H100,
  global attention dominates the cost from about 50 frames onward.

**Memory: about 3× lower than the paper, because the code has changed since the paper was published.**
- **At 1 frame both are 1.88–1.89 GB.** That is exactly the aggregator's 909M parameters in bf16 (909M × 2 bytes = 1.82 GB).
  So the paper also measured bf16 weights, and our measurement convention matches theirs.
- **Per extra frame:** we use **61 MB**, the paper reported **195 MB**.
- **Cause, found in the code:** a commit to VGGT on 2026-05-16 (message "cache") changed the aggregator so it **stores
  only the 4 layers the DPT head reads (4, 11, 17, 23)** instead of all 24. Each stored layer costs
  893 tokens × 2048 channels × 2 bytes = **3.7 MB per frame**, so storing 20 fewer layers saves about **73 MB per frame**,
  or about 15 GB at 200 frames.
- **This explains about 15 of the 26.6 GB gap at 200 frames.** The rest probably comes from the attention kernel or the
  precision of the stored tokens. *Not verified.* Checking it would mean re-running with the March 2025 code.
- **A practical consequence:** with the current code, **200 frames fit on a 24 GB L4**. The paper's numbers would suggest
  ~40 GB is needed.

---

## 2. Figures run (20 views of the "kitchen" LEGO scene from the VGGT examples)

Inference for 20 frames, including model loading: 38 s. Peak memory with all heads: 9.2 GB. 8 of 8 figures made.

| | |
|---|---|
| ![inputs](phase1_figures/fig01_inputs.png) | ![reconstruction](phase1_figures/fig02_reconstruction.png) |

**Reconstruction (fig02, fig03_orbit.gif).**
- The predicted cameras form a **ring around and above the object**, which matches how a 360° capture is taken.
  This is a plausible camera layout, recovered without any optimization.
- The bulldozer, the two table mats and the table edge are recovered as clean, separate surfaces.
- Sanity checks passed: the first camera's extrinsic is the identity, as the paper says it should be. The median depth is
  1.01 in normalized units, consistent with the normalization in paper Section 3.4. **These are not meters.**

![depth and confidence](phase1_figures/fig04_depth_confidence.png)

**Depth and confidence (fig04).**
- Depth is sharp on the object and smooth on the table.
- Confidence is **high on the table and the object**, and **low on the far background** (windows, shelves, plants) and on
  thin structures and object edges. This is exactly what the aleatoric-uncertainty loss should learn.

![head vs depth+cam](phase1_figures/fig05_head_vs_depthcam.png)

**Point-map head vs. depth + camera (fig05).**
- The two branches **agree almost everywhere**: the median disagreement is **0.4% of the scene size**.
  Disagreement is concentrated **only on the far, low-confidence background**, where the rightmost histogram bin collects
  everything clipped at ≥ 0.2.
- After keeping the 50% most confident points, **the bulldozer is missing from the point-map head's cloud** but present in the
  depth + camera cloud. The point-map head is *less confident* on the object than the depth head is.
- Qualitatively, this is consistent with the paper's finding that depth + camera is the better branch (Table 3).
  **The accuracy comparison itself needs ground truth: that is Phase 3 (ETH3D).**

![confidence filter](phase1_figures/fig06_confidence_filter.png)

**Confidence filtering (fig06).**
- Keeping 100% of points produces floaters, scattered far-away points from the background.
- Keeping 50% gives a clean scene.
- Keeping 20% starts **removing parts of the object**: the dark tracks and thin parts disappear.
- **Takeaway:** the confidence threshold trades completeness against accuracy. This matters for Project 2 (Difix): the
  low-confidence regions are exactly the ones a diffusion model would need to repair.

![single view](phase1_figures/fig07_single_view.png)

**Single-view reconstruction (fig07).** The input is the repo's example image, whose filename says the model was "never trained on
single image or cartoon". The depth layering is plausible (character → bench → plants), and the 3D has the right shape:
a qualitative reproduction of paper Fig. 3 and Fig. 7.

![tracks](phase1_figures/fig08_tracks.png)

**Tracking head (fig08).**
- 48 query points on frame 0 were followed across all 20 **unordered** frames. On average 55% of them were visible.
- Visibility follows the viewpoint as expected: 41/48 in frame 8, which is close to frame 0's view, and 14/48 in frames 14 and 19,
  which look from the opposite side.
- Points on the bulldozer and on the mat edges land on the matching structures in the other views. Qualitatively consistent
  with paper Fig. 5 (top). **No quantitative tracking metric yet.**

---

## 3. Status vs. the paper

| Paper result | Status |
|---|---|
| Table 9 (runtime and memory) | ✅ Reproduced on an L4. Runtime scaling matches; memory is lower because of a later code change (explained above) |
| Fig. 1 / 3 / 4 / 5-top / 7 (qualitative) | ✅ Reproduced (figures above) |
| Table 3 (ETH3D point maps) | ⏭ Next: Phase 3 |
| Table 2 (DTU), Table 1 (poses, subset), Table 10 (IMC) | ⏭ Planned |
| Tables 5–8 (ablations and fine-tuning) | ❌ Out of scope: they require retraining (see the reading guide) |
