# 3D Scene Reconstruction: Research and Engineering Portfolio

Target role: **Apple Internship, 3D Scene Reconstruction (ARKit team, VPG, Munich)**, role no. 200696618-1731.

> The team builds real-time 3D scene understanding for iOS and visionOS. It also owns the pipeline
> that generates training and benchmark data for ARKit. Keywords in the posting: *generative,
> feed-forward and foundation models, video understanding, world models, 3D geometry*.

This repo holds four projects. Each one covers part of the posting:

| # | Project | Type | Posting keyword it covers |
|---|---------|------|----------------------------|
| 1 | **VGGT**: reproduce it and add metric scale | Research | feed-forward and foundation models, 3D geometry |
| 2 | **Difix3D+**: reproduce it and add confidence-aware fixing | Research | generative models |
| 3 | **Depth Pro 2** (Apple): reproduce it | Research | video understanding, Apple's own stack |
| 4 | **Trompe-l'œil**: a world-locked AR translator | Engineering | ARKit product thinking, real time, on device |

The projects share one thread. All of them rely on **metric, temporally stable, multi-view
consistent geometry**, and all of them are tested on **ARKitScenes**, the dataset that ARKit's
own data pipeline produced.

```
            Depth Pro 2 (metric depth, video)
                     │  metric prior
                     ▼
 images ──► VGGT (+ metric scale) ──► poses, point maps, confidence
                     │                         │
                     ▼                         ▼
           3DGS / renders ──► Difix3D+ (confidence-aware) ──► clean novel views
                     │
                     ▼
     Trompe-l'œil: planes + poses + depth  →  world-locked translated text
```

---

## Compute plan: Google Colab only

- No local GPU. All work runs in Colab notebooks under `notebooks/`.
- Use **A100** when it is available and **L4** otherwise. Avoid T4 for VGGT and Difix (VRAM).
- Rules for working within Colab:
  - Store datasets and checkpoints on Google Drive (`/content/drive/MyDrive/3dsr/`). Never re-download them every session.
  - Save checkpoints every N steps, because sessions disconnect.
  - Use **inference, evaluation, adapters/LoRA or training-free methods only**. Do not train foundation models from scratch.
  - Work on small, fixed subsets (for example 20 ARKitScenes validation scenes) so results are reproducible and cheap.

---

## Project 1: VGGT, reproduced and extended with metric scale

**Paper:** *VGGT: Visual Geometry Grounded Transformer* (Wang et al., CVPR 2025 Best Paper). Code: `facebookresearch/vggt`.

### 1a. Reproduce
- [ ] Run inference on a Colab L4 or A100: camera poses, depth, point maps, tracks.
- [ ] Reproduce **one camera pose table** (CO3Dv2 or RealEstate10K subset) and **one point map / depth table**
      (7-Scenes or ETH3D). Report my numbers next to the paper's and explain any difference.
- [ ] Test the method on **ARKitScenes**, using ARKit poses and LiDAR depth as reference.
- [ ] Measure runtime and peak memory against the number of frames. This shows the quadratic cost of global attention.

### 1b. Gap: VGGT has no metric scale and cannot use sensors
**Problem.** VGGT works from RGB only and is scale-ambiguous. Its outputs are normalized, so
evaluations rely on per-sequence scale alignment. A recent study reports that RGB-only scale error
stays large even when the aligned depth looks accurate
([Deep Prior Learning for Embodied Perception](https://arxiv.org/pdf/2610.05531)). An iPhone has
**LiDAR depth, VIO poses and a metric depth network** (Depth Pro 2), so this is the gap that matters for ARKit.

**My approach: Metric-VGGT**, a lightweight conditioning of the frozen VGGT on metric cues.
1. **Training-free baseline:** fit one scale per sequence with a robust median against Depth Pro 2 or LiDAR depth.
2. **Learned:** a small *depth-prompt adapter*. A shallow conv encoder turns the sparse or low-resolution
   depth (ARKit LiDAR is 256×192) into tokens, which are added to VGGT's frame tokens through a zero-initialized
   projection (in the style of ControlNet). Train the adapter and the heads with LoRA on an ARKitScenes training subset.
3. **Optional:** add ARKit poses as extra conditioning, and test robustness when depth is missing or noisy.

**Evaluation:** absolute (not scale-aligned) depth AbsRel and δ<1.25, Chamfer distance, and metric
ATE/RPE on ARKitScenes and 7-Scenes. Compare:
- VGGT with per-sequence alignment (oracle);
- VGGT plus the median scale baseline;
- Metric-VGGT;
- metric feed-forward methods such as MapAnything and AMB3R.

**Related work to cite and compare against:** MapAnything (multimodal inputs), AMB3R (metric
feed-forward), and for streaming: StreamVGGT (ICLR 2026), OVGGT, StreamCacheVGGT.

---

## Project 2: Difix3D+, reproduced and extended with confidence-aware fixing

**Paper:** *Difix3D+: Improving 3D Reconstructions with Single-Step Diffusion Models* (Wu et al., NVIDIA, CVPR 2025).
arXiv: 2503.01774. The model is a single-step diffusion model (SD-Turbo based) that removes artifacts from
NeRF and 3DGS renders, and its fixes are distilled back into the 3D representation.

### 2a. Reproduce
- [ ] Run the pretrained Difix on 3DGS renders of DL3DV / Nerfbusters scenes. Report PSNR, SSIM, LPIPS and FID against the paper.
- [ ] Reproduce the **Difix3D+ progressive distillation loop** on 1–2 scenes (gsplat on a Colab A100).

### 2b. Gap: Difix hallucinates in regions with no geometry and breaks consistency across views
Known limitations:
- The original paper says quality is capped by the base reconstruction, and the method fails where reconstruction fails.
- Follow-up papers report that it does not produce plausible content in occluded or missing regions, does not
  repair geometry-distorted Gaussians, and is not consistent across views
  ([GSFixer](https://arxiv.org/pdf/2508.09667), [FixingGS](https://arxiv.org/pdf/2509.18759), [FreeFix](https://arxiv.org/html/2601.20857)).
- Fixing is applied uniformly to every pixel, so Difix can also "fix" correct pixels.

**My approach: Confidence-gated Difix for feed-forward indoor reconstruction.**
1. Build the 3D scene with VGGT and feed-forward 3DGS (for example AnySplat), with **no per-scene optimization**.
   This is the setting ARKit cares about.
2. Render a **per-pixel confidence or coverage map**, from VGGT confidence, Gaussian opacity
   accumulation and the number of views each surface is seen in.
3. **Training-free:** blend the Difix output with the render in latent space, gated by that confidence,
   so pixels the model is sure about stay unchanged and only low-confidence regions are regenerated.
4. **Learned (LoRA):** give Difix the confidence map as an extra input channel and fine-tune on ARKitScenes and DL3DV pairs.
5. **Consistency:** reproject the fixed views through VGGT depth and penalize disagreement between views.

**Evaluation:** PSNR, SSIM, LPIPS on held-out views, plus **a multi-view consistency metric** (reprojection
error between fixed neighboring views) and a **hallucination rate** in regions that were already correct.

**Prior work to differentiate from:** [ConFixGS](https://arxiv.org/pdf/2605.09688) uses confidence-aware fixing
for feed-forward 3DGS in **driving** scenes. My version targets **indoor, handheld, ARKit-style** captures, uses
VGGT confidence, and evaluates consistency across views. Also relevant: [ViPFixer](https://arxiv.org/pdf/2612.09748),
which fixes renders with video diffusion.

---

## Project 3: Depth Pro 2, Apple's paper, reproduced

**Paper:** *Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth* (Hu, ..., Koltun; Apple, arXiv 2611.26603, Nov 2026).
Code: [`apple-aiml-research/ml-depth-pro-2`](https://github.com/apple-aiml-research/ml-depth-pro-2) · [Project page](https://apple-aiml-research.github.io/ml-depth-pro-2/)

**Why this paper:**
- It is from Apple and one month old.
- It covers **metric depth on video with temporal consistency**, which is the core of video understanding
  for on-device AR.
- It ships with Core ML exports.
- It directly feeds Project 1 (metric prior) and Project 4 (stable depth for anchoring).
- **Backup choice:** [SHARP](https://github.com/apple/ml-sharp), single image to metric 3DGS in under 1 second
  (Apple, arXiv 2512.10685).

**Plan:**
- [ ] Run all four model sizes on Colab. Reproduce **one image table and one video table**
      (Boundary-F1 for sharpness, jitter for temporal consistency).
- [ ] Evaluate on **ARKitScenes video against LiDAR ground truth**. This test is not in the paper.
- [ ] Measure speed against accuracy across model sizes. If a Mac is available, profile the Core ML models on Apple silicon.
- [ ] Small extension (optional): *Depth Pro 2 + sparse LiDAR*, a light completion or scale correction head,
      for when an ARKit device has LiDAR. Check whether it reduces long-range metric error.

---

## Project 4: Trompe-l'œil, a world-locked AR translator

> *Translate the world, not the screenshot.*

### The idea
Point your phone at a street sign, a menu or a poster. The original text **disappears from the
surface** and the translation appears **painted on the object itself**: correct perspective,
font size, color and lighting. It stays **locked to the world** as you walk around, as if the sign
had always been written in your language.

### The gap: what already exists and what is missing
I first assumed Google Lens hides the original text behind a solid block. That is out of date:
Google announced **AR Translate** in 2022, which rebuilds the background behind translated text with
Magic-Eraser-style inpainting ([9to5Google](https://9to5google.com/2022/12/05/google-lens-translate-camera/),
[TechCrunch](https://techcrunch.com/2022/09/28/google-turns-to-machine-learning-to-advance-translation-of-text-out-in-the-real-world/)),
although independent tests found the results imperfect. So the real differences are these:

| | Google Lens and similar apps | **Trompe-l'œil** |
|---|---|---|
| Representation | 2D, works on each frame or a frozen frame | **3D: text belongs to a plane in the world** |
| Text removal | Inpainting on each frame | **Inpaint once in rectified (fronto-parallel) texture space**, reused from every viewpoint |
| Stability | Flicker and jitter as the camera moves | **World-locked** through ARKit anchors, so it stays stable across frames |
| Geometry | Ignores the surface | Uses plane pose and depth, so it handles perspective, curved signs (optional) and occlusion |
| Style | Generic font on the background | Matches color, size and weight; the surface lighting is kept |

Research context: video scene text editing is still unsolved. On the NeurIPS 2026 benchmark
[ViTeX-Bench](https://neurips.cc/virtual/2026/poster/139184), every leading model either
flickers, drifts, or fails to make the edit. Working in 3D avoids the temporal problem by
construction: the edit is made once, on the surface, and rendered from every viewpoint.

### Pipeline
```
ARKit session (RGB + LiDAR/depth + 6-DoF pose + plane detection)
   │
   ├─ 1. Detect & read text ......... Vision framework (VNRecognizeTextRequest)
   ├─ 2. Lift to 3D ................. raycast text box corners → plane anchor (ARAnchor)
   ├─ 3. Rectify .................... homography → fronto-parallel texture of the sign
   ├─ 4. Understand & translate ..... Apple Translation framework (on-device), with context from
   │                                  the whole sign / menu, not word by word
   ├─ 5. Erase ...................... text mask → inpainting (LaMa → Core ML) in rectified space
   ├─ 6. Re-typeset ................. fit translated string into the box: font size, color, weight
   ├─ 7. Relight & render ........... RealityKit textured quad on the anchor; keep surface shading
   └─ 8. Track & refine ............. multi-view: improve texture as more views arrive; handle occlusion
                                      with scene depth
```

### Milestones
- [ ] **M0: Python prototype on Colab.** Use recorded video plus ARKitScenes poses and depth. Detect text → homography →
      inpaint → re-render → reproject into every frame. This gives a demo video without an iPhone.
- [ ] **M1: iOS MVP.** Static signs on planes; Vision + Translation + LaMa Core ML + RealityKit.
- [ ] **M2: Quality.** Style matching (color and size), shading kept, occlusion handled with scene depth.
- [ ] **M3: Robustness.** Curved surfaces (fit a cylinder), multiple signs, moving camera, low light. Measure FPS and latency on device.
- [ ] **M4: Evaluation.** Temporal stability (flicker metric), compared with per-frame 2D inpainting and with Lens; a user study with 5–10 people.

> **Requirements:** M1+ needs a **Mac with Xcode and an iPhone** (ideally Pro, with LiDAR, but plane detection works without it).
> Without them, M0 is still a strong demo.

---

## Timeline (starting Dec 29, 2026)

| Weeks | Work |
|-------|------|
| **Now** | **Apply.** The posting is from Nov 26, 2026 and hiring is rolling. Link this repo in the CV and mark the projects as in progress. |
| 1–2 | VGGT reproduction, ARKitScenes evaluation harness (shared by every project) |
| 2–3 | Depth Pro 2 reproduction and ARKitScenes video evaluation |
| 3–6 | Metric-VGGT (Project 1b) |
| 5–8 | Difix3D+ reproduction and confidence-gated fixing (Project 2b) |
| 4–10 | Trompe-l'œil M0 → M2, in parallel (engineering breaks between research blocks) |
| 9–10 | Write-ups: a short technical report for each research project (arXiv / CVPR-ICCV workshop) and a demo video |

## Repo layout (planned)
```
.
├── README.md
├── common/            # ARKitScenes loader, metrics (AbsRel, δ, Chamfer, ATE/RPE, PSNR/LPIPS, jitter)
├── notebooks/         # Colab notebooks, one per experiment
├── vggt_metric/       # Project 1
├── difix_conf/        # Project 2
├── depthpro2_eval/    # Project 3
├── trompe_loeil/
│   ├── prototype/     # Python M0
│   └── ios/           # Swift / ARKit / RealityKit app
└── reports/           # results tables, figures, technical reports
```

## Interview preparation checklist
- [ ] Multi-view geometry: epipolar geometry, essential and fundamental matrices, PnP, triangulation, bundle adjustment
- [ ] SLAM and VIO basics (how ARKit tracks), TSDF fusion, meshing
- [ ] NeRF vs. 3DGS vs. feed-forward reconstruction (DUSt3R → MASt3R → VGGT → π³ / MapAnything)
- [ ] Diffusion models: DDPM, latent diffusion, single-step distillation, video diffusion and world models
- [ ] Apple's work: Depth Pro / Depth Pro 2, SHARP, Matrix3D, FineRecon, ARKitScenes, World-Consistent Video Diffusion
- [ ] PyTorch coding and a clear 3-minute pitch for each project

## References
- VGGT: Wang et al., CVPR 2025. `github.com/facebookresearch/vggt`
- Difix3D+: Wu et al., CVPR 2025. [arXiv 2503.01774](https://arxiv.org/abs/2503.01774)
- Depth Pro 2: Apple, 2026. [arXiv 2611.26603](https://arxiv.org/abs/2611.26603)
- SHARP: Apple, 2025. [arXiv 2512.10685](https://arxiv.org/abs/2512.10685) · [code](https://github.com/apple/ml-sharp)
- ARKitScenes: Apple, NeurIPS 2021 Datasets. [arXiv 2111.08897](https://arxiv.org/abs/2111.08897)
- FineRecon: Apple, ICCV 2023. [page](https://machinelearning.apple.com/research/finerecon)
- World-Consistent Video Diffusion: Apple, CVPR 2025. [page](https://machinelearning.apple.com/research/world-consistent)
- Streaming: StreamVGGT (ICLR 2026), [OVGGT](https://arxiv.org/abs/2603.05959), [StreamCacheVGGT](https://arxiv.org/pdf/2604.15237)
- Difix follow-ups: [GSFixer](https://arxiv.org/pdf/2508.09667), [FixingGS](https://arxiv.org/pdf/2509.18759), [FreeFix](https://arxiv.org/html/2601.20857), [ConFixGS](https://arxiv.org/pdf/2605.09688), [ViPFixer](https://arxiv.org/pdf/2612.09748)
- Video text editing: [ViTeX-Bench](https://neurips.cc/virtual/2026/poster/139184) (NeurIPS 2026)
