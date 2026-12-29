# Project Log

Newest entries at the top. Each entry records **what was done**, **how it was done** and **what is left**.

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
