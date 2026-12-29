"""Phase 2: reproduce VGGT Table 9 (runtime and peak GPU memory of the feature backbone vs. #frames).

Paper setup: aggregator (feature backbone) only, images 336x518, single H100, FlashAttention-3.
We cannot match the hardware, so we record everything needed to interpret the difference.

Two memory numbers are logged:
  * peak_mem_gb           = torch.cuda.max_memory_allocated() during the forward (includes weights)
  * peak_activation_gb    = peak_mem_gb - memory already allocated before the forward (weights etc.)
The paper does not state which one it reports; at 1 frame it reports 1.88 GB, which is close to the
bf16 weight size of the aggregator, so we compare with peak_mem_gb using bf16 weights (default).

Usage (Colab):
  python vggt/scripts/bench_table9.py --out vggt/results/phase2_table9
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from utils import env_info, pick_dtype, save_json  # noqa: E402

from vggt.models.vggt import VGGT  # noqa: E402

PAPER_TABLE9 = {  # frames: (time_s, mem_gb) -- VGGT paper, Table 9, H100 + FA3, 336x518
    1: (0.04, 1.88), 2: (0.05, 2.07), 4: (0.07, 2.45), 8: (0.11, 3.23), 10: (0.14, 3.63),
    20: (0.31, 5.58), 50: (1.04, 11.41), 100: (3.12, 21.15), 200: (8.75, 40.63),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=list(PAPER_TABLE9))
    ap.add_argument("--height", type=int, default=336)
    ap.add_argument("--width", type=int, default=518)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--fp32-weights", action="store_true",
                    help="keep fp32 weights and only autocast (default: cast aggregator weights to bf16/fp16)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device, dtype = "cuda", pick_dtype()
    model = VGGT.from_pretrained("facebook/VGGT-1B").eval()
    backbone = model.aggregator.to(device)
    if not args.fp32_weights:
        backbone = backbone.to(dtype)
    del model  # heads are not part of Table 9
    torch.cuda.empty_cache()
    n_params = sum(p.numel() for p in backbone.parameters())

    rows = []
    for n in sorted(args.frames):
        x = torch.rand(1, n, 3, args.height, args.width, device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                backbone(x)  # warm-up
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(args.repeats):
                    out = backbone(x)
                    del out
                torch.cuda.synchronize()
            t = (time.time() - t0) / args.repeats
            peak = torch.cuda.max_memory_allocated()
            row = dict(frames=n, time_s=round(t, 3), peak_mem_gb=round(peak / 1e9, 2),
                       peak_activation_gb=round((peak - base) / 1e9, 2), status="ok")
        except torch.cuda.OutOfMemoryError:
            row = dict(frames=n, time_s=None, peak_mem_gb=None, peak_activation_gb=None, status="OOM")
        paper_t, paper_m = PAPER_TABLE9.get(n, (None, None))
        row.update(paper_time_s=paper_t, paper_mem_gb=paper_m)
        rows.append(row)
        print(row, flush=True)
        del x
        if row["status"] == "OOM":
            break  # more frames will also OOM

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "table9.csv"), index=False)
    save_json({"args": vars(args), "dtype": str(dtype), "aggregator_params": n_params,
               "env": env_info()}, os.path.join(args.out, "meta.json"))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
