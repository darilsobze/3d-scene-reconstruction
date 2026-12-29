"""Plot our Table 9 reproduction against the paper (log-log) and fit power laws.

Usage: python vggt/scripts/plot_table9.py --csv vggt/results/phase2_table9/table9.csv
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def power_fit(x, y, min_x=10):
    """Fit y = a * x^k on the large-N regime (small N is dominated by fixed overheads)."""
    m = (x >= min_x) & np.isfinite(y)
    if m.sum() < 2:
        return None
    k, loga = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    return float(k), float(np.exp(loga))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    ok = df[df.status == "ok"]
    meta_path = os.path.join(os.path.dirname(args.csv), "meta.json")
    gpu = json.load(open(meta_path))["env"].get("gpu", "?") if os.path.exists(meta_path) else "?"

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fits = {}
    for ax, (col, pcol, label) in zip(axes, [("time_s", "paper_time_s", "Runtime [s]"),
                                             ("peak_mem_gb", "paper_mem_gb", "Peak memory [GB]")]):
        ax.loglog(df.frames, df[pcol], "o--", color="0.5", label="Paper (H100, FA3)")
        ax.loglog(ok.frames, ok[col], "o-", color="C0", label=f"Ours ({gpu})")
        ax.set_xlabel("# input frames")
        ax.set_ylabel(label)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fits[col] = {"ours": power_fit(ok.frames.values.astype(float), ok[col].values.astype(float)),
                     "paper": power_fit(df.frames.values.astype(float), df[pcol].values.astype(float))}
    fig.suptitle("VGGT Table 9 reproduction: aggregator, 336x518")
    fig.tight_layout()
    out_png = os.path.join(os.path.dirname(args.csv), "table9.png")
    fig.savefig(out_png, dpi=150)
    with open(os.path.join(os.path.dirname(args.csv), "fits.json"), "w") as f:
        json.dump(fits, f, indent=2)
    print("saved", out_png)
    print("power-law exponents (N>=10):", json.dumps(fits, indent=2))


if __name__ == "__main__":
    main()
