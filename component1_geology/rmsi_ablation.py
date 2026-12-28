#!/usr/bin/env python3
"""RMSI ablation: compares median/P75/P90/mean-based severity variants.

Each variant = min-max normalized statistic across the hardness KB:
  RMSI_med   (Median - min) / (max - min)     [current Component 1 default]
  RMSI_p75   (P75    - min) / (max - min)
  RMSI_p90   (P90    - min) / (max - min)
  RMSI_mean  (Mean   - min) / (max - min)
Writes rmsi_ablation.csv + a correlation matrix so you can pick the
equation once you know what Component 2 needs.
"""
import csv
import os

import numpy as np

LAS_DIR = os.path.dirname(os.path.abspath(__file__))
STATS = ["Median", "25th", "75th", "90th", "Mean"]
VARIANTS = [("RMSI_med", "Median"), ("RMSI_p75", "75th"),
            ("RMSI_p90", "90th"), ("RMSI_mean", "Mean")]
# rock stat names as stored in geological_state.csv
GSTAT = {"Median": "Rock_Median", "25th": "Rock_P25",
         "75th": "Rock_P75", "90th": "Rock_P90", "Mean": "Rock_Mean"}


def main():
    with open(os.path.join(LAS_DIR, "hardness_lookup.csv")) as f:
        hard = list(csv.DictReader(f))
    hdr = {s: [] for s in STATS}
    for r in hard:
        for s in STATS:
            hdr[s].append(float(r[s]))
    bounds = {s: (np.min(hdr[s]), np.max(hdr[s])) for s in STATS}

    with open(os.path.join(LAS_DIR, "geological_state.csv")) as f:
        gs = list(csv.DictReader(f))

    out = []
    for r in gs:
        row = {"Sample_ID": r["Sample_ID"], "Predicted_Lithology": r["Predicted_Lithology"]}
        for name, stat in VARIANTS:
            lo, hi = bounds[stat]
            row[name] = (float(r[GSTAT[stat]]) - lo) / (hi - lo)
        out.append(row)

    with open(os.path.join(LAS_DIR, "rmsi_ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Sample_ID", "Predicted_Lithology",
                                          "RMSI_med", "RMSI_p75", "RMSI_p90", "RMSI_mean"])
        w.writeheader()
        w.writerows(out)

    arr = np.array([[r[name] for name, _ in VARIANTS] for r in out])
    names = [n for n, _ in VARIANTS]
    corr = np.corrcoef(arr.T)
    print("pearson correlation between RMSI variants:")
    print("          " + "".join(f"{n[:8]:>9}" for n in names))
    for i, n in enumerate(names):
        print(f"{n[:8]:>9} " + "".join(f"{corr[i, j]:9.3f}" for j in range(len(names))))
    print("\nrange per variant:")
    for i, n in enumerate(names):
        print(f"  {n:<9} {arr[:, i].min():.3f} - {arr[:, i].max():.3f}   (std {arr[:, i].std():.3f})")
    print(f"\nwrote rmsi_ablation.csv: {len(out)} rows")


if __name__ == "__main__":
    main()
