#!/usr/bin/env python3
"""LEGACY - LightGBM probability-dump import bridge (superseded).

LightGBM is now trained and verified on this machine by
component1_geology_lightgbm/train_lightgbm.py; evaluate it with
`model_evaluation/evaluate_lithology_models.py lgbm` (same script as the
other three models). This script is kept only for reference and is disabled
while the on-disk artifact exists, because re-running it would recreate the
stale probs_lightgbm.npz and make plot_confusion_roc.py emit a duplicate
LightGBM entry (it globs probs_*.npz).
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_lithology_models import (  # noqa: E402
    OUT_DIR, metrics_from_probs, print_table, save,
)

SRC = "/home/gobi/Downloads/probs_lightgbm.npz"

# While the real LightGBM artifact exists, this legacy bridge is disabled so
# it cannot recreate the duplicate probs_lightgbm.npz.
ON_DISK_ARTIFACT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "component1_geology_lightgbm", "lightgbm_lithology.pkl")

EXPECTED_CODES = [30000, 65000, 65030, 70000, 70032, 74000, 80000, 90000, 99000]
EXPECTED_NAMES = ["Sandstone", "Shale", "Sandstone/Shale", "Limestone",
                  "Chalk", "Dolomite", "Marl", "Coal", "Tuff"]
EXPECTED_SUPPORTS = [4577, 18689, 3545, 1085, 182, 25, 960, 221, 174]


def drop_lightgbm_rows(summary_csv):
    """Remove any previous LightGBM row so re-runs don't duplicate it."""
    if not os.path.exists(summary_csv):
        return
    with open(summary_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    hdr = list(rows[0].keys()) if rows else None
    kept = [r for r in rows if r.get("model") != "LightGBM"]
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(kept)


def main():
    if os.path.exists(ON_DISK_ARTIFACT):
        raise SystemExit(
            "LEGACY BRIDGE DISABLED: LightGBM is now trained and verified on "
            "this machine (component1_geology_lightgbm/lightgbm_lithology.pkl). "
            "Run `model_evaluation/evaluate_lithology_models.py lgbm` instead.")
    d = np.load(SRC)
    proba = np.asarray(d["proba"], dtype=np.float64)
    y = np.asarray(d["true_class"], dtype=int)
    codes = [int(c) for c in d["codes"]]
    names = [str(n) for n in d["class_names"]]

    # --- validation against the shared test setup ---------------------
    assert len(y) == proba.shape[0] == 29458, "expected 29,458 test rows"
    assert proba.shape[1] == 9, "expected 9 classes"
    assert codes == EXPECTED_CODES, f"code order mismatch: {codes}"
    assert names == EXPECTED_NAMES, f"class-name order mismatch: {names}"
    assert np.allclose(proba.sum(1), 1.0, atol=1e-4), "probs not normalized"
    supports = np.bincount(y, minlength=9).tolist()
    assert supports == EXPECTED_SUPPORTS, f"class supports differ: {supports}"
    assert bool((proba.argmax(1) == d["pred_class"]).all()), \
        "argmax disagrees with pred_class"

    # --- 1. standard-format dump for the plotter -----------------------
    out_npz = os.path.join(OUT_DIR, "probs_lightgbm.npz")
    np.savez(out_npz, probs=proba, y=y,
             codes=np.asarray(codes, dtype=int), names=np.asarray(names),
             model="LightGBM")
    print(f"wrote {out_npz}: probs {proba.shape}  n={len(y)}  classes={len(codes)}")

    # --- 2. metrics + results json + summary / perclass csvs ------------
    res_json = os.path.join(OUT_DIR, "results_lightgbm.json")
    if os.path.exists(res_json):
        os.remove(res_json)
    drop_lightgbm_rows(os.path.join(OUT_DIR, "summary_all_models.csv"))

    m = metrics_from_probs(y, proba, codes, names)
    print_table("LightGBM", m)
    save("LightGBM", m)


if __name__ == "__main__":
    main()
