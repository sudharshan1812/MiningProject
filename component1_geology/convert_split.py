#!/usr/bin/env python3
"""Convert EQUINOR VOLVE LAS -> engineered train/test CSVs (80/20).

Feature engineering per well (depth-ordered before the global shuffle):
  VP        = 304800 / DTC            (sonic velocity, ft/s)
  AI        = RHOB * VP               (acoustic impedance)
  RDEP/RXO, RDEP/RMED, RHOB/NPHI, GR/RHOB   (elastic/porosity ratios)
  <curve>_MA, <curve>_SD              (rolling statistics, window from N)
  <curve>_GRAD                        (per-sample gradient along depth)

Only rows with all 10 base curves, the lithology label, and a complete
rolling window survive.
"""
import csv
import glob
import os
import random

import numpy as np

LAS_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["GR", "RHOB", "NPHI", "PEF", "RDEP", "RMED", "RSHA", "RXO", "SP", "DTC"]
LITH = "FORCE_2020_LITHOFACIES_LITHOLOGY"
NULL = -999.25
WIN = 5
TRAIN_RATIO = 0.8
SEED = 42


def read_las(path):
    curves, rows = [], []
    section = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("~"):
                section = line[1:].lower()
            elif section == "curve" and not line.startswith("#"):
                curves.append(line.split()[0].split(".")[0].upper())
            elif section == "ascii" and line:
                vals = line.split()
                if len(vals) == len(curves):
                    rows.append(vals)
    return curves, rows


def win_mean(a, w):
    out = np.full(a.size, np.nan)
    if a.size < w:
        return out
    cum = np.concatenate([[0.0], np.cumsum(a)])
    out[w - 1:] = (cum[w:] - cum[:-w]) / w
    return out


def win_sd(a, w):
    out = np.full(a.size, np.nan)
    if a.size < w:
        return out
    m = win_mean(a, w)
    cum2 = np.concatenate([[0.0], np.cumsum(a * a)])
    e2 = (cum2[w:] - cum2[:-w]) / w
    m2 = m[w - 1:] ** 2
    out[w - 1:] = np.sqrt(np.maximum(e2 - m2, 0))
    return out


def engineer(pre):
    """pre: (n, 10) clean base curves in depth order -> dict of derived columns."""
    c = {name: pre[:, i] for i, name in enumerate(FEATURES)}
    vp = 304800.0 / c["DTC"]
    c["VP"] = vp
    c["AI"] = c["RHOB"] * vp
    c["RDEP_RXO"] = c["RDEP"] / c["RXO"]
    c["RDEP_RMED"] = c["RDEP"] / c["RMED"]
    c["RHOB_NPHI"] = c["RHOB"] / c["NPHI"]
    c["GR_RHOB"] = c["GR"] / c["RHOB"]
    names = list(c)
    cols = {}
    for k in names:
        vals = c[k]
        cols[k] = vals
        cols[k + "_MA"] = win_mean(vals, WIN)
        cols[k + "_SD"] = win_sd(vals, WIN)
        cols[k + "_GRAD"] = np.gradient(vals)
    return cols


def main():
    random.seed(SEED)
    all_rows = []
    for las in sorted(glob.glob(os.path.join(LAS_DIR, "*.las"))):
        curves, data = read_las(las)
        idx = {name: i for i, name in enumerate(curves)}
        missing = [f for f in FEATURES + [LITH] if f not in idx]
        if missing:
            continue
        pre = np.array([[float(r[idx[f]]) for f in FEATURES] for r in data])
        lith = np.array([float(r[idx[LITH]]) for r in data])
        ok = (pre != NULL).all(axis=1) & (lith != NULL)
        pre, lith = pre[ok], lith[ok]
        if pre.shape[0] < WIN:
            continue
        cols = engineer(pre)
        keep = np.ones(pre.shape[0], bool)
        for k, v in cols.items():
            keep &= np.isfinite(v)
        for i in np.where(keep)[0]:
            row = [float(cols[k][i]) for k in sorted(cols)]
            row.append(float(lith[i]))
            all_rows.append(row)
    random.shuffle(all_rows)
    hdr = sorted(cols) + ["LITHOLOGY"]
    n = int(len(all_rows) * TRAIN_RATIO)
    for name, part in (("train.csv", all_rows[:n]), ("test.csv", all_rows[n:])):
        with open(os.path.join(LAS_DIR, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(part)
        print(f"{name}: {len(part)} rows x {len(hdr)} cols")


if __name__ == "__main__":
    main()