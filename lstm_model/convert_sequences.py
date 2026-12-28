#!/usr/bin/env python3
"""Convert EQUINOR VOLVE LAS -> LSTM sequence train/test splits.

Per well (depth-ordered):
  VP, AI, RDEP/RXO, RDEP/RMED, RHOB/NPHI, GR/RHOB
  <curve>_MA/_SD (rolling window 5) and <curve>_GRAD for every feature
Then windows of W consecutive engineered feature vectors. The label is the
lithology of the LAST row in the window. Feeding the same engineered context
as XGBoost is what lets the LSTM match the tree.
"""
import glob
import os

import numpy as np

LAS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "component1_geology")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["GR", "RHOB", "NPHI", "PEF", "RDEP", "RMED", "RSHA", "RXO", "SP", "DTC"]
LITH = "FORCE_2020_LITHOFACIES_LITHOLOGY"
NULL = -999.25
WIN = 5          # rolling stats window (same as XGBoost convert)
SEQ = 20         # LSTM sequence length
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
    c = {name: pre[:, i] for i, name in enumerate(FEATURES)}
    c["VP"] = 304800.0 / c["DTC"]
    c["AI"] = c["RHOB"] * c["VP"]
    c["RDEP_RXO"] = c["RDEP"] / c["RXO"]
    c["RDEP_RMED"] = c["RDEP"] / c["RMED"]
    c["RHOB_NPHI"] = c["RHOB"] / c["NPHI"]
    c["GR_RHOB"] = c["GR"] / c["RHOB"]
    cols = {}
    for k in list(c):
        vals = c[k]
        cols[k] = vals
        cols[k + "_MA"] = win_mean(vals, WIN)
        cols[k + "_SD"] = win_sd(vals, WIN)
        cols[k + "_GRAD"] = np.gradient(vals)
    hdr = sorted(cols)
    return np.column_stack([cols[k] for k in hdr]), hdr


def main():
    X, y, ftr = [], [], None
    for las in sorted(glob.glob(os.path.join(LAS_DIR, "*.las"))):
        curves, data = read_las(las)
        idx = {name: i for i, name in enumerate(curves)}
        if any(f not in idx for f in FEATURES + [LITH]):
            continue
        pre = np.array([[float(r[idx[f]]) for f in FEATURES] for r in data])
        lith = np.array([float(r[idx[LITH]]) for r in data])
        ok = (pre != NULL).all(axis=1) & (lith != NULL)
        pre, lith = pre[ok], lith[ok]
        if pre.shape[0] < max(WIN, SEQ):
            continue
        feat, hdr = engineer(pre)
        keep = np.isfinite(feat).all(axis=1)
        feat, lith = feat[keep], lith[keep]
        for i in range(0, feat.shape[0] - SEQ + 1):
            X.append(feat[i:i + SEQ])
            y.append(lith[i + SEQ - 1])
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X))
    X = np.stack(X)[idx].astype(np.float32)
    y = np.array(y)[idx].astype(int)
    n = int(len(X) * TRAIN_RATIO)
    Xtr, Xte, ytr, yte = X[:n], X[n:], y[:n], y[n:]
    # z-score per feature, fit on TRAIN only (LSTM is scale-sensitive)
    mu = Xtr.reshape(-1, Xtr.shape[2]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[2]).std(0)
    sd[sd == 0] = 1
    Xtr = ((Xtr - mu) / sd).astype(np.float32)
    Xte = ((Xte - mu) / sd).astype(np.float32)
    np.savez(os.path.join(OUT_DIR, "seq_train.npz"), X=Xtr, y=ytr)
    np.savez(os.path.join(OUT_DIR, "seq_test.npz"), X=Xte, y=yte)
    np.savez(os.path.join(OUT_DIR, "scale.npz"), mu=mu, sd=sd)
    print(f"seq_train.npz: {Xtr.shape} samples, {len(hdr)} engineered features")
    print(f"seq_test.npz: {Xte.shape} samples")
    with open(os.path.join(OUT_DIR, "feature_names.json"), "w") as f:
        json.dump(hdr, f)


if __name__ == "__main__":
    import json
    main()