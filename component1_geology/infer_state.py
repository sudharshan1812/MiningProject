#!/usr/bin/env python3
"""Inference on the VOLVE feature matrix (predictions.csv).

1. reads the engineered feature columns
2. loads the trained booster (xgboost_lithology.json) + class codes
3. predicts rock type for every row
4. merges hardness_lookup.csv -> Geo-Mechanical State Vector
5. appends custom inputs (--custom "v1,...,v65") and demo inputs
   (--demo N, sampled from train.csv) to predictions.csv
6. reports classification metrics against TRUE_LITHOLOGY

Usage:
  .venv/bin/python infer_state.py
  .venv/bin/python infer_state.py --demo 5
  .venv/bin/python infer_state.py --custom "3.1,2.6,0.18,...,65.0"
"""
import argparse
import csv
import json
import os
import random

import numpy as np
import xgboost as xgb

LAS_DIR = os.path.dirname(os.path.abspath(__file__))
FORCE_CODES = {
    30000: "Sandstone", 65030: "Sandstone/Shale", 65000: "Shale",
    80000: "Marl", 74000: "Dolomite", 70000: "Limestone", 70032: "Chalk",
    88000: "Halite", 86000: "Anhydrite", 99000: "Tuff", 90000: "Coal",
    93000: "Basement",
}
LOOKUP_KEY = {
    30000: "Sandstone", 65030: "Siliciclastic", 65000: "Shale",
    80000: "Marl", 74000: "Dolostone", 70000: "Limestone", 70032: "Chalk",
    88000: "Chemical", 86000: "Gypsum", 99000: "Tuff (Unwelded)",
    90000: "Coal", 93000: "Plutonic",
}
FALLBACK = dict(Mean=40.0, Std=13.0, Median=40.0)
KNOWN = {"TRUE_LITHOLOGY", "PREDICTED_LITHOLOGY",
         "HARDNESS_MEAN", "HARDNESS_STD", "HARDNESS_MEDIAN"}


def load_booster():
    bst = xgb.Booster()
    bst.load_model(os.path.join(LAS_DIR, "xgboost_lithology.json"))
    with open(os.path.join(LAS_DIR, "lithology_codes.json")) as f:
        codes = json.load(f)
    return bst, [int(c) for c in codes]


def read_features(path, drop=()):
    with open(path) as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    ftr = [c for c in hdr if c not in KNOWN and c not in drop]
    xi = [hdr.index(c) for c in ftr]
    X = np.array([[float(r[i]) for i in xi] for r in rows[1:]], dtype=float)
    return ftr, X


def rock_code(bst, codes, X):
    return [codes[i] for i in bst.predict(xgb.DMatrix(X)).astype(int)]


def rock_name(bst, codes, X):
    return [FORCE_CODES.get(c, str(c)) for c in rock_code(bst, codes, X)]


def hardness_table():
    with open(os.path.join(LAS_DIR, "hardness_lookup.csv")) as f:
        return {r["Lithologic group"]: r for r in csv.DictReader(f)}


def metrics(true_names, pred_names):
    classes = sorted(set(true_names))
    acc = sum(a == b for a, b in zip(true_names, pred_names)) / len(true_names)
    print(f"accuracy: {acc:.4f}  (n={len(true_names)})")
    print(f"  {'class':<18} {'prec':>7} {'rec':>7} {'f1':>7} {'n':>6}")
    for c in classes:
        tp = sum(a == c and b == c for a, b in zip(true_names, pred_names))
        fp = sum(a != c and b == c for a, b in zip(true_names, pred_names))
        fn = sum(a == c and b != c for a, b in zip(true_names, pred_names))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print(f"  {c:<18} {prec:7.3f} {rec:7.3f} {f1:7.3f} {tp + fn:6d}")


def append_state(path, fieldnames, states):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writerows(states)


def main():
    ap = argparse.ArgumentParser(description="VOLVE geo-mechanical state inference")
    ap.add_argument("--file", default="predictions.csv")
    ap.add_argument("--demo", type=int, default=0, help="sample N rows from train.csv, predict, append")
    ap.add_argument("--custom", action="append", default=[], help="comma-separated feature vector")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bst, codes = load_booster()
    hard = hardness_table()

    ftr, X = read_features(os.path.join(LAS_DIR, args.file))
    with open(os.path.join(LAS_DIR, args.file)) as f:
        rows = list(csv.DictReader(f))
    true = [r.get("TRUE_LITHOLOGY") for r in rows]
    pred = rock_name(bst, codes, X)
    metrics([t for t, p in zip(true, pred) if t],
            [p for t, p in zip(true, pred) if t])

    fieldnames = ftr + ["TRUE_LITHOLOGY", "PREDICTED_LITHOLOGY",
                        "HARDNESS_MEAN", "HARDNESS_STD", "HARDNESS_MEDIAN"]
    out = os.path.join(LAS_DIR, args.file)

    states = []
    for v in args.custom:
        vals = [float(x) for x in v.split(",")]
        if len(vals) != len(ftr):
            print(f"custom input has {len(vals)} values, expected {len(ftr)}; skipped")
            continue
        code = rock_code(bst, codes, np.array([vals]))[0]
        name = FORCE_CODES.get(code, str(code))
        st = hard.get(LOOKUP_KEY.get(code, ""), FALLBACK)
        state = dict(zip(ftr, vals))
        state.update(TRUE_LITHOLOGY="", PREDICTED_LITHOLOGY=name,
                     HARDNESS_MEAN=st["Mean"], HARDNESS_STD=st["Std"],
                     HARDNESS_MEDIAN=st["Median"])
        states.append(state)
        print(f"custom -> {name}  hardness {st['Mean']} +/- {st['Std']}")

    if args.demo:
        # picks 'n' unlabeled rows per class from held-out test.csv, shows the
        # true class afterward; strength/drillability have no source data, blank.
        with open(os.path.join(LAS_DIR, "test.csv")) as f:
            rows = list(csv.DictReader(f))
        _, Xte = read_features(os.path.join(LAS_DIR, "test.csv"), drop=("LITHOLOGY",))
        per_class = {}
        for r, row in zip(Xte, rows):
            per_class.setdefault(row["LITHOLOGY"], []).append(r)
        for c, vecs in per_class.items():
            for rowvec in vecs[:args.demo]:
                code = rock_code(bst, codes, rowvec.reshape(1, -1))[0]
                pred = FORCE_CODES.get(code, str(code))
                true = FORCE_CODES.get(int(float(c)), str(c))
                st = hard.get(LOOKUP_KEY.get(code, ""), FALLBACK)
                state = dict(zip(ftr, [float(v) for v in rowvec]))
                state.update({"TRUE_LITHOLOGY": true, "PREDICTED_LITHOLOGY": pred,
                              "HARDNESS_MEAN": st["Mean"], "HARDNESS_STD": st["Std"],
                              "HARDNESS_MEDIAN": st["Median"]})
                states.append(state)
                print(f"true {true:<18} pred {pred:<18} hardness {float(st['Mean']):>6.2f} {float(st['Std']):>5.2f}")
        print(f"appended {len(states)} demo/custom state vectors")
        append_state(out, fieldnames, states)


if __name__ == "__main__":
    main()