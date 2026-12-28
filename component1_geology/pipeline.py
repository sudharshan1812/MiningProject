#!/usr/bin/env python3
"""VOLVE lithology pipeline: engineered features -> XGBoost classifier ->
hardness knowledge base (hardness_lookup.csv) -> Geo-Mechanical State Vector.

Emits predictions.csv where each row is a state vector:
engineered features + predicted lithology + hardness stats (mean/std/median).
"""
import csv
import json
import os

import numpy as np
import xgboost as xgb

LAS_DIR = os.path.dirname(os.path.abspath(__file__))
FORCE_CODES = {
    30000: "Sandstone", 65030: "Sandstone/Shale", 65000: "Shale",
    80000: "Marl", 74000: "Dolomite", 70000: "Limestone", 70032: "Chalk",
    88000: "Halite", 86000: "Anhydrite", 99000: "Tuff", 90000: "Coal",
    93000: "Basement",
}
# predicted rock type -> hardness_lookup.csv 'Lithologic group' key
LOOKUP_KEY = {
    30000: "Sandstone", 65030: "Siliciclastic", 65000: "Shale",
    80000: "Marl", 74000: "Dolostone", 70000: "Limestone", 70032: "Chalk",
    88000: "Chemical", 86000: "Gypsum", 99000: "Tuff (Unwelded)",
    90000: "Coal", 93000: "Plutonic",
}
FALLBACK = dict(Mean=40.0, Median=40.0, Std=13.0)


def load_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    return rows[0], [[float(v) for v in r] for r in rows[1:]]


def hardness_table():
    with open(os.path.join(LAS_DIR, "hardness_lookup.csv")) as f:
        data = list(csv.DictReader(f))
    return {r["Lithologic group"]: r for r in data}


def main():
    Xtr_hdr, Xtr_rows = load_csv(os.path.join(LAS_DIR, "train.csv"))
    Xte_hdr, Xte_rows = load_csv(os.path.join(LAS_DIR, "test.csv"))
    FTR = [c for c in Xtr_hdr if c != "LITHOLOGY"]
    xi = [Xtr_hdr.index(c) for c in FTR]
    li = Xtr_hdr.index("LITHOLOGY")
    Xtr = np.array([[r[i] for i in xi] for r in Xtr_rows])
    Ytr = np.array([int(r[li]) for r in Xtr_rows])
    Xte = np.array([[r[i] for i in xi] for r in Xte_rows])
    Yte = np.array([int(r[li]) for r in Xte_rows])

    codes = np.unique(np.concatenate([Ytr, Yte]))
    enc = {int(c): i for i, c in enumerate(codes)}
    m = xgb.train(
        dict(objective="multi:softmax", num_class=len(codes),
             tree_method="hist", max_depth=6, eta=0.05, subsample=0.8),
        xgb.DMatrix(Xtr, label=np.array([enc[int(y)] for y in Ytr])),
        num_boost_round=300)
    m.save_model(os.path.join(LAS_DIR, "xgboost_lithology.json"))
    with open(os.path.join(LAS_DIR, "lithology_codes.json"), "w") as f:
        json.dump(codes.tolist(), f)
    pred = m.predict(xgb.DMatrix(Xte))
    hard = hardness_table()
    acc = (pred == np.array([enc[int(y)] for y in Yte])).mean()
    print(f"rock-type accuracy on test: {acc:.4f}")

    rows = []
    for r, p, y in zip(Xte_rows, pred, Yte):
        name = FORCE_CODES.get(int(y), str(int(y)))
        key = LOOKUP_KEY.get(int(y))
        st = hard.get(key, FALLBACK)
        rows.append({c: v for c, v in zip(FTR, r)} | {
            "TRUE_LITHOLOGY": name,
            "PREDICTED_LITHOLOGY": FORCE_CODES.get(codes[int(p)], str(int(codes[int(p)]))),
            "HARDNESS_MEAN": st["Mean"], "HARDNESS_STD": st["Std"],
            "HARDNESS_MEDIAN": st["Median"],
        })
    hdr = FTR + ["TRUE_LITHOLOGY", "PREDICTED_LITHOLOGY",
                 "HARDNESS_MEAN", "HARDNESS_STD", "HARDNESS_MEDIAN"]
    with open(os.path.join(LAS_DIR, "predictions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote predictions.csv: {len(rows)} state vectors (features + lithology + hardness)")


if __name__ == "__main__":
    main()