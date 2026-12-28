#!/usr/bin/env python3
"""LSTM inference on the VOLVE sequences (same outputs as the XGBoost pipeline):
predictions.csv (state vectors), metrics, demo + custom runs.

Usage (from the project root venv):
  ../.venv/bin/python infer_lstm.py --demo 1
  ../.venv/bin/python infer_lstm.py --custom window.csv  # >= WIN rows of the 10 features
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WIN = 20
FEATURES = ["GR", "RHOB", "NPHI", "PEF", "RDEP", "RMED", "RSHA", "RXO", "SP", "DTC"]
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


class LithoLSTM(nn.Module):
    def __init__(self, n_feat, hidden, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def load_model():
    with open(os.path.join(OUT_DIR, "lithology_codes.json")) as f:
        codes = json.load(f)
    with open(os.path.join(OUT_DIR, "feature_names.json")) as f:
        ftr = json.load(f)
    model = LithoLSTM(len(ftr), 64, len(codes))
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "lstm_lithology.pt")))
    model.eval()
    return model, [int(c) for c in codes], ftr


def hardness_table():
    with open(os.path.join(OUT_DIR, "hardness_lookup.csv")) as f:
        return {r["Lithologic group"]: r for r in csv.DictReader(f)}


def predict(model, codes, X):
    with torch.no_grad():
        return np.array(codes)[model(torch.from_numpy(np.asarray(X, np.float32))).argmax(1).numpy()]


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


def main():
    ap = argparse.ArgumentParser(description="VOLVE LSTM geo-mechanical state inference")
    ap.add_argument("--demo", type=int, default=0, help="unlabeled rows per class from held-out seq_test")
    ap.add_argument("--custom", default=None, help="CSV of the 10 features, >= WIN rows")
    args = ap.parse_args()

    model, codes, ftr = load_model()
    hard = hardness_table()
    te = np.load(os.path.join(OUT_DIR, "seq_test.npz"))
    Xte, Yte = te["X"], te["y"]

    pred = predict(model, codes, Xte)
    true = [FORCE_CODES.get(int(y), str(int(y))) for y in Yte]
    prednames = [FORCE_CODES.get(int(c), str(int(c))) for c in pred]
    metrics(true, prednames)

    hdr = ftr + ["TRUE_LITHOLOGY", "PREDICTED_LITHOLOGY",
                 "HARDNESS_MEAN", "HARDNESS_STD", "HARDNESS_MEDIAN"]
    rows = []
    for x, p, y in zip(Xte, pred, Yte):
        st = hard.get(LOOKUP_KEY.get(int(p), ""), FALLBACK)
        rows.append(dict(zip(ftr, x[-1])) | {
            "TRUE_LITHOLOGY": FORCE_CODES.get(int(y), str(int(y))),
            "PREDICTED_LITHOLOGY": FORCE_CODES.get(int(p), str(int(p))),
            "HARDNESS_MEAN": st["Mean"], "HARDNESS_STD": st["Std"],
            "HARDNESS_MEDIAN": st["Median"]})
    with open(os.path.join(OUT_DIR, "predictions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote predictions.csv: {len(rows)} state vectors")

    if args.custom:
        # custom input: CSV of the ENGINEERED features, >= SEQ rows (depth-ordered)
        scl = np.load(os.path.join(OUT_DIR, "scale.npz"))
        with open(args.custom) as f:
            cr = list(csv.DictReader(f))
        seq = np.array([[float(r[c]) for c in ftr] for r in cr], np.float32)
        seq = (seq - scl["mu"]) / scl["sd"]
        seq = seq[np.newaxis] if seq.ndim == 1 else seq[-SEQ:][np.newaxis]
        code = predict(model, codes, seq)[0]
        st = hard.get(LOOKUP_KEY.get(int(code), ""), FALLBACK)
        print(f"custom -> {FORCE_CODES.get(int(code), str(int(code)))}  "
              f"hardness {float(st['Mean']):.2f} {float(st['Std']):.2f}")

    if args.demo:
        per_class = {}
        for x, y in zip(Xte, Yte):
            per_class.setdefault(int(y), []).append(x)
        for c, vecs in per_class.items():
            for x in vecs[:args.demo]:
                code = predict(model, codes, x[np.newaxis])[0]
                predname = FORCE_CODES.get(int(code), str(int(code)))
                truename = FORCE_CODES.get(int(c), str(int(c)))
                st = hard.get(LOOKUP_KEY.get(int(code), ""), FALLBACK)
                print(f"true {truename:<18} pred {predname:<18} "
                      f"hardness {float(st['Mean']):>6.2f} {float(st['Std']):>5.2f}")
        print("demo rows shown above (unlabeled input, true class revealed after)")


if __name__ == "__main__":
    main()