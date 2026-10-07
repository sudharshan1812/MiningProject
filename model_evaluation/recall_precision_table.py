#!/usr/bin/env python3
"""Precision / recall comparison table for all four lithology models.

Sources:
  XGBoost   : component1_geology_lightgbm/metrics_xgboost.json
  LightGBM  : component1_geology_lightgbm/metrics_lightgbm.json
  RF        : mining/random_forest_lithology/classification_report_random_forest.csv
  LSTM      : mining/model_evaluation/results_lstm.json

Emits recall_precision_all_models.png (document-friendly, large fonts).
"""
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EV = os.path.dirname(os.path.abspath(__file__))
GEO = r"C:\Users\Hp\OneDrive\Documents\Default Project\component1_geology_lightgbm"
RF = r"C:\Users\Hp\Downloads\mining\random_forest_lithology"
OUT = r"C:\Users\Hp\Downloads\recall_precision_all_models.png"

ORDER = ["Sandstone", "Shale", "Sandstone/Shale", "Limestone", "Chalk",
         "Dolomite", "Marl", "Coal", "Tuff"]
SHORT = [n.replace("Sandstone/Shale", "Sst/Shale") for n in ORDER]
MODELS = ["XGBoost", "RandomForest", "LightGBM", "LSTM"]


def from_json(path):
    d = json.load(open(path))
    return {(p.get("name") or ORDER[i]): (p["precision"], p["recall"],
                                          p["f1"])
            for i, p in enumerate(d["per_class"])}


def from_report(path):
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            out[row["Class"]] = (float(row["Precision"]), float(row["Recall"]),
                                 float(row["F1"]))
    return out


def main():
    data = {
        "XGBoost": from_json(os.path.join(GEO, "metrics_xgboost.json")),
        "RandomForest": from_report(
            os.path.join(RF, "classification_report_random_forest.csv")),
        "LightGBM": from_json(os.path.join(GEO, "metrics_lightgbm.json")),
        "LSTM": from_json(os.path.join(EV, "results_lstm.json")),
    }

    # 9 columns: Class | (P, R) x 4 models, single header row with 2-line labels
    hdr = ["Class"]
    for m in MODELS:
        hdr += [f"{m}\nPrec", f"{m}\nRec"]
    body = []
    for nm, sn in zip(ORDER, SHORT):
        row = [sn]
        for m in MODELS:
            p, r, _ = data[m][nm]
            row += [f"{p:.3f}", f"{r:.3f}"]
        body.append(row)
    macro = ["Macro avg"]
    for m in MODELS:
        macro += [f"{np.mean([data[m][n][0] for n in ORDER]):.3f}",
                  f"{np.mean([data[m][n][1] for n in ORDER]):.3f}"]
    table_rows = [hdr] + body + [macro]
    nrows, ncols = len(table_rows), 9

    fig, ax = plt.subplots(figsize=(16, 7.5))
    ax.axis("off")
    tbl = ax.table(cellText=table_rows, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.scale(1, 2.2)

    for r in range(nrows):
        for c in range(ncols):
            cell = tbl[(r, c)]
            if r == 0:
                cell.set_facecolor("#1f4e79")
                cell.set_text_props(color="white", fontweight="bold",
                                    fontsize=13)
            elif r == nrows - 1:
                cell.set_facecolor("#d9e1f2")
                cell.set_text_props(fontweight="bold", fontsize=14)
            elif c == 0:
                cell.set_facecolor("#f2f2f2")
                cell.set_text_props(fontweight="bold", fontsize=14)
            else:
                cell.set_text_props(fontweight="normal", fontsize=14)

    ax.set_title(
        "Per-class precision / recall - all four lithology models\n"
        "(XGBoost / LightGBM / RF: 29,458 test rows; LSTM: 29,352 windows)",
        fontsize=18, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, facecolor="white")
    print("saved", OUT)

    print(f"{'class':<17}", end="")
    for m in MODELS:
        print(f"{m:>20}", end="")
    print()
    for nm in ORDER:
        print(f"{nm:<17}", end="")
        for m in MODELS:
            p, r, _ = data[m][nm]
            print(f"{p:>8.3f}{r:>12.3f}", end="")
        print()
    print(f"{'Macro avg':<17}", end="")
    for m in MODELS:
        p = np.mean([data[m][n][0] for n in ORDER])
        r = np.mean([data[m][n][1] for n in ORDER])
        print(f"{p:>8.3f}{r:>12.3f}", end="")
    print()


if __name__ == "__main__":
    main()