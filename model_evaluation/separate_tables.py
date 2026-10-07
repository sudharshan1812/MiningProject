#!/usr/bin/env python3
"""Separate precision and recall comparison tables (all four models).

Sources:
  XGBoost   : component1_geology_lightgbm/metrics_xgboost.json
  LightGBM  : component1_geology_lightgbm/metrics_lightgbm.json
  RF        : mining/random_forest_lithology/classification_report_random_forest.csv
  LSTM      : mining/model_evaluation/results_lstm.json

Emits precision_all_models.png and recall_all_models.png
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
OUT_DIR = r"C:\Users\Hp\Downloads"

ORDER = ["Sandstone", "Shale", "Sandstone/Shale", "Limestone", "Chalk",
         "Dolomite", "Marl", "Coal", "Tuff"]
SHORT = [n.replace("Sandstone/Shale", "Sst/Shale") for n in ORDER]
MODELS = ["XGBoost", "RandomForest", "LightGBM", "LSTM"]


def from_json(path):
    d = json.load(open(path))
    return {(p.get("name") or ORDER[i]): (p["precision"], p["recall"], p["f1"])
            for i, p in enumerate(d["per_class"])}


def from_report(path):
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            out[row["Class"]] = (float(row["Precision"]), float(row["Recall"]),
                                 float(row["F1"]))
    return out


def build_table(data, idx, metric_name, out_png, best_fn=None):
    hdr = ["Class"] + MODELS
    body = []
    for nm, sn in zip(ORDER, SHORT):
        body.append([sn] + [f"{data[m][nm][idx]:.3f}" for m in MODELS])
    macro = ["Macro avg"] + [f"{np.mean([data[m][n][idx] for n in ORDER]):.3f}"
                             for m in MODELS]
    table_rows = [hdr] + body + [macro]
    nrows, ncols = len(table_rows), len(hdr)

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.axis("off")
    tbl = ax.table(cellText=table_rows, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.scale(1, 2.3)

    best_per_row = {}
    if best_fn:
        for r, nm in enumerate(ORDER, start=1):
            vals = [data[m][nm][idx] for m in MODELS]
            best_per_row[r] = int(np.argmax(vals))
        mv = [np.mean([data[m][n][idx] for n in ORDER]) for m in MODELS]
        best_per_row[nrows - 1] = int(np.argmax(mv))

    for r in range(nrows):
        for c in range(ncols):
            cell = tbl[(r, c)]
            if r == 0:
                cell.set_facecolor("#1f4e79")
                cell.set_text_props(color="white", fontweight="bold",
                                    fontsize=17)
            elif r == nrows - 1:
                cell.set_facecolor("#d9e1f2")
                cell.set_text_props(fontweight="bold", fontsize=16)
            elif c == 0:
                cell.set_facecolor("#f2f2f2")
                cell.set_text_props(fontweight="bold", fontsize=16)
            elif best_per_row.get(r) == c - 1:
                cell.set_facecolor("#c6efce")
                cell.set_text_props(fontweight="bold", fontsize=16,
                                    color="#006100")
            else:
                cell.set_text_props(fontweight="normal", fontsize=16)

    ax.set_title(
        f"Per-class {metric_name} - all four lithology models\n"
        "(XGBoost / LightGBM / RF: 29,458 test rows; LSTM: 29,352 windows)",
        fontsize=19, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, facecolor="white")
    plt.close(fig)
    print("saved", out_png)


def main():
    data = {
        "XGBoost": from_json(os.path.join(GEO, "metrics_xgboost.json")),
        "RandomForest": from_report(
            os.path.join(RF, "classification_report_random_forest.csv")),
        "LightGBM": from_json(os.path.join(GEO, "metrics_lightgbm.json")),
        "LSTM": from_json(os.path.join(EV, "results_lstm.json")),
    }
    build_table(data, 0, "precision", os.path.join(OUT_DIR, "precision_all_models.png"),
                best_fn=True)
    build_table(data, 1, "recall", os.path.join(OUT_DIR, "recall_all_models.png"),
                best_fn=True)


if __name__ == "__main__":
    main()