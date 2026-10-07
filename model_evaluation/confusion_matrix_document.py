#!/usr/bin/env python3
"""Combined confusion-matrix figure for documents (2x2, all four models).

Document-friendly: high DPI, large fonts relative to image size,
strong text contrast, tight layout, white background.
"""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FILES = [
    ("XGBoost", r"C:\Users\Hp\OneDrive\Documents\Default Project\component1_geology_lightgbm\confusion_matrix_xgboost.csv"),
    ("Random Forest", r"C:\Users\Hp\Downloads\mining\random_forest_lithology\confusion_matrix_random_forest.csv"),
    ("LightGBM", r"C:\Users\Hp\OneDrive\Documents\Default Project\component1_geology_lightgbm\confusion_matrix_lightgbm.csv"),
    ("LSTM", r"C:\Users\Hp\Downloads\mining\model_evaluation\confusion_matrix_lstm.csv"),
]
OUT = r"C:\Users\Hp\Downloads\confusion_matrix_all_models_big.png"


def load(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    return [c.replace("Sandstone/Shale", "Sst/Shale") for c in rows[0][1:]], \
        np.array([[int(v) for v in r[1:]] for r in rows[1:]])


def main():
    labels, mats = [], []
    for _, path in FILES:
        lb, m = load(path)
        labels = lb
        mats.append(m)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    for ax, ((name, _), mat) in zip(axes.flat, zip(FILES, mats)):
        acc = np.trace(mat) / mat.sum()
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max())
        ax.set_xticks(range(9), labels, rotation=45, ha="right", fontsize=17)
        ax.set_yticks(range(9), labels, fontsize=17)
        ax.set_xlabel("Predicted", fontsize=21, labelpad=8)
        ax.set_ylabel("True", fontsize=21, labelpad=8)
        n_str = "29,458 test rows" if name != "LSTM" else "29,352 windows"
        ax.set_title(f"{name}   |   accuracy = {acc:.4f}   ({n_str})",
                     fontsize=21, fontweight="bold", pad=12)
        for i in range(9):
            for j in range(9):
                v = mat[i, j]
                dark = v > mat.max() * 0.55
                ax.text(j, i, str(v), ha="center", va="center", fontsize=17,
                        fontweight="bold" if i == j else "normal",
                        color="white" if dark else "black")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=13)
        cb.set_label("samples", fontsize=15)
        ax.tick_params(length=0)

    fig.suptitle(
        "Lithology classification - confusion matrices (all four models)\n"
        "rows = true class, columns = predicted class, diagonal = correct",
        fontsize=27, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT, dpi=200, facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
