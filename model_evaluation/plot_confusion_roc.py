#!/usr/bin/env python3
"""Confusion matrices + one-vs-rest ROC curves for every lithology model.

Reads model_evaluation/probs_<model>.npz (written by dump_probabilities.py) and
writes, for each model present:

  confusion_matrix_<model>.csv / confusion_matrix_<model>.png   (9x9 heatmap)
  roc_curve_<model>.csv        (downsampled OvR curves, one row per point)
  roc_curve_<model>.png        (9 per-class OvR curves + chance line)
  roc_auc_all_models.csv       (per-class / macro / micro AUC table)
  roc_macro_all_models.png     (macro-average curve per model on one plot)

Run with the project venv (numpy + sklearn + matplotlib):
  .venv/bin/python model_evaluation/plot_confusion_roc.py
The script picks up any probs_*.npz automatically; the LightGBM dump
(probs_lgbm.npz) is produced by dump_probabilities.py lgbm from the
on-disk artifact (component1_geology_lightgbm/lightgbm_lithology.pkl).
"""
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve)  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
N_PTS = 201  # fpr grid points for downsampled curves
DPI = 200


def slug_to_title(slug):
    return {"xgboost": "XGBoost", "randomforest": "RandomForest",
            "lstm": "LSTM", "lightgbm": "LightGBM",
            "lgbm": "LightGBM"}.get(slug, slug)


def downsample(fpr, tpr):
    grid = np.linspace(0.0, 1.0, N_PTS)
    return grid, np.interp(grid, fpr, tpr)


def confusion_csv_and_png(model_name, slug, y, probs, names):
    k = len(names)
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    acc = float((pred == y).mean())

    base = os.path.join(OUT_DIR, f"confusion_matrix_{slug}")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + names)
        for i, row in enumerate(cm):
            w.writerow([names[i]] + list(row))

    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    for i in range(k):
        for j in range(k):
            v = int(cm[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if v > cm.max() * 0.55 else "black")
    ax.set_xlabel("Predicted lithology")
    ax.set_ylabel("True lithology")
    ax.set_title(f"{model_name} - Confusion Matrix (test, accuracy {acc:.4f})",
                 fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(base + ".png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {base}.csv + .png  (accuracy {acc:.4f})")


def roc_csv_png_and_aucs(model_name, slug, y, probs, names):
    k = len(names)
    aucs = {}
    curve_rows = []
    fig, ax = plt.subplots(figsize=(8, 7))
    for i in range(k):
        y_bin = (y == i).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, probs[:, i])
        auc_i = roc_auc_score(y_bin, probs[:, i])
        aucs[names[i]] = float(auc_i)
        g, tg = downsample(fpr, tpr)
        for gi, ti in zip(g, tg):
            curve_rows.append([names[i], round(float(gi), 6),
                               round(float(ti), 6), round(float(auc_i), 6)])
        ax.plot(g, tg, lw=1.6, label=f"{names[i]} (AUC {auc_i:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.9, label="chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    macro = float(np.mean(list(aucs.values())))
    ax.set_title(f"{model_name} - One-vs-Rest ROC (macro AUC {macro:.4f})",
                 fontsize=12)
    ax.legend(fontsize=8, loc="lower right", ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"roc_curve_{slug}.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(OUT_DIR, f"roc_curve_{slug}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "fpr", "tpr", "auc"])
        w.writerows(curve_rows)
    print(f"wrote roc_curve_{slug}.csv + .png  (macro AUC {macro:.4f})")
    return aucs, macro


def main():
    slugs = sorted(glob.glob(os.path.join(OUT_DIR, "probs_*.npz")))
    if not slugs:
        raise SystemExit("no probs_*.npz found - run dump_probabilities.py first")

    auc_table = []
    fig, ax = plt.subplots(figsize=(8, 7))
    all_names = None
    for path in slugs:
        d = np.load(path, allow_pickle=True)
        slug = os.path.basename(path)[len("probs_"):-len(".npz")]
        model_name = (str(d["model"]) if "model" in d.files
                      else slug_to_title(slug))
        y, probs = d["y"], d["probs"]
        names = [str(n) for n in d["names"]]
        all_names = names
        print(f"--- {model_name} ({d['model']})  n={len(y)} ---")
        confusion_csv_and_png(model_name, slug, y, probs, names)
        aucs, macro = roc_csv_png_and_aucs(model_name, slug, y, probs, names)
        micro = float(roc_auc_score(y, probs, multi_class="ovr", average="micro"))
        row = {"model": model_name}
        row.update({c: round(aucs[c], 4) for c in names})
        row["macro"] = round(macro, 4)
        row["micro"] = round(micro, 4)
        auc_table.append(row)
        ax.plot([0, 1], [0, 1], "k--", lw=0.9)
        # macro-average curve for this model
        fprs = np.linspace(0, 1, N_PTS)
        tprs = np.zeros(N_PTS)
        for i in range(len(names)):
            y_bin = (y == i).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, probs[:, i])
            tprs += np.interp(fprs, fpr, tpr)
        tprs /= len(names)
        ax.plot(fprs, tprs, lw=2.0,
                label=f"{model_name} (macro {macro:.4f})")

    if all_names is None:
        raise SystemExit("no models found")
    hdr = ["model"] + all_names + ["macro", "micro"]
    with open(os.path.join(OUT_DIR, "roc_auc_all_models.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        for row in auc_table:
            w.writerow(row)
    print("wrote roc_auc_all_models.csv")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Macro-average One-vs-Rest ROC - all models")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "roc_macro_all_models.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote roc_macro_all_models.png")


if __name__ == "__main__":
    main()
