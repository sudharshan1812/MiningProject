#!/usr/bin/env python3
"""Write every metric for the verified lithology models into a single TXT report.

Reads the result JSONs produced by evaluate_lithology_models.py
(XGBoost / RandomForest / LSTM / LightGBM) and writes
model_evaluation/all_models_metrics.txt, plus refreshes the two 4-model
comparison CSVs (comparison_all_4_models.csv and
perclass_f1_all_4_models.csv) from the same result JSONs.

All four models are verified on disk: LightGBM is trained on this machine by
component1_geology_lightgbm/train_lightgbm.py (artifact
lightgbm_lithology.pkl) with hyperparameters matched to the XGBoost run.

Run with any python3 (stdlib only):
  python3 model_evaluation/write_metrics_report.py
"""
import csv
import json
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SUMMARY_METRICS = [
    ("Accuracy", "accuracy"),
    ("Macro Precision", "macro_precision"),
    ("Macro Recall", "macro_recall"),
    ("Macro F1", "macro_f1"),
    ("Weighted Precision", "weighted_precision"),
    ("Weighted Recall", "weighted_recall"),
    ("Weighted F1", "weighted_f1"),
    ("Balanced Accuracy", "balanced_accuracy"),
    ("Log Loss", "log_loss"),
]

MODEL_FILES = [
    ("XGBoost", "results_xgboost.json"),
    ("RandomForest", "results_randomforest.json"),
    ("LSTM", "results_lstm.json"),
    ("LightGBM", "results_lightgbm.json"),
]


def load_results():
    out = {}
    for name, fn in MODEL_FILES:
        with open(os.path.join(OUT_DIR, fn)) as f:
            out[name] = json.load(f)
    return out


def perclass_table(res):
    lines = [f"{'Class':<18}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Support':>9}"]
    for p in res["per_class"]:
        lines.append(f"{p['name']:<18}{p['precision']:>10.4f}{p['recall']:>10.4f}"
                     f"{p['f1']:>10.4f}{p['support']:>9d}")
    return lines


def refresh_comparison_csvs(results):
    """Rebuild the two 4-model comparison CSVs from the result JSONs."""
    order = [n for n, _ in MODEL_FILES]
    sources = {n: "verified-on-disk" for n, _ in MODEL_FILES}

    cmp = os.path.join(OUT_DIR, "comparison_all_4_models.csv")
    hdr = ["model", "source", "n_test", "accuracy", "macro_precision",
           "macro_recall", "macro_f1", "weighted_precision",
           "weighted_recall", "weighted_f1", "balanced_accuracy", "log_loss"]
    with open(cmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        for n in order:
            r = results[n]
            row = {"model": n, "source": sources[n], "n_test": r["n_test"]}
            row.update({k: round(r[k], 4) for k in hdr[3:]})
            w.writerow(row)
    print(f"wrote {cmp}")

    pf1 = os.path.join(OUT_DIR, "perclass_f1_all_4_models.csv")
    classes = [p["name"] for p in results[order[0]]["per_class"]]
    per = {n: {p["name"]: p["f1"] for p in results[n]["per_class"]}
           for n in order}
    with open(pf1, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Class"] + [f"{n}_F1" for n in order])
        for c in classes:
            w.writerow([c] + [round(per[n][c], 4) for n in order])
    print(f"wrote {pf1}")


def main():
    results = load_results()
    names = [n for n, _ in MODEL_FILES]
    refresh_comparison_csvs(results)

    L = []
    L.append("=" * 80)
    L.append("LITHOLOGY CLASSIFICATION - MODEL PERFORMANCE EVALUATION")
    L.append("=" * 80)
    L.append("Task        : Multi-class lithology classification, 9 FORCE-2020 classes")
    L.append("Features    : 64 engineered depth features from 10 log curves")
    L.append("              (GR RHOB NPHI PEF RDEP RMED RSHA RXO SP DTC -> rolling")
    L.append("               mean/SD + gradient, VP AI and cross-ratios)")
    L.append("Split       : 80/20 random row split, seed 42")
    L.append("              (XGBoost / RandomForest / LightGBM: row level;")
    L.append("               LSTM: 20-row depth-sequence windows from same split)")
    L.append("Data        : train.csv 117,832 rows | test.csv 29,458 rows")
    L.append("LSTM test   : 29,352 sequence windows (window-start rows dropped)")
    L.append("Generated   : model_evaluation/write_metrics_report.py")
    L.append("")
    L.append("NOTE        : LightGBM is trained and verified on this machine")
    L.append("              (component1_geology_lightgbm/, same 80/20 split,")
    L.append("              hyperparameters matched to the XGBoost run:")
    L.append("              depth 6, lr 0.05, row-subsample 0.8, 300 rounds).")
    L.append("")

    L.append("=" * 80)
    L.append("1. SUMMARY METRICS (held-out test set)")
    L.append("=" * 80)
    head = f"{'Metric':<20}" + "".join(f"{n:>22}" for n in names)
    L.append(head)
    L.append("-" * len(head))
    for label, key in SUMMARY_METRICS:
        vals = [f"{results[n][key]:.4f}" for n in names]
        L.append(f"{label:<20}" + "".join(f"{v:>22}" for v in vals))
    L.append(f"{'Test rows':<20}"
             + "".join(f"{str(results[n]['n_test']):>22}" for n in names))
    L.append("")
    L.append("Best per metric (4 models):")
    best = [
        ("Accuracy", "accuracy", max),
        ("Macro-F1", "macro_f1", max),
        ("Weighted-F1", "weighted_f1", max),
        ("Balanced accuracy", "balanced_accuracy", max),
        ("Log loss", "log_loss", min),
    ]
    for label, key, pick in best:
        val = pick(results[n][key] for n in names)
        winner = next(n for n in names if results[n][key] == val)
        L.append(f"  {label:<18}-> {winner} {val:.4f}")
    L.append("")

    L.append("=" * 80)
    L.append("2. PER-CLASS PRECISION / RECALL / F1 / SUPPORT")
    L.append("=" * 80)
    for n in names:
        L.append("")
        L.append(f"--- {n}  (n_test={results[n]['n_test']}) ---")
        L.extend(perclass_table(results[n]))
    L.append("")

    L.append("=" * 80)
    L.append("3. PER-CLASS F1 ACROSS MODELS")
    L.append("=" * 80)
    allcls = ["Sandstone", "Shale", "Sandstone/Shale", "Limestone",
              "Chalk", "Dolomite", "Marl", "Coal", "Tuff"]
    L.append(f"{'Class':<18}" + "".join(f"{n:>12}" for n in names))
    L.append("-" * (18 + 12 * len(names)))
    for c in allcls:
        row = [f"{c:<18}"]
        for n in names:
            f1 = {p["name"]: p["f1"] for p in results[n]["per_class"]}.get(c)
            row.append(f"{f1:>12.4f}")
        L.append("".join(row))
    L.append("")
    L.append("Dolomite n=25 is the hardest class for every model; the LSTM")
    L.append("predicts it never (F1 0.000).")
    L.append("")

    L.append("=" * 80)
    L.append("4. NOTES & CAVEATS")
    L.append("=" * 80)
    L.append("  * All four models were recomputed on this machine from the saved")
    L.append("    artifacts (xgboost_lithology.json, random_forest_lithology.pkl,")
    L.append("    lightgbm_lithology.pkl, lstm_lithology.pt + seq_test.npz) with")
    L.append("    identical numpy metric math.")
    L.append("  * LSTM scores a slightly different test partition (29,352 windows vs")
    L.append("    29,458 rows), so its figures are not perfectly apples-to-apples.")
    L.append("  * The 80/20 split is row-random, not by-well; neighbouring depth")
    L.append("    rows are correlated, so all numbers overstate field generalization.")
    L.append("=" * 80)

    out_path = os.path.join(OUT_DIR, "all_models_metrics.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {out_path} ({len(L)} lines)")


if __name__ == "__main__":
    main()
