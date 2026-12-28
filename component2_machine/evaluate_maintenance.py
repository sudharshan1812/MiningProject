import json

import numpy as np
import xgboost as xgb

from maintenance_features import (
    FEATURE_NAMES, load_dataset, engineer, target, stratified_split,
)
from maintenance_metrics import report_metrics, brier, apply_platt

THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]


def main():
    meta = json.load(open("maintenance_feature_metadata.json"))
    threshold = meta["selected_threshold"]
    cal = meta["calibration"]

    rows = load_dataset("data/predictive_maintenance.csv")
    X = engineer(rows)
    y = target(rows)
    train_idx, val_idx, test_idx = stratified_split(
        len(rows), y, seed=meta["training_seed"])
    Xte, yte = X[test_idx], y[test_idx]

    model = xgb.Booster()
    model.load_model("maintenance_xgboost.json")
    p = model.predict(xgb.DMatrix(Xte))
    if cal["applied"]:
        p = apply_platt(p, cal["params"][0], cal["params"][1])

    n_fail = int(yte.sum())
    print(f"Test size: {len(Xte)}   failures: {n_fail}   non-failures: {len(Xte) - n_fail}")
    print(f"PR-AUC: {report_metrics(yte, p, 0.5)['pr_auc']:.4f}")
    print(f"ROC-AUC: {report_metrics(yte, p, 0.5)['roc_auc']:.4f}")

    m = report_metrics(yte, p, threshold)
    print(f"\nMetrics at selected threshold {threshold}:")
    for k, v in m.items():
        print(f"  {k}: {v}")

    print("\nReference sweep on TEST (selection done on validation only):")
    sweep = []
    for t in THRESHOLDS:
        r = report_metrics(yte, p, t)
        sweep.append({"threshold": t, "precision": r["precision"],
                      "recall": r["recall"], "f1": r["f1"]})
        print(f"  t={t:.2f}  precision={r['precision']:.3f}  recall={r['recall']:.3f}  f1={r['f1']:.3f}")

    p_raw = model.predict(xgb.DMatrix(Xte))
    b_raw = brier(yte, p_raw)
    print(f"\nBrier score on test: raw={b_raw:.5f}  calibrated={brier(yte, p):.5f}")

    out = {
        "model": "maintenance_xgboost.json",
        "selected_threshold": threshold,
        "test_size": len(Xte),
        "test_failures": n_fail,
        "test_non_failures": len(Xte) - n_fail,
        "metrics_at_selected_threshold": m,
        "test_threshold_sweep": sweep,
        "brier_raw_test": round(b_raw, 5),
        "brier_calibrated_test": round(brier(yte, p), 5),
        "calibration_applied": cal["applied"],
        "feature_importance_gain": meta["feature_importance_gain"],
        "candidate_models_validation": meta["candidate_models_validation"],
    }
    with open("maintenance_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved maintenance_metrics.json")


if __name__ == "__main__":
    main()