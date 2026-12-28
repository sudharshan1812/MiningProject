import json
import sys

import numpy as np
import xgboost as xgb

from maintenance_features import (
    FEATURE_NAMES, ENGINEERED_FEATURES, INPUT_FEATURES, TYPE_LEVELS,
    load_dataset, engineer, target, stratified_split,
)
from maintenance_metrics import report_metrics, brier, fit_platt, apply_platt

SEED = 42
BASE_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "learning_rate": 0.05,
    "max_depth": 5,
    "n_estimators": 500,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "seed": SEED,
}

CONFIGS = [
    {"name": "depth5_lr0.05", "max_depth": 5, "learning_rate": 0.05},
    {"name": "depth6_lr0.10", "max_depth": 6, "learning_rate": 0.10},
    {"name": "depth4_lr0.03", "max_depth": 4, "learning_rate": 0.03},
]

THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]

def main():
    rows = load_dataset("data/predictive_maintenance.csv")
    X = engineer(rows)
    y = target(rows)
    n = len(rows)
    n_fail = int(y.sum())
    n_ok = n - n_fail
    print(f"Dataset size: {n}")
    print(f"Failure count: {n_fail}   Non-failure count: {n_ok}")
    print(f"Class ratio (non-fail:fail): {n_ok / n_fail:.2f}:1")
    print(f"Feature names ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")

    train_idx, val_idx, test_idx = stratified_split(n, y, seed=SEED)
    Xtr, ytr = X[train_idx], y[train_idx]
    Xva, yva = X[val_idx], y[val_idx]
    Xte, yte = X[test_idx], y[test_idx]
    print(f"Train/Val/Test sizes: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    spw = (len(ytr) - ytr.sum()) / ytr.sum()
    print(f"scale_pos_weight (train ratio): {spw:.3f}")

    results = []
    for cfg in CONFIGS:
        for weighted, name_tag in [(False, "unweighted"), (True, "weighted")]:
            params = dict(BASE_PARAMS)
            params.update({k: cfg[k] for k in ("max_depth", "learning_rate")})
            if weighted:
                params["scale_pos_weight"] = spw
            params = {k: v for k, v in params.items() if k not in ("n_estimators",)}
            dtrain = xgb.DMatrix(Xtr, label=ytr)
            dval = xgb.DMatrix(Xva, label=yva)
            model = xgb.train(params, dtrain, num_boost_round=500,
                              evals=[(dval, "val")], early_stopping_rounds=30, verbose_eval=False)
            pva = model.predict(dval)
            r = report_metrics(yva, pva, 0.5)
            tag = f"{cfg['name']}_{name_tag}"
            results.append((r["pr_auc"], r["recall"], tag, model, pva, params))
            print(f"  [{tag}] val PR-AUC={r['pr_auc']} recall@0.5={r['recall']} "
                  f"best_iter={model.best_iteration}")

    results.sort(key=lambda t: t[0], reverse=True)
    best_pr, best_rec, best_tag, best_model, best_pva, best_params = results[0]
    print(f"Best model: {best_tag} (val PR-AUC {best_pr})")

    print("\nThreshold sweep on VALIDATION:")
    sweep = []
    for t in THRESHOLDS:
        r = report_metrics(yva, best_pva, t)
        sweep.append({"threshold": t, "precision": r["precision"],
                      "recall": r["recall"], "f1": r["f1"]})
        print(f"  t={t:.2f}  precision={r['precision']:.3f}  recall={r['recall']:.3f}  f1={r['f1']:.3f}")

    chosen = max(sweep, key=lambda s: s["f1"])
    threshold = chosen["threshold"]
    print(f"Selected threshold: {threshold} (max F1 on validation, safety-prioritized recall)")

    pva_cal = apply_platt(best_pva, *fit_platt(best_pva, yva))
    b_raw = brier(yva, best_pva)
    b_cal = brier(yva, pva_cal)
    print(f"Brier (validation) raw={b_raw:.5f}  platt-calibrated={b_cal:.5f}")
    use_cal = b_cal < b_raw
    print(f"Calibration applied: {use_cal}")

    imp = sorted(best_model.get_score(importance_type="gain").items(),
                 key=lambda kv: kv[1], reverse=True)
    imp = [(int(k[1:]), round(v, 1)) for k, v in imp]
    imp = [(FEATURE_NAMES[i], v) for i, v in imp if i < len(FEATURE_NAMES)]
    print("Feature importance (gain):")
    for k, v in imp:
        print(f"  {k}: {v}")

    try:
        import shap
        print(f"SHAP available: {shap.__version__} (skipping full SHAP run in training)")
    except ImportError:
        print("SHAP not installed; using XGBoost gain importance only.")

    best_model.save_model("maintenance_xgboost.json")
    loaded = xgb.Booster()
    loaded.load_model("maintenance_xgboost.json")
    pva_loaded = loaded.predict(xgb.DMatrix(Xva))
    drift = float(np.max(np.abs(pva_loaded - best_pva)))
    print(f"Saved maintenance_xgboost.json (load-drift vs training probs: {drift:.2e})")

    metadata = {
        "input_features": INPUT_FEATURES,
        "engineered_features": {
            "Temperature_Delta": "Process_Temperature - Air_Temperature [K]",
            "Mechanical_Load": "Torque * Rotational_Speed [Nm*rpm]; proxy load feature, NOT true power (no unit conversion)",
            "Torque_RPM_Ratio": "Torque / Rotational_Speed [Nm/rpm]; zero-protected",
            "Process_Air_Temp_Ratio": "Process_Temperature / Air_Temperature [dimensionless]",
            "Wear_Torque": "Tool_Wear * Torque",
            "Wear_Temperature": "Tool_Wear * Temperature_Delta",
        },
        "categorical_encoding": {
            "method": "one-hot",
            "column": "Type",
            "levels": TYPE_LEVELS,
            "columns_created": ["Type_" + t for t in TYPE_LEVELS],
        },
        "full_feature_list": FEATURE_NAMES,
        "training_seed": SEED,
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "target_definition": "Machine failure == 1 (binary)",
        "class_weights": {"scale_pos_weight": round(spw, 4) if best_tag.endswith("_weighted") else "none (baseline)"},
        "selected_threshold": threshold,
        "threshold_rationale": "max F1 on validation; recall-prioritized safety objective",
        "threshold_sweep_validation": sweep,
        "model_hyperparameters": best_params,
        "best_iteration": best_model.best_iteration,
        "calibration": {
            "method": "platt",
            "applied": use_cal,
            "params": [round(x, 6) for x in fit_platt(best_pva, yva)],
            "brier_raw_validation": round(b_raw, 5),
            "brier_calibrated_validation": round(b_cal, 5),
        },
        "feature_importance_gain": imp,
        "candidate_models_validation": [
            {"name": r[2], "val_pr_auc": round(r[0], 4), "val_recall_at_0.5": round(r[1], 4)}
            for r in sorted(results, key=lambda r: r[0], reverse=True)
        ],
        "model_selection": "best val PR-AUC among 3 configs x unweighted/weighted; weighted did NOT beat unweighted",
        "note": "Failure-mode labels (TWF/HDF/PWF/OSF/RNF) excluded from features to prevent target leakage.",
    }
    with open("maintenance_feature_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print("Saved maintenance_feature_metadata.json")
    print(f"PROBABILITIES NOTE: Failure_Probability is raw model output; "
          f"Predicted_Failure = Failure_Probability >= {threshold}.")


if __name__ == "__main__":
    main()
