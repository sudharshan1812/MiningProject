#!/usr/bin/env python3
"""ROC comparison across all four lithology models.

Models / probability sources:
  XGBoost  : component1_geology_lightgbm/xgboost_lithology.json (test.csv)
  LightGBM : component1_geology_lightgbm/lightgbm_lithology.json (test.csv)
  RandomF. : random_forest_lithology.pkl (joblib bundle, test.csv)
  LSTM     : probs_lstm.npz (29,352 held-out sequence windows)

Emits:
  roc_macro_all_models.png         macro-average OvR ROC, 4 curves overlaid
  roc_per_class_grid_all_models.png  3x3 per-class panels, 4 curves each
  roc_auc_all_models.csv           per-class + macro AUC table
"""
import csv
import os

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = r"C:\Users\Hp\OneDrive\Documents\Default Project\component1_geology_lightgbm"
FORCE_NAMES = {
    30000: "Sandstone", 65000: "Shale", 65030: "Sandstone/Shale",
    70000: "Limestone", 70032: "Chalk", 74000: "Dolomite",
    80000: "Marl", 90000: "Coal", 99000: "Tuff",
}
MODEL_STYLE = {
    "XGBoost":  dict(color="#d62728", ls="-",  marker=""),
    "RandomForest": dict(color="#1f77b4", ls="-", marker=""),
    "LightGBM": dict(color="#2ca02c", ls="-", marker=""),
    "LSTM":     dict(color="#9467bd", ls="--", marker=""),
}
FPR_GRID = np.linspace(0.0, 1.0, 201)


def load_test_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    ftr = [c for c in hdr if c != "LITHOLOGY"]
    xi = [hdr.index(c) for c in ftr]
    li = hdr.index("LITHOLOGY")
    X = np.array([[float(r[i]) for i in xi] for r in rows[1:]])
    Y = np.array([int(float(r[li])) for r in rows[1:]])
    codes = np.unique(Y)
    y = np.array([np.where(codes == v)[0][0] for v in Y])
    return X, y, codes


def ovr_curve(y_bin, score):
    order = np.argsort(score, kind="mergesort")[::-1]
    ys = y_bin[order]
    n_pos = ys.sum()
    n_neg = len(ys) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    tpr = np.concatenate([[0.0], np.cumsum(ys) / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], np.cumsum(1 - ys) / n_neg, [1.0]])
    return fpr, tpr


def auc_of(fpr, tpr):
    return float(np.trapezoid(tpr, fpr))


def interp(grid, fpr, tpr):
    return np.interp(grid, fpr, tpr)


def load_xgboost():
    import xgboost as xgb
    bst = xgb.Booster()
    bst.load_model(os.path.join(GEO, "xgboost_lithology.json"))
    X, y, codes = load_test_csv(os.path.join(GEO, "test.csv"))
    proba = bst.predict(xgb.DMatrix(X, feature_names=bst.feature_names))
    return proba, y, codes, 29458


def load_lightgbm():
    import lightgbm as lgb
    model = lgb.Booster(model_file=os.path.join(GEO, "lightgbm_lithology.json"))
    X, y, codes = load_test_csv(os.path.join(GEO, "test.csv"))
    return model.predict(X), y, codes, 29458


def load_random_forest():
    bundle = joblib.load(os.path.join(HERE, "..", "random_forest_lithology",
                                      "random_forest_lithology.pkl"))
    model = bundle["model"]
    feats = bundle["features"]
    codes = np.array([int(c) for c in bundle["codes"]])
    with open(os.path.join(GEO, "test.csv")) as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    ftr = [c for c in hdr if c != "LITHOLOGY"]
    xi = [hdr.index(c) for c in ftr]
    li = hdr.index("LITHOLOGY")
    X = np.array([[float(r[i]) for i in xi] for r in rows[1:]])
    y_raw = np.array([int(float(r[li])) for r in rows[1:]])
    y = np.array([np.where(codes == v)[0][0] for v in y_raw])
    proba = model.predict_proba(X)
    return proba, y, codes, 29458


def load_lstm():
    z = np.load(os.path.join(HERE, "probs_lstm.npz"))
    return z["probs"], z["y"].astype(int), np.array([int(c) for c in z["codes"]]), 29352


def main():
    sources = {
        "XGBoost": load_xgboost,
        "RandomForest": load_random_forest,
        "LightGBM": load_lightgbm,
        "LSTM": load_lstm,
    }
    ref_codes = [30000, 65000, 65030, 70000, 70032, 74000, 80000, 90000, 99000]
    names = [FORCE_NAMES[c] for c in ref_codes]
    n = len(ref_codes)

    data = {}
    for mname, loader in sources.items():
        proba, y, codes, n_rows = loader()
        if not np.array_equal(codes, np.array(ref_codes)):
            remap = {int(c): i for i, c in enumerate(ref_codes)}
            y = np.array([remap[int(codes[v])] for v in y])
            proba = proba[:, [remap[int(c)] for c in codes]]
        data[mname] = dict(proba=proba, y=y, n_rows=n_rows)

    table = {}
    for mname, d in data.items():
        aucs, curves = [], {}
        for c in range(n):
            crv = ovr_curve((d["y"] == c).astype(int), d["proba"][:, c])
            if crv is None:
                aucs.append(float("nan"))
                curves[c] = None
                continue
            fpr, tpr = crv
            aucs.append(auc_of(fpr, tpr))
            curves[c] = (fpr, tpr)
        table[mname] = dict(aucs=aucs, curves=curves)

    for mname, d in data.items():
        print(f"{mname:<12} test rows={d['n_rows']}")
    print(f"{'class':<18}", *[f"{m:>10}" for m in sources], sep="")
    for c in range(n):
        print(f"{names[c]:<18}", *[f"{table[m]['aucs'][c]:>10.3f}"
                                   for m in sources], sep="")
    macro = {m: float(np.nanmean(table[m]["aucs"])) for m in sources}
    print(f"{'macro (mean)':<18}", *[f"{macro[m]:>10.3f}" for m in sources], sep="")

    with open(os.path.join(HERE, "roc_auc_all_models.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + list(sources))
        for c in range(n):
            w.writerow([names[c]] + [f"{table[m]['aucs'][c]:.4f}"
                                     for m in sources])
        w.writerow(["macro (mean)"] + [f"{macro[m]:.4f}" for m in sources])

    st = MODEL_STYLE
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    for mname in sources:
        ts = []
        for c in range(n):
            crv = table[mname]["curves"][c]
            if crv is not None:
                ts.append(interp(FPR_GRID, *crv))
        mtpr = np.nanmean(ts, axis=0) if ts else np.zeros_like(FPR_GRID)
        mc = auc_of(FPR_GRID, mtpr)
        ax.plot(FPR_GRID, mtpr, color=st[mname]["color"],
                ls=st[mname]["ls"], lw=2,
                label=f"{mname}  (macro AUC = {mc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Lithology models - macro-average one-vs-rest ROC\n"
                 "(XGBoost / LightGBM / RF on 29,458 test rows, "
                 "LSTM on 29,352 held-out windows)")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "roc_macro_all_models.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    for c, axp in enumerate(axes.flat):
        for mname in sources:
            crv = table[mname]["curves"][c]
            if crv is None:
                continue
            axp.plot(crv[0], crv[1], color=st[mname]["color"],
                     ls=st[mname]["ls"], lw=1.7,
                     label=f"{mname} ({table[mname]['aucs'][c]:.3f})")
        axp.plot([0, 1], [0, 1], "k--", lw=0.8)
        axp.set_xlim(0, 1)
        axp.set_ylim(0, 1)
        axp.set_title(names[c], fontsize=11)
        axp.set_xlabel("FPR", fontsize=9)
        axp.set_ylabel("TPR", fontsize=9)
        axp.tick_params(labelsize=8)
        axp.legend(loc="lower right", fontsize=7, framealpha=0.9)
    fig.suptitle("Per-class one-vs-rest ROC - XGBoost vs RandomForest vs "
                 "LightGBM vs LSTM", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(HERE, "roc_per_class_grid_all_models.png"), dpi=150)
    plt.close(fig)

    print(f"\nwrote roc_auc_all_models.csv, roc_macro_all_models.png, "
          f"roc_per_class_grid_all_models.png")


if __name__ == "__main__":
    main()