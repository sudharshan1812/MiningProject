import argparse
import csv
import json
import joblib
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             log_loss, precision_recall_fscore_support)

FORCE_NAMES = {
    30000: "Sandstone", 65000: "Shale", 65030: "Sandstone/Shale",
    70000: "Limestone", 70032: "Chalk", 74000: "Dolomite",
    80000: "Marl", 90000: "Coal", 99000: "Tuff",
}

EXCLUDE_COLUMNS = {
    "FORCE_2020_LITHOFACIES_LITHOLOGY", "LITHOLOGY", "TRUE_LITHOLOGY",
    "PREDICTED_LITHOLOGY", "HARDNESS_MEAN", "HARDNESS_STD", "HARDNESS_MEDIAN",
    "Sample_ID", "WELL_ID", "WELL", "WEL", "DEPTH", "DEPT", "MD",
}

RF_PARAMS = dict(
    n_estimators=500,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = [dict(r) for r in reader]
    return header, rows


def pick_target(header):
    for cand in ("FORCE_2020_LITHOFACIES_LITHOLOGY", "LITHOLOGY"):
        if cand in header:
            return cand
    hits = [c for c in header if "LITHOLOGY" in c.upper()]
    if hits:
        return hits[0]
    raise SystemExit("no target lithology column found")


def select_features(header, target):
    feats = []
    for c in header:
        if c == target or c in EXCLUDE_COLUMNS:
            continue
        if any(c.upper().startswith(k) for k in ("HARDNESS", "P_", "PREDICTED")):
            continue
        feats.append(c)
    return feats


def parse_matrix(rows, cols):
    X = np.empty((len(rows), len(cols)), dtype=float)
    bad = []
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = r[c]
            if v in ("", "nan", "NaN", "None", "inf", "-inf"):
                bad.append((i, c))
                X[i, j] = np.nan
            else:
                X[i, j] = float(v)
    if bad:
        nan_rows = sorted({i for i, _ in bad})
        print(f"WARNING: {len(bad)} invalid values found. "
              f"Removing {len(nan_rows)} affected rows (not silently imputed).")
        keep = np.ones(len(rows), dtype=bool)
        keep[nan_rows] = False
        return X[keep], keep
    return X, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="../component1_geology/train.csv")
    ap.add_argument("--test", default="../component1_geology/test.csv")
    ap.add_argument("--well-split", action="store_true",
                    help="optional well-level split (needs WELL_ID column; not used by default)")
    args = ap.parse_args()

    thr, tr = load_csv(args.train)
    teh, te = load_csv(args.test)
    target = pick_target(thr)
    feats = select_features(thr, target)
    miss = [c for c in feats if c not in teh]
    if miss:
        print("WARNING: test set missing features:", miss)

    Xtr, _ = parse_matrix(tr, feats)
    Xte, te_keep = parse_matrix(te, feats)
    ytr = np.array([int(float(r[target])) for r in tr])
    yte = np.array([int(float(r[target])) for r in te])
    if te_keep is not None:
        yte = yte[te_keep]
        te = [r for r, k in zip(te, te_keep) if k]
    codes = np.unique(np.concatenate([ytr, yte]))
    code2idx = {int(c): i for i, c in enumerate(codes)}
    ytr_i = np.array([code2idx[int(v)] for v in ytr])
    yte_i = np.array([code2idx[int(v)] for v in yte])

    print("=" * 60)
    print("Random Forest Lithology Classification")
    print("=" * 60)
    print(f"train rows: {len(tr)}   test rows: {len(te)}")
    print(f"features: {len(feats)}")
    print(f"classes detected: {len(codes)}")
    from collections import Counter
    for c, n in Counter(map(int, ytr)).most_common():
        name = FORCE_NAMES.get(c, f"Class_{c}")
        if n < 200:
            print(f"  WARNING: class {name} ({c}) is rare: {n} train samples")
    print(f"RF params: {RF_PARAMS}")

    if args.well_split:
        print("well-level split requested; ignoring default split above "
              "only if WELL_ID present (see README)")

    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(Xtr, ytr_i)
    print(f"fitted {clf.n_estimators} trees on {Xtr.shape[0]} x {Xtr.shape[1]}")

    proba = clf.predict_proba(Xte)
    pred_i = np.argmax(proba, axis=1)
    conf = proba[np.arange(len(proba)), pred_i]

    acc = accuracy_score(yte_i, pred_i)
    bal = balanced_accuracy_score(yte_i, pred_i)
    ll = log_loss(yte_i, proba)
    p, r, f, _ = precision_recall_fscore_support(yte_i, pred_i, average="macro")
    pw, rw, fw, _ = precision_recall_fscore_support(yte_i, pred_i, average="weighted")
    print(f"\nTest Accuracy:      {acc:.4f}")
    print(f"Macro Precision:    {p:.4f}")
    print(f"Macro Recall:       {r:.4f}")
    print(f"Macro F1:           {f:.4f}")
    print(f"Weighted F1:        {fw:.4f}")
    print(f"Balanced Accuracy:  {bal:.4f}")
    print(f"Log Loss:           {ll:.4f}")

    names = [FORCE_NAMES.get(int(c), f"Class_{int(c)}") for c in codes]
    print("\nPer-class report:")
    print(classification_report(yte_i, pred_i, labels=list(range(len(codes))),
                                target_names=names, digits=4))

    pp, rr, ff, ss = precision_recall_fscore_support(
        yte_i, pred_i, labels=list(range(len(codes))), zero_division=0)
    cls_rows = [(c, float(pp[i]), float(rr[i]), float(ff[i]), int(ss[i]))
                for i, c in enumerate(names)]
    with open("classification_report_random_forest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Class", "Precision", "Recall", "F1", "Support"])
        for row in cls_rows:
            w.writerow([row[0], round(row[1], 4), round(row[2], 4),
                        round(row[3], 4), row[4]])
        macro = [np.mean(x) for x in (pp, rr, ff)]
        w.writerow(["macro avg", round(float(macro[0]), 4),
                    round(float(macro[1]), 4), round(float(macro[2]), 4),
                    int(np.sum(ss))])
        sur = ss / ss.sum()
        ww = [np.average(x, weights=sur) for x in (pp, rr, ff)]
        w.writerow(["weighted avg", round(float(ww[0]), 4),
                    round(float(ww[1]), 4), round(float(ww[2]), 4),
                    int(np.sum(ss))])
    print("saved classification_report_random_forest.csv")

    cm = confusion_matrix(yte_i, pred_i, labels=list(range(len(codes))))
    with open("confusion_matrix_random_forest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true\\pred"] + names)
        for i, row in enumerate(cm):
            w.writerow([names[i]] + list(row))
    print("saved confusion_matrix_random_forest.csv")

    imp = sorted(zip(feats, clf.feature_importances_), key=lambda kv: kv[1],
                 reverse=True)
    with open("feature_importance.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Feature", "Importance", "Rank"])
        for rank, (fi, im) in enumerate(imp, 1):
            w.writerow([fi, round(float(im), 6), rank])
    print("saved feature_importance.csv")
    print("\nTop 20 features:")
    for fi, im in imp[:20]:
        print(f"  {fi}: {im:.4f}")

    with open("lithology_codes.json", "w") as fh:
        json.dump([int(c) for c in codes], fh, indent=2)

    sample_id = list(range(1, len(te) + 1))
    slug = [n.replace("/", "_") for n in names]
    hdr = ["Sample_ID"] + [f"P_{s}" for s in slug] + \
          ["Predicted_Lithology", "Prediction_Confidence"]
    with open("predictions_random_forest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr)
        w.writeheader()
        for i in range(len(te)):
            row = {"Sample_ID": sample_id[i]}
            for j, s in enumerate(slug):
                row[f"P_{s}"] = f"{proba[i, j]:.10g}"
            row["Predicted_Lithology"] = names[pred_i[i]]
            row["Prediction_Confidence"] = f"{conf[i]:.10g}"
            w.writerow(row)
    print("saved predictions_random_forest.csv")

    joblib.dump({"model": clf, "features": feats,
               "codes": [int(c) for c in codes], "names": names,
               "rf_params": RF_PARAMS, "target_column": target},
              "random_forest_lithology.pkl", compress=3)
    print("saved random_forest_lithology.pkl")

    metrics = {
        "accuracy": round(acc, 4), "macro_precision": round(p, 4),
        "macro_recall": round(r, 4), "macro_f1": round(f, 4),
        "weighted_f1": round(fw, 4), "balanced_accuracy": round(bal, 4),
        "log_loss": round(ll, 4), "n_train": len(tr), "n_test": len(te),
        "n_features": len(feats), "n_classes": len(codes),
        "classes": {str(int(c)): {"name": names[i], "test_support": int(np.sum(yte_i == i))}
                    for i, c in enumerate(codes)},
        "train_class_counts": {FORCE_NAMES.get(int(c), f"Class_{int(c)}"): int(n)
                               for c, n in Counter(map(int, ytr)).most_common()},
        "rf_params": RF_PARAMS,
        "top_20_features": [fi for fi, _ in imp[:20]],
    }
    with open("metrics_random_forest.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print("saved metrics_random_forest.json")

    best = max(cls_rows, key=lambda r: r[3])
    worst = min(cls_rows, key=lambda r: r[3])
    print("\nSummary:")
    print(f"Best class: {best[0]} (F1 {best[3]:.4f}, support {best[4]})")
    print(f"Weakest class: {worst[0]} (F1 {worst[3]:.4f}, support {worst[4]})")


if __name__ == "__main__":
    main()