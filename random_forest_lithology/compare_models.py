import argparse
import csv
import json
import os

import joblib

import numpy as np
import xgboost as xgb
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             log_loss, precision_recall_fscore_support)

FORCE_NAMES = {
    30000: "Sandstone", 65000: "Shale", 65030: "Sandstone/Shale",
    70000: "Limestone", 70032: "Chalk", 74000: "Dolomite",
    80000: "Marl", 90000: "Coal", 99000: "Tuff",
}


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
    return reader.fieldnames, rows


def softmax_rows(M):
    e = np.exp(M - M.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def load_lightgbm(path):
    """Load the LightGBM joblib artifact; None if absent."""
    if not path or not os.path.exists(path):
        return None
    return joblib.load(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="../component1_geology/test.csv")
    ap.add_argument("--xgboost", default="../component1_geology/xgboost_lithology.json")
    ap.add_argument("--codes", default="../component1_geology/lithology_codes.json")
    ap.add_argument("--rf", default="random_forest_lithology.pkl")
    ap.add_argument(
        "--lightgbm",
        default=os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "component1_geology_lightgbm",
            "lightgbm_lithology.pkl"),
        help="LightGBM joblib artifact (component1_geology_lightgbm); "
             "skipped if absent")
    args = ap.parse_args()

    thr, tr = load_csv("../component1_geology/train.csv")
    teh, te = load_csv(args.test)
    target = "LITHOLOGY" if "LITHOLOGY" in thr else "FORCE_2020_LITHOFACIES_LITHOLOGY"
    feats = [c for c in thr if c != target]
    Xte = np.array([[float(r[c]) for c in feats] for r in te])
    codes = json.load(open(args.codes))
    code2idx = {int(c): i for i, c in enumerate(codes)}
    yte = np.array([code2idx[int(float(r[target]))] for r in te])
    names = [FORCE_NAMES.get(int(c), f"Class_{int(c)}") for c in codes]

    rf = joblib.load(args.rf)
    if list(rf["features"]) != feats:
        print("WARNING: RF feature list differs from XGBoost feature list!")
    p_rf = rf["model"].predict_proba(Xte)

    bx = xgb.Booster()
    bx.load_model(args.xgboost)
    margins = bx.predict(xgb.DMatrix(Xte), output_margin=True)
    p_xgb = softmax_rows(margins)

    def metrics(p):
        pred = np.argmax(p, axis=1)
        acc = accuracy_score(yte, pred)
        bal = balanced_accuracy_score(yte, pred)
        ll = log_loss(yte, p)
        mp, mr, mf, _ = precision_recall_fscore_support(
            yte, pred, average="macro", zero_division=0)
        rp, rr, rfl, _ = precision_recall_fscore_support(
            yte, pred, average="weighted", zero_division=0)
        return dict(acc=acc, bal=bal, ll=ll, mf=mf,
                    mprec=mp, mrec=mr, wf=rfl), pred

    mx, pred_x = metrics(p_xgb)
    mr, pred_r = metrics(p_rf)

    lgb_art = load_lightgbm(args.lightgbm)
    ml = pred_l = None
    f1_l = None
    if lgb_art is not None:
        if list(lgb_art["features"]) != feats:
            print("WARNING: LightGBM feature list differs from XGBoost feature list!")
        p_lgb = np.asarray(lgb_art["model"].predict_proba(Xte), dtype=np.float64)
        ml, pred_l = metrics(p_lgb)
        f1_l = {}
        print(f"\nLightGBM: loaded {args.lightgbm}")

    f1_x, f1_r = {}, {}
    for i, c in enumerate(codes):
        name = names[i]
        ix = (yte == i) & (pred_x == i)
        fx = 2 * float(ix.sum()) / max(float((yte == i).sum())
                                        + float((pred_x == i).sum()), 1e-12)
        ir = (yte == i) & (pred_r == i)
        fr2 = 2 * float(ir.sum()) / max(float((yte == i).sum())
                                        + float((pred_r == i).sum()), 1e-12)
        f1_x[name], f1_r[name] = fx, fr2
        if f1_l is not None:
            il = (yte == i) & (pred_l == i)
            fl2 = 2 * float(il.sum()) / max(float((yte == i).sum())
                                            + float((pred_l == i).sum()), 1e-12)
            f1_l[name] = fl2

    print()
    print("=" * 60)
    print("MODEL COMPARISON (same 80/20 split, seed 42, 64 features, 9 classes)")
    print("=" * 60)
    hdr = ["Model", "Accuracy", "Macro_F1", "Weighted_F1",
           "Balanced_Accuracy", "Log_Loss"]
    rows = [
        ["XGBoost", round(mx["acc"], 4), round(mx["mf"], 4),
         round(mx["wf"], 4), round(mx["bal"], 4), round(mx["ll"], 4)],
        ["RandomForest", round(mr["acc"], 4), round(mr["mf"], 4),
         round(mr["wf"], 4), round(mr["bal"], 4), round(mr["ll"], 4)],
    ]
    if ml is not None:
        rows.append(["LightGBM", round(ml["acc"], 4), round(ml["mf"], 4),
                     round(ml["wf"], 4), round(ml["bal"], 4), round(ml["ll"], 4)])
    print(f"{hdr[0]:<14}{hdr[1]:>10}{hdr[2]:>10}{hdr[3]:>12}"
          f"{hdr[4]:>16}{hdr[5]:>10}")
    for r in rows:
        print(f"{r[0]:<14}{r[1]:>10}{r[2]:>10}{r[3]:>12}{r[4]:>16}{r[5]:>10}")

    print("\nPer-class F1:")
    print(f"{'Class':<18}{'XGBoost_F1':>12}{'RandomForest_F1':>16}"
          + (f"{'LightGBM_F1':>14}" if f1_l is not None else ""))
    for c in names:
        line = f"{c:<18}{f1_x[c]:>12.4f}{f1_r[c]:>16.4f}"
        if f1_l is not None:
            line += f"{f1_l[c]:>14.4f}"
        print(line)

    with open("comparison_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)
        w.writerow([])
        pc_hdr = ["Class", "XGBoost_F1", "RandomForest_F1"]
        if f1_l is not None:
            pc_hdr.append("LightGBM_F1")
        w.writerow(pc_hdr)
        for c in names:
            row = [c, round(f1_x[c], 4), round(f1_r[c], 4)]
            if f1_l is not None:
                row.append(round(f1_l[c], 4))
            w.writerow(row)
    print("\nsaved comparison_results.csv")

    print("\nVerdict note: metrics above are on the identical held-out test set;")
    print("model choice should weigh Macro-F1 and rare-class behavior, not accuracy alone.")


if __name__ == "__main__":
    main()