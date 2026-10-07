#!/usr/bin/env python3
"""Unified evaluation of the lithology classifiers (XGBoost / RandomForest /
LSTM / LightGBM).

All models are scored with the SAME numpy-only metric math (a port of the
sklearn definitions) so the numbers are directly comparable:

  accuracy, macro/weighted precision-recall-F1, balanced accuracy, log loss,
  and per-class precision / recall / F1 / support.

Run with the project's single virtual environment (root .venv), once per model:

  .venv/bin/python model_evaluation/evaluate_lithology_models.py xgb
  .venv/bin/python model_evaluation/evaluate_lithology_models.py rf
  .venv/bin/python model_evaluation/evaluate_lithology_models.py lstm
  .venv/bin/python model_evaluation/evaluate_lithology_models.py lgbm

Outputs (always written to <project_root>/model_evaluation/):
  results_<model>.json          full metrics for that model
  summary_all_models.csv        one row per evaluated model
  perclass_f1_models.csv        per-class F1 across all evaluated models
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "model_evaluation")

FORCE_NAMES = {
    30000: "Sandstone", 65000: "Shale", 65030: "Sandstone/Shale",
    70000: "Limestone", 70032: "Chalk", 74000: "Dolomite",
    80000: "Marl", 90000: "Coal", 99000: "Tuff",
}
EPS = 1e-12


def softmax_rows(M):
    e = np.exp(M - M.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def load_test_rows(test_path, feats, target="LITHOLOGY"):
    with open(test_path, encoding="utf-8-sig", newline="") as f:
        rdr = csv.DictReader(f)
        rows = [dict(r) for r in rdr]
    X = np.array([[float(r[c]) for c in feats] for r in rows], dtype=np.float64)
    y = np.array([float(r[target]) for r in rows])
    return X, y


def metrics_from_probs(y_true, probs, codes, names):
    """numpy-only port of sklearn's classification metrics (zero_division=0)."""
    y = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    pred = probs.argmax(axis=1)
    n = len(y)
    acc = float((pred == y).mean())

    clip = np.clip(probs, EPS, 1.0)
    ll = float(-np.log(clip[np.arange(n), y]).mean())

    n_cls = len(codes)
    per = []
    for i in range(n_cls):
        tp = int(((y == i) & (pred == i)).sum())
        fp = int(((y != i) & (pred == i)).sum())
        fn = int(((y == i) & (pred != i)).sum())
        sup = int((y == i).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per.append(dict(code=int(codes[i]), name=names[i], precision=prec,
                        recall=rec, f1=f1, support=sup))

    def mean_or_zero(vals):
        return float(np.mean(vals)) if vals else 0.0

    def weighted(vals, supports):
        s = float(sum(supports))
        return sum(v * w for v, w in zip(vals, supports)) / s if s else 0.0

    supports = [p["support"] for p in per]
    return dict(
        accuracy=acc,
        macro_precision=mean_or_zero([p["precision"] for p in per]),
        macro_recall=mean_or_zero([p["recall"] for p in per]),
        macro_f1=mean_or_zero([p["f1"] for p in per]),
        weighted_precision=weighted([p["precision"] for p in per], supports),
        weighted_recall=weighted([p["recall"] for p in per], supports),
        weighted_f1=weighted([p["f1"] for p in per], supports),
        balanced_accuracy=mean_or_zero([p["recall"] for p in per]),
        log_loss=ll,
        n_test=n,
        per_class=per,
    )


# ---------------------------------------------------------------- model runs

def run_xgb(args):
    import xgboost as xgb  # component1_geology/.venv
    codes = [int(c) for c in json.load(open(args.codes))]
    names = [FORCE_NAMES.get(c, f"Class_{c}") for c in codes]
    X, y = load_test_rows(args.test, args.features)
    y_idx = np.array([codes.index(int(v)) for v in y])
    bx = xgb.Booster()
    bx.load_model(args.model_path)
    margins = bx.predict(xgb.DMatrix(X), output_margin=True)
    probs = softmax_rows(margins)
    return "XGBoost", codes, names, y_idx, probs


def run_rf(args):
    import joblib  # random_forest_lithology/.venv
    rf = joblib.load(args.model_path)
    codes = [int(c) for c in rf["codes"]]
    names = [FORCE_NAMES.get(c, str(c)) for c in codes]
    feats = list(rf["features"])
    X, y = load_test_rows(args.test, feats)
    y_idx = np.array([codes.index(int(v)) for v in y])
    probs = np.asarray(rf["model"].predict_proba(X), dtype=np.float64)
    return "RandomForest", codes, names, y_idx, probs


def run_lgbm(args):
    import joblib  # root .venv (project venv with lightgbm)
    d = joblib.load(args.model_path)
    codes = [int(c) for c in d["codes"]]
    names = [FORCE_NAMES.get(c, str(c)) for c in codes]
    feats = list(d["features"])
    X, y = load_test_rows(args.test, feats)
    y_idx = np.array([codes.index(int(v)) for v in y])
    probs = np.asarray(d["model"].predict_proba(X), dtype=np.float64)
    return "LightGBM", codes, names, y_idx, probs


def run_lstm(args):
    sys.path.insert(0, args.seq_dir)  # lstm_model/: numpy + torch
    import torch
    from infer_lstm import LithoLSTM, load_model  # noqa: E402
    model, codes, ftr = load_model()
    model.eval()
    te = np.load(os.path.join(args.seq_dir, "seq_test.npz"))
    Xte, Yte = te["X"], te["y"]
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(Xte, dtype=np.float32)))
        probs = torch.softmax(logits, dim=1).numpy()
    y_idx = np.array([codes.index(int(v)) for v in Yte])
    names = [FORCE_NAMES.get(int(c), str(int(c))) for c in codes]
    return "LSTM", codes, names, y_idx, probs


# ---------------------------------------------------------------- outputs

def drop_model_rows(csv_path, model_name):
    """Remove previous rows for this model so re-runs don't duplicate it."""
    if not os.path.exists(csv_path):
        return
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    hdr = list(rows[0].keys()) if rows else None
    kept = [r for r in rows if r.get("model") != model_name]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(kept)


def save(model_name, m):
    out = os.path.join(OUT_DIR, f"results_{model_name.lower().replace(' ', '_')}.json")
    with open(out, "w") as f:
        json.dump({"model": model_name, **m}, f, indent=2)
    print(f"wrote {out}")

    summary = os.path.join(OUT_DIR, "summary_all_models.csv")
    hdr = ["model", "n_test", "accuracy", "macro_precision", "macro_recall",
           "macro_f1", "weighted_precision", "weighted_recall", "weighted_f1",
           "balanced_accuracy", "log_loss"]
    row = {k: m.get(k) for k in hdr[1:]}
    row["model"] = model_name
    drop_model_rows(summary, model_name)
    write_csv(summary, hdr, row)
    print(f"appended {model_name} -> {summary}")

    refresh_perclass()


def refresh_perclass():
    out = os.path.join(OUT_DIR, "perclass_f1_models.csv")
    results = sorted(f for f in os.listdir(OUT_DIR)
                     if f.startswith("results_") and f.endswith(".json"))
    if not results:
        return
    per = {}
    for fn in results:
        r = json.load(open(os.path.join(OUT_DIR, fn)))
        per[r["model"]] = {p["name"]: p["f1"] for p in r["per_class"]}
    classes = list(next(iter(per.values())).keys())
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Class"] + list(per.keys()))
        for c in classes:
            w.writerow([c] + [round(per[m][c], 4) for m in per])
    print(f"wrote {out}")


def write_csv(path, hdr, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in row.items()})


def print_table(model_name, m):
    print()
    print(f"=== {model_name} ===")
    print(f"  accuracy          {m['accuracy']:.4f}   (n={m['n_test']})")
    print(f"  macro F1          {m['macro_f1']:.4f}   (P {m['macro_precision']:.4f} / R {m['macro_recall']:.4f})")
    print(f"  weighted F1       {m['weighted_f1']:.4f}")
    print(f"  balanced accuracy {m['balanced_accuracy']:.4f}")
    print(f"  log loss          {m['log_loss']:.4f}")
    print(f"  {'class':<18}{'prec':>8}{'rec':>8}{'f1':>8}{'n':>8}")
    for p in m["per_class"]:
        print(f"  {p['name']:<18}{p['precision']:8.3f}{p['recall']:8.3f}"
              f"{p['f1']:8.3f}{p['support']:8d}")


MODEL_PATHS = {
    "xgb": os.path.join(ROOT, "component1_geology", "xgboost_lithology.json"),
    "rf": os.path.join(ROOT, "random_forest_lithology", "random_forest_lithology.pkl"),
    "lstm": os.path.join(ROOT, "lstm_model", "lstm_lithology.pt"),
    "lgbm": os.path.join(ROOT, "component1_geology_lightgbm", "lightgbm_lithology.pkl"),
}
RUNNERS = {"xgb": run_xgb, "rf": run_rf, "lstm": run_lstm, "lgbm": run_lgbm}


def build_args(model_choice):
    """Default argument namespace for a model runner (reusable by other scripts)."""
    args = argparse.Namespace()
    args.model = model_choice
    args.test = os.path.join(ROOT, "component1_geology", "test.csv")
    args.codes = os.path.join(ROOT, "component1_geology", "lithology_codes.json")
    args.seq_dir = os.path.join(ROOT, "lstm_model")
    with open(os.path.join(ROOT, "component1_geology", "train.csv"),
              encoding="utf-8-sig", newline="") as f:
        thr = csv.DictReader(f).fieldnames
    args.features = [c for c in thr if c != "LITHOLOGY"]
    args.model_path = MODEL_PATHS[model_choice]
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(RUNNERS))
    ap.add_argument("--test", default=None)
    ap.add_argument("--features", default=None,
                    help="CSV with the 64 feature names (else derived from train.csv header)")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--codes", default=None)
    ap.add_argument("--seq-dir", default=None)
    cli = ap.parse_args()

    ns = build_args(cli.model)
    for k in ("test", "features", "model_path", "codes", "seq_dir"):
        v = getattr(cli, k)
        if v is not None:
            setattr(ns, k, v)

    os.makedirs(OUT_DIR, exist_ok=True)
    name, codes, names, y, probs = RUNNERS[ns.model](ns)
    m = metrics_from_probs(y, probs, codes, names)
    print_table(name, m)
    save(name, m)


if __name__ == "__main__":
    main()
