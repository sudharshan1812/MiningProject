import argparse
import csv
import joblib

import numpy as np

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="CSV with the same engineered feature columns")
    ap.add_argument("--model", default="random_forest_lithology.pkl")
    ap.add_argument("--codes", default="lithology_codes.json")
    ap.add_argument("--output", default="predictions_random_forest.csv")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    feats = bundle["features"]
    names = [FORCE_NAMES.get(int(c), f"Class_{int(c)}") for c in bundle["codes"]]

    header, rows = load_csv(args.input)
    missing = [c for c in feats if c not in header]
    if missing:
        print(f"ERROR: input CSV is missing required features: {missing}")
        print(f"Expected {len(feats)} feature columns, found "
              f"{len([c for c in feats if c in header])}.")
        raise SystemExit(1)

    X = np.array([[float(r[c]) for c in feats] for r in rows])
    proba = model.predict_proba(X)
    pred_i = np.argmax(proba, axis=1)
    conf = proba[np.arange(len(proba)), pred_i]
    checksum = np.abs(proba.sum(axis=1) - 1.0).max()
    print(f"input: {len(rows)} rows x {X.shape[1]} features "
          f"(max |sum(P)-1| = {checksum:.2e})")

    slug = [n.replace("/", "_") for n in names]
    hdr = ["Sample_ID"] + [f"P_{s}" for s in slug] + \
          ["Predicted_Lithology", "Prediction_Confidence"]
    with open(args.output, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr)
        w.writeheader()
        for i in range(len(rows)):
            row = {"Sample_ID": i + 1}
            for j, s in enumerate(slug):
                row[f"P_{s}"] = f"{proba[i, j]:.10g}"
            row["Predicted_Lithology"] = names[pred_i[i]]
            row["Prediction_Confidence"] = f"{conf[i]:.10g}"
            w.writerow(row)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()