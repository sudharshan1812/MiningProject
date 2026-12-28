#!/usr/bin/env python3
"""Component 1: build Geological State Vectors from predictions.csv.

  predictions.csv + hardness_lookup.csv + saved booster
        -> geological_state.csv      (compact state vectors)
        -> geological_state_full.csv (64 features + probs + stats + RMSI)

No retraining: softmax/softprob train the same model; probabilities are
recovered from raw margins + softmax.
"""
import csv
import json
import os

import numpy as np
import xgboost as xgb

LAS_DIR = os.path.dirname(os.path.abspath(__file__))
FORCE_CODES = {
    30000: "Sandstone", 65030: "Sandstone/Shale", 65000: "Shale",
    80000: "Marl", 74000: "Dolomite", 70000: "Limestone", 70032: "Chalk",
    88000: "Halite", 86000: "Anhydrite", 99000: "Tuff", 90000: "Coal",
    93000: "Basement",
}
LOOKUP_KEY = {
    30000: "Sandstone", 65030: "Siliciclastic", 65000: "Shale",
    80000: "Marl", 74000: "Dolostone", 70000: "Limestone", 70032: "Chalk",
    88000: "Chemical", 86000: "Gypsum", 99000: "Tuff (Unwelded)",
    90000: "Coal", 93000: "Plutonic",
}
FALLBACK = dict(Mean=40.0, Std=13.0, Median=40.0,
                **{"25th": 30.0, "75th": 50.0, "90th": 60.0})
KNOWN = {"TRUE_LITHOLOGY", "PREDICTED_LITHOLOGY",
         "HARDNESS_MEAN", "HARDNESS_STD", "HARDNESS_MEDIAN"}


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main():
    preds = read_csv(os.path.join(LAS_DIR, "predictions.csv"))
    hard = read_csv(os.path.join(LAS_DIR, "hardness_lookup.csv"))
    hard = {r["Lithologic group"]: r for r in hard}
    meds = np.array([float(r["Median"]) for r in hard.values()])
    rmin, rmax = meds.min(), meds.max()

    bst = xgb.Booster()
    bst.load_model(os.path.join(LAS_DIR, "xgboost_lithology.json"))
    with open(os.path.join(LAS_DIR, "lithology_codes.json")) as f:
        codes = json.load(f)
    codes = [int(c) for c in codes]
    ftr = [c for c in preds[0] if c not in KNOWN]

    X = np.array([[float(r[c]) for c in ftr] for r in preds], dtype=float)
    probs = softmax(bst.predict(xgb.DMatrix(X), output_margin=True))
    pnames = ["P_" + FORCE_CODES.get(c, str(c)).replace("/", "_").replace(" ", "_")
              for c in codes]

    com_hdr = (["Sample_ID"] + pnames +
               ["Predicted_Lithology", "Lithology_Confidence",
                "Rock_Mean", "Rock_Std", "Rock_Median",
                "Rock_P25", "Rock_P75", "Rock_P90", "RMSI"])
    ful_hdr = ftr + ["TRUE_LITHOLOGY"] + pnames + \
              ["Predicted_Lithology", "Lithology_Confidence",
               "Rock_Mean", "Rock_Std", "Rock_Median",
               "Rock_P25", "Rock_P75", "Rock_P90", "RMSI"]

    with open(os.path.join(LAS_DIR, "geological_state.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=com_hdr)
        w.writeheader()
        for i, r in enumerate(preds):
            p = probs[i]
            j = int(p.argmax())
            code, conf = codes[j], float(p[j])
            st = hard.get(LOOKUP_KEY.get(code), FALLBACK) if LOOKUP_KEY.get(code) else FALLBACK
            median = float(st["Median"])
            row = {pn: p[k] for k, pn in enumerate(pnames)}
            row.update(Sample_ID=i + 1,
                       Predicted_Lithology=FORCE_CODES.get(code, str(code)),
                       Lithology_Confidence=conf,
Rock_Mean=st["Mean"], Rock_Std=st["Std"],
                    Rock_Median=st["Median"],
                    Rock_P25=st.get("25th", FALLBACK["25th"]),
                    Rock_P75=st.get("75th", FALLBACK["75th"]),
                    Rock_P90=st.get("90th", FALLBACK["90th"]),
                    RMSI=(median - rmin) / (rmax - rmin))
            w.writerow(row)
    print("geological_state.csv written")

    with open(os.path.join(LAS_DIR, "geological_state_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ful_hdr)
        w.writeheader()
        for i, (r, p) in enumerate(zip(preds, probs)):
            j = int(p.argmax())
            code, conf = codes[j], float(p[j])
            st = hard.get(LOOKUP_KEY.get(code), FALLBACK) if LOOKUP_KEY.get(code) else FALLBACK
            median = float(st["Median"])
            row = {c: r[c] for c in ftr}
            row["TRUE_LITHOLOGY"] = r.get("TRUE_LITHOLOGY", "")
            row.update({pn: p[k] for k, pn in enumerate(pnames)})
            row.update(Predicted_Lithology=FORCE_CODES.get(code, str(code)),
                       Lithology_Confidence=conf,
                       Rock_Mean=st["Mean"], Rock_Std=st["Std"],
                       Rock_Median=st["Median"],
                       Rock_P25=st.get("25th", FALLBACK["25th"]),
                       Rock_P75=st.get("75th", FALLBACK["75th"]),
                       Rock_P90=st.get("90th", FALLBACK["90th"]),
                       RMSI=(median - rmin) / (rmax - rmin))
            w.writerow(row)
    print("geological_state_full.csv written")
    print(f"rows: {len(preds)}, probability columns sum to ~1 per row "
          f"(check: {float(probs[0].sum()):.3f})")


if __name__ == "__main__":
    main()