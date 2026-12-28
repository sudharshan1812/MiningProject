import argparse
import json

import numpy as np
import xgboost as xgb

from maintenance_features import (
    MACHINE_STATE_COLUMNS, load_dataset, engineer,
)
from maintenance_metrics import apply_platt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/predictive_maintenance.csv")
    ap.add_argument("--output", default="output/machine_state.csv")
    args = ap.parse_args()

    meta = json.load(open("maintenance_feature_metadata.json"))
    threshold = meta["selected_threshold"]
    cal = meta["calibration"]

    rows = load_dataset(args.input)
    X = engineer(rows)

    model = xgb.Booster()
    model.load_model("maintenance_xgboost.json")
    p = model.predict(xgb.DMatrix(X))
    if cal["applied"]:
        p = apply_platt(p, cal["params"][0], cal["params"][1])

    idx = np.argmax(X[:, 10:13], axis=1)
    types = [["L", "M", "H"][i] for i in idx]

    header = MACHINE_STATE_COLUMNS
    with open(args.output, "w", encoding="utf-8-sig") as f:
        f.write(",".join(header) + "\n")
        for i, r in enumerate(rows):
            air, proc, rpm, torque, wear = (float(r[c]) for c in [
                "Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"])
            temp_delta = proc - air
            values = {
                "Sample_ID": i + 1,
                "Machine_Type": types[i],
                "Air_Temperature": air,
                "Process_Temperature": proc,
                "Temperature_Delta": temp_delta,
                "Rotational_Speed": rpm,
                "Torque": torque,
                "Mechanical_Load": torque * rpm,
                "Torque_RPM_Ratio": torque / rpm if rpm != 0 else 0.0,
                "Tool_Wear": wear,
                "Wear_Torque": wear * torque,
                "Wear_Temperature": wear * temp_delta,
                "Failure_Probability": float(p[i]),
                "Predicted_Failure": int(p[i] >= threshold),
            }
            line = [f"{values[c]:.6f}" if c == "Failure_Probability"
                    else f"{values[c]:.4f}" if isinstance(values[c], float)
                    else str(values[c]) for c in header]
            f.write(",".join(line) + "\n")

    n_pred = int((p >= threshold).sum())
    print(f"{args.input}: {len(rows)} rows -> {args.output}")
    print(f"Threshold {threshold}: Predicted_Failure=1 in {n_pred} rows")
    print(f"Failure_Probability range: [{p.min():.4f}, {p.max():.4f}] mean={p.mean():.4f}")
    print(f"Calibration applied: {cal['applied']}")


if __name__ == "__main__":
    main()