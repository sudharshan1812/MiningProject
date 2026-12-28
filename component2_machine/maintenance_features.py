import csv
import numpy as np

INPUT_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

ENGINEERED_FEATURES = [
    "Temperature_Delta",
    "Mechanical_Load",
    "Torque_RPM_Ratio",
    "Process_Air_Temp_Ratio",
    "Wear_Torque",
    "Wear_Temperature",
]

TYPE_LEVELS = ["L", "M", "H"]

FEATURE_NAMES = INPUT_FEATURES + ENGINEERED_FEATURES + ["Type_" + t for t in TYPE_LEVELS]

MACHINE_STATE_COLUMNS = [
    "Sample_ID", "Machine_Type", "Air_Temperature", "Process_Temperature",
    "Temperature_Delta", "Rotational_Speed", "Torque", "Mechanical_Load",
    "Torque_RPM_Ratio", "Tool_Wear", "Wear_Torque", "Wear_Temperature",
    "Failure_Probability", "Predicted_Failure",
]

RAW_HEADER = [
    "UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Machine failure",
    "TWF", "HDF", "PWF", "OSF", "RNF",
]


def load_dataset(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def engineer(rows):
    n = len(rows)
    out = np.empty((n, len(FEATURE_NAMES)), dtype=np.float64)
    for i, r in enumerate(rows):
        air = float(r["Air temperature [K]"])
        proc = float(r["Process temperature [K]"])
        rpm = float(r["Rotational speed [rpm]"])
        torque = float(r["Torque [Nm]"])
        wear = float(r["Tool wear [min]"])
        temp_delta = proc - air
        mech_load = torque * rpm
        ratio = torque / rpm if rpm != 0 else 0.0
        temp_ratio = proc / air
        out[i] = [
            air, proc, rpm, torque, wear,
            temp_delta, mech_load, ratio, temp_ratio, wear * torque, wear * temp_delta,
            int(r["Type"] == "L"), int(r["Type"] == "M"), int(r["Type"] == "H"),
        ]
    return out


def target(rows):
    return np.array([float(r["Machine failure"]) for r in rows])


def stratified_split(n, y, fracs=(0.70, 0.15, 0.15), seed=42):
    rng = np.random.default_rng(seed)
    folds = [[], [], []]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n1 = int(round(len(idx) * fracs[0]))
        n2 = int(round(len(idx) * (fracs[0] + fracs[1])))
        folds[0].extend(idx[:n1].tolist())
        folds[1].extend(idx[n1:n2].tolist())
        folds[2].extend(idx[n2:].tolist())
    return [np.array(sorted(f), dtype=int) for f in folds]
