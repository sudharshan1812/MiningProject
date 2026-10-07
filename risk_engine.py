#!/usr/bin/env python3
"""risk_engine.py - real-model fusion risk for one custom input row.

Backend for app.py's interactive risk explorer. Runs under the project venv
(numpy + xgboost) so the terminal app itself can stay stdlib-only.

Modes:
  --ranges    print UI metadata as JSON: per-field live min/max/percentiles
              read from the data files, machine types, lithology classes +
              hardness medians, fusion weights/thresholds, model threshold.
  --compute   read one input row as JSON on stdin, print the full risk result
              as JSON (real maintenance XGBoost failure probability + the same
              fusion math as component3_fusion/fusion.py + config.json).

Notes:
  - Telemetry inputs are clamped to the raw-data min/max before use.
  - Hardness_N normalizes Expected_Hardness against the theoretical class-
    hardness min/max (config.json class_hardness values), matching the web
    calculator. fusion.py instead uses dataset-derived bounds, so for the
    same lithology mix the two Hardness_N values differ slightly.

Input JSON (--compute):
  {
    "type": "L"|"M"|"H",
    "air_temp": 298.1, "process_temp": 308.6, "rpm": 1503.0,
    "torque": 40.1, "tool_wear": 108.0,
    "lithology": {"Sandstone": 0.35, ..., "Coal": 0.005}   # sums to 1
  }
"""
import csv
import json
import os
import sys
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
MACHINE_DATA = os.path.join(ROOT, "component2_machine", "data",
                            "predictive_maintenance.csv")
MACHINE_STATE = os.path.join(ROOT, "component2_machine", "output",
                             "machine_state.csv")
MODEL = os.path.join(ROOT, "component2_machine", "maintenance_xgboost.json")
META = os.path.join(ROOT, "component2_machine",
                    "maintenance_feature_metadata.json")
CONFIG = os.path.join(ROOT, "component3_fusion", "config.json")

sys.path.insert(0, os.path.join(ROOT, "component2_machine"))
from maintenance_features import engineer  # noqa: E402
from maintenance_metrics import apply_platt  # noqa: E402

# form keys -> raw CSV column / unit
MACH_FIELDS = [
    ("air_temp", "Air temperature [K]", "K"),
    ("process_temp", "Process temperature [K]", "K"),
    ("rpm", "Rotational speed [rpm]", "rpm"),
    ("torque", "Torque [Nm]", "Nm"),
    ("tool_wear", "Tool wear [min]", "min"),
]
# machine_state.csv columns used for fusion normalization bounds
BOUND_COLS = ("Torque", "Rotational_Speed", "Tool_Wear", "Temperature_Delta",
              "Mechanical_Load", "Failure_Probability")


def load_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def load_config():
    with open(CONFIG) as f:
        return json.load(f)


def class_hardness(cfg):
    return {k: float(v) for k, v in cfg["class_hardness"].items()
            if isinstance(v, (int, float))}


@lru_cache(maxsize=1)
def load_meta():
    with open(META) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def model_and_meta():
    import xgboost as xgb
    bst = xgb.Booster()
    bst.load_model(MODEL)
    return bst, load_meta()


def percentile_bounds(rows, col):
    vals = np.array([float(r[col]) for r in rows])
    return {
        "min": float(vals.min()), "max": float(vals.max()),
        "p05": float(np.percentile(vals, 5)),
        "p25": float(np.percentile(vals, 25)),
        "p50": float(np.percentile(vals, 50)),
        "p75": float(np.percentile(vals, 75)),
        "p90": float(np.percentile(vals, 90)),
        "p95": float(np.percentile(vals, 95)),
    }


@lru_cache(maxsize=1)
def operating_bounds():
    """min/max per machine_state column (as fusion.py), with raw-data fallback."""
    if os.path.exists(MACHINE_STATE):
        rows = load_rows(MACHINE_STATE)
        return {c: (float(np.min([float(r[c]) for r in rows])),
                    float(np.max([float(r[c]) for r in rows])))
                for c in BOUND_COLS}
    # fallback: derive from raw telemetry
    raw = load_rows(MACHINE_DATA)
    tor = np.array([float(r["Torque [Nm]"]) for r in raw])
    rpm = np.array([float(r["Rotational speed [rpm]"]) for r in raw])
    wear = np.array([float(r["Tool wear [min]"]) for r in raw])
    air = np.array([float(r["Air temperature [K]"]) for r in raw])
    proc = np.array([float(r["Process temperature [K]"]) for r in raw])
    d = proc - air
    return {
        "Torque": (float(tor.min()), float(tor.max())),
        "Rotational_Speed": (float(rpm.min()), float(rpm.max())),
        "Tool_Wear": (float(wear.min()), float(wear.max())),
        "Temperature_Delta": (float(d.min()), float(d.max())),
        "Mechanical_Load": (float((tor * rpm).min()), float((tor * rpm).max())),
        "Failure_Probability": (0.0, 1.0),
    }


def ranges_payload():
    raw = load_rows(MACHINE_DATA)
    cfg = load_config()
    hard = class_hardness(cfg)
    meta = load_meta()
    types = [r["Type"] for r in raw]
    fields = []
    for key, col, unit in MACH_FIELDS:
        p = percentile_bounds(raw, col)
        vals = np.array([float(r[col]) for r in raw])
        step = 0.1 if p["min"] < 100 else 1
        fields.append({
            "key": key, "column": col, "unit": unit,
            "step": step,
            "decimals": 1 if step == 0.1 else 0,
            **p,
            "default": p["p50"],
        })
    return {
        "fields": fields,
        "types": sorted(set(types)),
        "default_type": max(set(types), key=types.count),
        "lithology": list(hard.keys()),
        "hardness": hard,
        "hardness_min": min(hard.values()),
        "hardness_max": max(hard.values()),
        "thresholds": {k: float(v) for k, v in cfg["risk_thresholds"].items()},
        "weights": cfg["weights"],
        "machine_weights": cfg["machine_weights"],
        "load_weights": cfg["load_weights"],
        "interaction_weights": cfg["interaction_weights"],
        "machine_threshold": float(meta["selected_threshold"]),
        "calibration_applied": bool(meta["calibration"]["applied"]),
        "bounds": {k: [float(lo), float(hi)]
                   for k, (lo, hi) in operating_bounds().items()},
    }


def norm(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo) if hi > lo else 0.0, 0.0, 1.0))


@lru_cache(maxsize=1)
def raw_bounds():
    raw = load_rows(MACHINE_DATA)
    out = {}
    for key, col, _ in MACH_FIELDS:
        vals = np.array([float(r[col]) for r in raw])
        out[key] = (float(vals.min()), float(vals.max()))
    return out


def compute(row):
    cfg = load_config()
    hard = class_hardness(cfg)
    hard_lo, hard_hi = min(hard.values()), max(hard.values())

    # clamp telemetry to the raw-data ranges (defensive: engine is a JSON API)
    rb = raw_bounds()
    t = str(row.get("type", "L")).upper()
    air = float(np.clip(float(row["air_temp"]), *rb["air_temp"]))
    proc = float(np.clip(float(row["process_temp"]), *rb["process_temp"]))
    rpm = float(np.clip(float(row["rpm"]), *rb["rpm"]))
    torque = float(np.clip(float(row["torque"]), *rb["torque"]))
    wear = float(np.clip(float(row["tool_wear"]), *rb["tool_wear"]))

    # --- 1. real failure probability from the maintenance XGBoost ---------
    data_row = {
        "Air temperature [K]": air,
        "Process temperature [K]": proc,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
        "Type": t,
    }
    import xgboost as xgb
    X = xgb.DMatrix(engineer([data_row]))
    bst, meta = model_and_meta()
    fp = float(bst.predict(X)[0])
    cal = meta["calibration"]
    if cal["applied"]:
        fp = float(apply_platt(np.array([fp]), cal["params"][0],
                               cal["params"][1])[0])
    threshold = float(meta["selected_threshold"])

    # --- 2. geology: expected hardness from lithology probabilities -------
    lith = row.get("lithology", {})
    total = sum(lith.values()) or 1.0
    exp_h = sum(float(lith.get(c, 0.0)) * hard[c] for c in hard) / total
    hard_n = norm(exp_h, hard_lo, hard_hi)

    # --- 3. fusion math (identical to fusion.py fuse_row) -----------------
    b = operating_bounds()
    temp_delta = proc - air
    torque_n = norm(torque, *b["Torque"])
    rpm_n = norm(rpm, *b["Rotational_Speed"])
    wear_n = norm(wear, *b["Tool_Wear"])
    temp_n = norm(temp_delta, *b["Temperature_Delta"])
    load_n = norm(torque * rpm, *b["Mechanical_Load"])

    lw = cfg["load_weights"]
    r_load = (lw["torque"] * torque_n + lw["rpm"] * rpm_n
              + lw["wear"] * wear_n + lw["temperature"] * temp_n)

    mw = cfg["machine_weights"]
    r_geo = hard_n
    r_mach = mw["failure_probability"] * fp + mw["operating_load"] * r_load
    iw = cfg["interaction_weights"]
    r_inter = (iw["hardness_torque"] * hard_n * torque_n
               + iw["hardness_wear"] * hard_n * wear_n
               + iw["hardness_failure"] * hard_n * fp)

    w = cfg["weights"]
    final = float(np.clip(w["geological"] * r_geo + w["machine"] * r_mach
                          + w["interaction"] * r_inter, 0.0, 1.0))

    th = cfg["risk_thresholds"]
    level = ("LOW" if final < th["low"] else
             "MODERATE" if final < th["moderate"] else
             "HIGH" if final < th["high"] else "CRITICAL")

    return {
        "machine_type": t,
        "temperature_delta": temp_delta,
        "failure_probability": round(fp, 6),
        "failure_prediction": int(fp >= threshold),
        "threshold": threshold,
        "expected_hardness": round(exp_h, 3),
        "hardness_n": round(hard_n, 4),
        "norms": {"torque": round(torque_n, 4), "rpm": round(rpm_n, 4),
                  "wear": round(wear_n, 4), "temp": round(temp_n, 4),
                  "load": round(load_n, 4)},
        "r_load": round(r_load, 4),
        "r_geo": round(r_geo, 4),
        "r_mach": round(r_mach, 4),
        "r_inter": round(r_inter, 4),
        "final_risk": round(final, 4),
        "risk_level": level,
    }


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--ranges":
        print(json.dumps(ranges_payload(), indent=1))
        return
    row = json.load(sys.stdin)
    print(json.dumps(compute(row), indent=1))


if __name__ == "__main__":
    main()
