import csv
import json

import numpy as np

ROW_LIMIT_SAMPLE = 50000


def load_config(path="config.json"):
    with open(path) as f:
        return json.load(f)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = [dict(r) for r in reader]
    return header, rows


def to_float(rows, col):
    return np.array([float(r[col]) for r in rows])


def inspect_catalog(files):
    for name, path in files.items():
        header, rows = read_csv(path)
        print(f"\n=== {name} ({path}) ===")
        print(f"rows: {len(rows)}   columns: {len(header)}")
        print("columns:", header)
        missing = {c: sum(1 for r in rows if r[c].strip() == "") for c in header}
        miss = {k: v for k, v in missing.items() if v}
        print("missing values:", miss if miss else "none")
        for c in header:
            vals = []
            ok = True
            for r in rows:
                try:
                    vals.append(float(r[c]))
                except ValueError:
                    ok = False
                    break
            if ok and len(vals) == len(rows):
                print(f"  {c}: range [{np.min(vals):.4g}, {np.max(vals):.4g}]")


def inspect_geology(path):
    header, rows = read_csv(path)
    print(f"\n=== geological_state.csv ===")
    print(f"rows: {len(rows)}   columns: {len(header)}")
    print("columns:", header)
    prob_cols = [c for c in header if c.startswith("P_") and c != "P_"]
    missing = {c: sum(1 for r in rows if r[c].strip() == "") for c in header}
    miss = {k: v for k, v in missing.items() if v}
    print("missing values:", miss if miss else "none")
    for c in header:
        vals = []
        ok = True
        for r in rows:
            try:
                vals.append(float(r[c]))
            except ValueError:
                ok = False
                break
        if ok and len(vals) == len(rows):
            print(f"  {c}: range [{np.min(vals):.4g}, {np.max(vals):.4g}]")
    lith = sorted(set(r["Predicted_Lithology"] for r in rows))
    print("unique lithologies:", lith)
    hard_vars = [c for c in header if "Rock_" in c or "RMSI" in c or "HARDNESS" in c]
    print("available hardness variables:", hard_vars)
    return header, rows


def inspect_machine(path):
    header, rows = read_csv(path)
    print(f"\n=== machine_state.csv ===")
    print(f"rows: {len(rows)}   columns: {len(header)}")
    print("columns:", header)
    missing = {c: sum(1 for r in rows if r[c].strip() == "") for c in header}
    miss = {k: v for k, v in missing.items() if v}
    print("missing values:", miss if miss else "none")
    for c in header:
        vals = []
        ok = True
        for r in rows:
            try:
                vals.append(float(r[c]))
            except ValueError:
                ok = False
                break
        if ok and len(vals) == len(rows):
            print(f"  {c}: range [{np.min(vals):.4g}, {np.max(vals):.4g}]")
    mach_vars = [c for c in header if c in (
        "Failure_Probability", "Mechanical_Load", "Torque", "Rotational_Speed",
        "Tool_Wear", "Temperature_Delta")]
    print("available machine variables:", mach_vars)
    return header, rows


def percentile_norm(x, low=5, high=95):
    p_lo, p_hi = np.percentile(x, [low, high])
    if p_hi <= p_lo:
        return np.zeros_like(x)
    return np.clip((x - p_lo) / (p_hi - p_lo), 0.0, 1.0)


def percentile_bounds(x, low=5, high=95):
    return np.percentile(x, [low, high])


def load_task(cfg):
    geo_header, geo_rows = read_csv(cfg["data"]["geological_state"])
    mac_header, mac_rows = read_csv(cfg["data"]["machine_state"])
    return geo_header, geo_rows, mac_header, mac_rows

def hardness_series(geo_rows):
    if "RMSI" in geo_rows[0]:
        return to_float(geo_rows, "RMSI")
    if "Rock_Median" in geo_rows[0]:
        h = to_float(geo_rows, "Rock_Median")
        lo, hi = np.min(h), np.max(h)
        return np.clip((h - lo) / (hi - lo) if hi > lo else 0.0, 0.0, 1.0)
    if "Rock_Mean" in geo_rows[0]:
        h = to_float(geo_rows, "Rock_Mean")
        lo, hi = np.min(h), np.max(h)
        return np.clip((h - lo) / (hi - lo) if hi > lo else 0.0, 0.0, 1.0)
    raise KeyError("no usable hardness variable in geological_state.csv")


def geological_risk(hard_n):
    return np.clip(hard_n, 0.0, 1.0)


def norm_bounds(cfg, mac_rows, col):
    return np.percentile(
        to_float(mac_rows, col),
        [cfg["normalization"]["low"], cfg["normalization"]["high"]])


def _norm_against(x, ref, low, high):
    p_lo, p_hi = np.percentile(ref, [low, high])
    if p_hi <= p_lo:
        return np.zeros_like(x, dtype=float)
    return np.clip((x - p_lo) / (p_hi - p_lo), 0.0, 1.0)


def machine_risk(cfg, fp, load_n, torque_n, wear_n, temp_n):
    mw = cfg["machine_weights"]
    return np.clip(
        mw["failure_probability"] * fp
        + mw["load"] * load_n
        + mw["torque"] * torque_n
        + mw["wear"] * wear_n
        + mw["temperature"] * temp_n, 0.0, 1.0)


def interaction_risk(cfg, hard_n, load_n, torque_n, wear_n):
    iw = cfg["interaction_weights"]
    return np.clip(
        iw["hardness_load"] * hard_n * load_n
        + iw["hardness_torque"] * hard_n * torque_n
        + iw["hardness_wear"] * hard_n * wear_n, 0.0, 1.0)


def final_risk(cfg, geo_r, mach_r, inter_r):
    w = cfg["weights"]
    return np.clip(
        w["geological"] * geo_r + w["machine"] * mach_r + w["interaction"] * inter_r,
        0.0, 1.0)


def risk_level(cfg, score):
    t = cfg["risk_thresholds"]
    if score < t["low"]:
        return "LOW"
    if score < t["moderate"]:
        return "MODERATE"
    if score < t["high"]:
        return "HIGH"
    return "CRITICAL"


def explain(cfg, geo_r, mach_r, inter_r):
    w = cfg["weights"]
    contrib = {
        "geological": w["geological"] * geo_r,
        "machine": w["machine"] * mach_r,
        "interaction": w["interaction"] * inter_r,
    }
    dom = max(contrib, key=lambda k: contrib[k])
    texts = {
        "geological": "risk driven primarily by geological hardness",
        "machine": "risk driven primarily by machine condition (failure probability / load / wear)",
        "interaction": "risk driven primarily by geological x machine interaction (hard rock under high machine stress)",
    }
    return texts[dom], dom


def score_arrays(cfg, hard_n, fp, load, torque, wear, temp_delta, mac_rows):
    fp = np.asarray(fp, dtype=float)
    load = np.asarray(load, dtype=float)
    torque = np.asarray(torque, dtype=float)
    wear = np.asarray(wear, dtype=float)
    temp_delta = np.asarray(temp_delta, dtype=float)
    hard_n = np.asarray(hard_n, dtype=float)
    lo, hi = cfg["normalization"]["low"], cfg["normalization"]["high"]
    load_n = _norm_against(load, to_float(mac_rows, "Mechanical_Load"), lo, hi)
    torque_n = _norm_against(torque, to_float(mac_rows, "Torque"), lo, hi)
    wear_n = _norm_against(wear, to_float(mac_rows, "Tool_Wear"), lo, hi)
    temp_n = _norm_against(temp_delta, to_float(mac_rows, "Temperature_Delta"), lo, hi)
    geo = geological_risk(hard_n)
    mach = machine_risk(cfg, fp, load_n, torque_n, wear_n, temp_n)
    inter = interaction_risk(cfg, hard_n, load_n, torque_n, wear_n)
    risk = final_risk(cfg, geo, mach, inter)
    return {
        "Hardness_N": hard_n, "Load_N": load_n, "Torque_N": torque_n,
        "Wear_N": wear_n, "Temperature_Delta_N": temp_n,
        "Geological_Risk": geo, "Machine_Risk": mach, "Interaction_Risk": inter,
        "Risk_Score": risk,
    }


RISK_HEADER = [
    "Scenario_ID", "Predicted_Lithology", "Hardness_Mean", "Hardness_Std",
    "Hardness_Median", "Hardness_N", "Failure_Probability", "Mechanical_Load",
    "Load_N", "Torque", "Torque_N", "Rotational_Speed", "Tool_Wear", "Wear_N",
    "Temperature_Delta", "Temperature_Delta_N", "Geological_Risk",
    "Machine_Risk", "Interaction_Risk", "Risk_Score", "Risk_Level",
    "Pair_Type", "Dominant_Factor", "Explanation"]


def output_row(mac_row, geo_row, cfg, s, scenario_id, pair_type):
    row = {"Scenario_ID": scenario_id, "Pair_Type": pair_type}
    if geo_row is not None:
        row["Predicted_Lithology"] = geo_row["Predicted_Lithology"]
        for src, dst in (("Rock_Mean", "Hardness_Mean"), ("Rock_Std", "Hardness_Std"),
                         ("Rock_Median", "Hardness_Median")):
            if src in geo_row and geo_row[src] != "":
                row[dst] = float(geo_row[src])
    else:
        row["Predicted_Lithology"] = "-"
    row["Hardness_N"] = round(float(s["Hardness_N"]), 4)
    for c in ("Failure_Probability", "Mechanical_Load", "Torque",
              "Rotational_Speed", "Tool_Wear", "Temperature_Delta"):
        if mac_row is not None:
            row[c] = round(float(mac_row[c]), 4)
        else:
            row[c] = ""
    row["Load_N"] = round(float(s["Load_N"]), 4)
    row["Torque_N"] = round(float(s["Torque_N"]), 4)
    row["Wear_N"] = round(float(s["Wear_N"]), 4)
    row["Temperature_Delta_N"] = round(float(s["Temperature_Delta_N"]), 4)
    row["Geological_Risk"] = round(float(s["Geological_Risk"]), 4)
    row["Machine_Risk"] = round(float(s["Machine_Risk"]), 4)
    row["Interaction_Risk"] = round(float(s["Interaction_Risk"]), 4)
    row["Risk_Score"] = round(float(s["Risk_Score"]), 4)
    row["Risk_Level"] = risk_level(cfg, s["Risk_Score"])
    text, dom = explain(cfg, s["Geological_Risk"], s["Machine_Risk"], s["Interaction_Risk"])
    row["Dominant_Factor"] = dom
    row["Explanation"] = (f"{text} (geo {row['Geological_Risk']:.2f} "
                          f"/ mach {row['Machine_Risk']:.2f} "
                          f"/ inter {row['Interaction_Risk']:.2f})")
    return row


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {path} ({len(rows)} rows)")


def find_common_key(g_hdr, m_hdr):
    candidates = ["Timestamp", "timestamp", "Time", "time", "Event_ID", "event_id",
                  "Machine_ID", "machine_id", "UDI"]
    hits = [c for c in candidates if c in g_hdr and c in m_hdr]
    return hits[0] if hits else None


def pair_rows(cfg, geo_rows, mac_rows):
    g_hdr = list(geo_rows[0].keys())
    m_hdr = list(mac_rows[0].keys())
    key = cfg.get("sync", {}).get("common_key") or find_common_key(g_hdr, m_hdr)
    if key is not None:
        gmap = {r[key]: r for r in geo_rows}
        pairs = []
        for m in mac_rows:
            g = gmap.get(m[key])
            if g is not None:
                pairs.append((g, m))
        if pairs:
            print(f"SYNC MODE: paired {len(pairs)} rows on key '{key}'")
            return pairs
        print(f"key '{key}' present but no matching ids; falling back to SCENARIO mode")
    print(f"SCENARIO MODE (no common key found): {len(geo_rows)} geological rows, "
          f"{len(mac_rows)} machine rows - no row-level pairing (MODE A)")
    return None