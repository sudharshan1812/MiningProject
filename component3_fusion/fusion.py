import csv
import json

import numpy as np

OUTPUT_FLOAT = 4


def load_config(path="config.json"):
    with open(path) as f:
        return json.load(f)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, [dict(r) for r in reader]


def to_float(rows, col):
    return np.array([float(r[col]) for r in rows])


def inspect(name, path, header, rows):
    print(f"\n=== {name} ===")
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
    if "Predicted_Lithology" in header:
        print("unique lithologies:", sorted(set(r["Predicted_Lithology"] for r in rows)))


def expected_hardness(cfg, rows):
    ch = {k: v for k, v in cfg["class_hardness"].items()
          if isinstance(v, (int, float))}
    p_cols = [c for c in rows[0] if c.startswith("P_") and c != "P_"]
    name_map = {c[2:].replace("_", "/"): c for c in p_cols}
    unused = [c for c in name_map if c not in ch]
    for c in unused:
        print(f"WARNING: no class hardness for '{c}' - excluded from "
              f"Expected_Hardness")
    exp = np.zeros(len(rows))
    for cls, col in name_map.items():
        if cls not in ch:
            continue
        exp += to_float(rows, col) * ch[cls]
    return exp, p_cols, name_map


def minmax(x):
    lo, hi = np.min(x), np.max(x)
    return np.clip((x - lo) / (hi - lo) if hi > lo else 0.0, 0.0, 1.0)


def normalize(x, method="minmax"):
    if method == "minmax":
        return minmax(x)
    if method == "percentile":
        lo, hi = np.percentile(x, [5, 95])
        return np.clip((x - lo) / (hi - lo) if hi > lo else 0.0, 0.0, 1.0)
    raise ValueError(f"unknown normalization method '{method}'")
def load_operating_bounds(cfg, mac_rows):
    cols = {"Torque": "Torque", "Rotational_Speed": "Rotational_Speed",
            "Tool_Wear": "Tool_Wear", "Temperature_Delta": "Temperature_Delta",
            "Mechanical_Load": "Mechanical_Load", "Failure_Probability": "Failure_Probability"}
    bounds = {}
    for out, src in cols.items():
        x = to_float(mac_rows, src)
        bounds[out] = (float(np.min(x)), float(np.max(x)))
    return bounds


def norm_with_bounds(x, lo, hi):
    return np.clip((x - lo) / (hi - lo) if hi > lo else 0.0, 0.0, 1.0)


def fuse_row(cfg, g_row, m_row, hard_lo, hard_hi):
    mw = cfg["machine_weights"]
    lw = cfg["load_weights"]
    iw = cfg["interaction_weights"]

    if g_row.get("Expected_Hardness_proxy") is not None:
        exp_h = float(g_row["Expected_Hardness_proxy"])
    else:
        ch = {k: v for k, v in cfg["class_hardness"].items()
              if isinstance(v, (int, float))}
        exp_h = 0.0
        for cls, h in ch.items():
            col = "P_" + cls.replace("/", "_")
            if col in g_row:
                exp_h += float(g_row[col]) * h
    hard_n = norm_with_bounds(exp_h, hard_lo, hard_hi)

    torque = float(m_row["Torque"])
    rpm = float(m_row["Rotational_Speed"])
    wear = float(m_row["Tool_Wear"])
    temp = float(m_row["Temperature_Delta"])
    fp = float(m_row["Failure_Probability"])
    load = float(m_row["Mechanical_Load"])

    b = cfg["_bounds"]
    torque_n = norm_with_bounds(torque, *b["Torque"])
    rpm_n = norm_with_bounds(rpm, *b["Rotational_Speed"])
    wear_n = norm_with_bounds(wear, *b["Tool_Wear"])
    temp_n = norm_with_bounds(temp, *b["Temperature_Delta"])
    load_n = norm_with_bounds(load, *b["Mechanical_Load"])

    r_load = (lw["torque"] * torque_n + lw["rpm"] * rpm_n
              + lw["wear"] * wear_n + lw["temperature"] * temp_n)

    r_geo = hard_n
    r_mach = mw["failure_probability"] * fp + mw["operating_load"] * r_load
    r_inter = (iw["hardness_torque"] * hard_n * torque_n
               + iw["hardness_wear"] * hard_n * wear_n
               + iw["hardness_failure"] * hard_n * fp)

    w = cfg["weights"]
    final = w["geological"] * r_geo + w["machine"] * r_mach + w["interaction"] * r_inter
    final = float(np.clip(final, 0.0, 1.0))
    return {
        "Expected_Hardness": exp_h,
        "Hardness_N": float(hard_n),
        "Torque_N": float(torque_n),
        "RPM_N": float(rpm_n),
        "ToolWear_N": float(wear_n),
        "Temperature_Delta_N": float(temp_n),
        "Mechanical_Load_N": float(load_n),
        "Machine_Load_Risk": float(np.clip(r_load, 0.0, 1.0)),
        "Geological_Risk": float(np.clip(r_geo, 0.0, 1.0)),
        "Machine_Risk": float(np.clip(r_mach, 0.0, 1.0)),
        "Interaction_Risk": float(np.clip(r_inter, 0.0, 1.0)),
        "Final_Risk_Score": final,
    }


def risk_level(cfg, score):
    t = cfg["risk_thresholds"]
    if score < t["low"]:
        return "LOW"
    if score < t["moderate"]:
        return "MODERATE"
    if score < t["high"]:
        return "HIGH"
    return "CRITICAL"
OUTPUT_COLUMNS = [
    "Sample_ID", "Predicted_Lithology",
    "P_Sandstone", "P_Shale", "P_Sandstone_Shale", "P_Limestone",
    "P_Chalk", "P_Dolomite", "P_Marl", "P_Coal", "P_Tuff",
    "Expected_Hardness", "Hardness_N",
    "Failure_Probability", "Torque_N", "RPM_N", "ToolWear_N",
    "Machine_Load_Risk", "Geological_Risk", "Machine_Risk",
    "Interaction_Risk", "Final_Risk_Score", "Risk_Level",
    "Torque", "Rotational_Speed", "Tool_Wear", "Air_Temperature",
    "Process_Temperature", "Temperature_Delta", "Mechanical_Load",
    "Pair_Type",
]


def output_row(sid, g_row, m_row, r, level, pair_type):
    row = {"Sample_ID": sid, "Predicted_Lithology": g_row["Predicted_Lithology"],
           "Pair_Type": pair_type}
    for pc, val in zip(
            ["P_Sandstone", "P_Shale", "P_Sandstone_Shale", "P_Limestone",
             "P_Chalk", "P_Dolomite", "P_Marl", "P_Coal", "P_Tuff"],
            [float(g_row[c]) for c in
             ["P_Sandstone", "P_Shale", "P_Sandstone_Shale", "P_Limestone",
              "P_Chalk", "P_Dolomite", "P_Marl", "P_Coal", "P_Tuff"]]):
        row[pc] = val
    row["Expected_Hardness"] = round(r["Expected_Hardness"], OUTPUT_FLOAT)
    row["Hardness_N"] = round(r["Hardness_N"], OUTPUT_FLOAT)
    row["Failure_Probability"] = float(m_row["Failure_Probability"])
    for k in ("Torque_N", "RPM_N", "ToolWear_N", "Machine_Load_Risk",
              "Geological_Risk", "Machine_Risk", "Interaction_Risk"):
        row[k] = round(r[k], OUTPUT_FLOAT)
    row["Final_Risk_Score"] = round(r["Final_Risk_Score"], OUTPUT_FLOAT)
    row["Risk_Level"] = level
    row["Torque"] = float(m_row["Torque"])
    row["Rotational_Speed"] = float(m_row["Rotational_Speed"])
    row["Tool_Wear"] = float(m_row["Tool_Wear"])
    row["Air_Temperature"] = float(m_row["Air_Temperature"])
    row["Process_Temperature"] = float(m_row["Process_Temperature"])
    row["Temperature_Delta"] = float(m_row["Temperature_Delta"])
    row["Mechanical_Load"] = float(m_row["Mechanical_Load"])
    return row


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})
    print(f"wrote {path} ({len(rows)} rows)")


def build_pairs(geo_rows, mac_rows):
    n = min(len(geo_rows), len(mac_rows))
    print(f"\nALIGNMENT: equal-length synthetic windows "
          f"n = min({len(geo_rows)}, {len(mac_rows)}) = {n}")
    print("Pairing is SCENARIO/synthetic only - NOT synchronized field "
          "observations (no shared timestamp/event id).")
    return [(geo_rows[i], mac_rows[i]) for i in range(n)], n
def scenario_2x2(cfg, geo_rows, mac_rows):
    sc = cfg["scenario"]
    ch = {k: v for k, v in cfg["class_hardness"].items()
          if isinstance(v, (int, float))}
    exp_all = np.array([sum(float(g[c]) * h for c, h in
                            ((f"P_{cls.replace('/', '_')}", v)
                             for cls, v in ch.items())
                            if c in g) for g in geo_rows])
    soft_h = float(np.quantile(exp_all, sc["soft_hardness_quantile"]))
    hard_h = float(np.quantile(exp_all, sc["hard_hardness_quantile"]))
    hard_lo, hard_hi = float(np.min(exp_all)), float(np.max(exp_all))

    def mac_at(q):
        m = {}
        for c in ("Torque", "Rotational_Speed", "Tool_Wear",
                  "Temperature_Delta", "Mechanical_Load",
                  "Failure_Probability"):
            m[c] = float(np.quantile(to_float(mac_rows, c), q))
        m["Air_Temperature"] = float(np.quantile(
            to_float(mac_rows, "Air_Temperature"), 0.5))
        m["Process_Temperature"] = float(np.quantile(
            to_float(mac_rows, "Process_Temperature"), 0.5))
        return m

    m_norm, m_high = mac_at(sc["normal_machine_quantile"]), \
        mac_at(sc["high_machine_quantile"])

    cases = [
        ("A_soft_normal", soft_h, m_norm, "soft"),
        ("B_hard_normal", hard_h, m_norm, "hard"),
        ("C_soft_high", soft_h, m_high, "soft"),
        ("D_hard_high", hard_h, m_high, "hard"),
    ]
    out = []
    for name, exp_h, m, tag in cases:
        g = {"Predicted_Lithology": "",
             **{c: 0.0 for c in ("P_Sandstone", "P_Shale", "P_Sandstone_Shale",
                                 "P_Limestone", "P_Chalk", "P_Dolomite",
                                 "P_Marl", "P_Coal", "P_Tuff")},
             "Expected_Hardness_proxy": exp_h}
        r = fuse_row(cfg, g, m, hard_lo, hard_hi)
        final = r["Final_Risk_Score"]
        out.append({"Scenario": name, "Geology": tag,
                    "Expected_Hardness": round(exp_h, 3),
                    "Hardness_N": round(r["Hardness_N"], 3),
                    "Failure_Probability": m["Failure_Probability"],
                    "Torque": m["Torque"], "Tool_Wear": m["Tool_Wear"],
                    "RPM": m["Rotational_Speed"],
                    "Machine_Load_Risk": round(r["Machine_Load_Risk"], 3),
                    "Geological_Risk": round(r["Geological_Risk"], 3),
                    "Machine_Risk": round(r["Machine_Risk"], 3),
                    "Interaction_Risk": round(r["Interaction_Risk"], 3),
                    "Final_Risk_Score": round(final, 3),
                    "Risk_Level": risk_level(cfg, final)})
    write_csv("output/scenario_2x2.csv", list(out[0].keys()), out)
    print("\n=== SCENARIO EXPERIMENT (geology x machine interaction) ===")
    print(f"               Normal machine        High machine")
    for geo in ("soft", "hard"):
        r1 = next(x for x in out if x["Geology"] == geo and "normal" in x["Scenario"])
        r2 = next(x for x in out if x["Geology"] == geo and "high" in x["Scenario"])
        print(f"{geo:<14}  {r1['Final_Risk_Score']:.2f} {r1['Risk_Level']:<9}  "
              f"{r2['Final_Risk_Score']:.2f} {r2['Risk_Level']}")
    return out


def sensitivity(cfg, geo_rows, mac_rows):
    sc = cfg["scenario"]
    ch = {k: v for k, v in cfg["class_hardness"].items()
          if isinstance(v, (int, float))}
    exp_all = np.array([sum(float(g[c]) * h for c, h in
                            ((f"P_{cls.replace('/', '_')}", v)
                             for cls, v in ch.items())
                            if c in g) for g in geo_rows])
    ref_exp = float(np.median(exp_all))
    hard_lo, hard_hi = float(np.min(exp_all)), float(np.max(exp_all))
    g0 = {"Predicted_Lithology": "",
          **{c: 0.0 for c in ("P_Sandstone", "P_Shale", "P_Sandstone_Shale",
                              "P_Limestone", "P_Chalk", "P_Dolomite",
                              "P_Marl", "P_Coal", "P_Tuff")}}
    m0 = {c: float(np.quantile(to_float(mac_rows, c), 0.5))
          for c in ("Torque", "Rotational_Speed", "Tool_Wear",
                    "Temperature_Delta", "Mechanical_Load",
                    "Failure_Probability")}
    g0["Expected_Hardness_proxy"] = ref_exp
    base = fuse_row(cfg, g0, m0, hard_lo, hard_hi)["Final_Risk_Score"]

    def perturb(var, pct):
        gg, m = dict(g0), dict(m0)
        if var == "Hardness":
            gg["Expected_Hardness_proxy"] = ref_exp * float(pct)
        elif var == "Torque":
            m["Torque"] *= float(pct)
            m["Mechanical_Load"] *= float(pct)
        elif var == "Tool_Wear":
            m["Tool_Wear"] *= float(pct)
        elif var == "Failure_Probability":
            m["Failure_Probability"] *= float(pct)
        return fuse_row(cfg, gg, m, hard_lo, hard_hi)["Final_Risk_Score"]

    out = []
    print(f"\n=== SENSITIVITY (+10/20/30% from median operating point; "
          f"baseline risk {base:.4f}) ===")
    for var in ("Hardness", "Torque", "Tool_Wear", "Failure_Probability"):
        prev = base
        for pct in cfg["sensitivity"]["steps"]:
            after = perturb(var, pct)
            out.append({"Variable": var,
                        "Change_Pct": int(round((pct - 1.0) * 100)),
                        "Before": round(prev, 4), "After": round(after, 4),
                        "Delta": round(after - prev, 4)})
            prev = after
        series = [r for r in out if r["Variable"] == var]
        vals = [f"{r['After']:.4f}" for r in series]
        inc = all(r["Delta"] >= 0 for r in series)
        note = ""
        if var == "Hardness" and all(
                r["After"] == series[-1]["After"] for r in series[1:]):
            note = " (saturates: Hardness_N clipped at 1.0)"
        print(f"  {var}: {vals}  non-decreasing: {inc}{note}")
    write_csv("output/sensitivity_results.csv",
              ["Variable", "Change_Pct", "Before", "After", "Delta"], out)
    return out


def main():
    cfg = load_config()
    cfg["_bounds"] = {}
    geo_hdr, geo_rows = read_csv(cfg["data"]["geological_state"])
    mac_hdr, mac_rows = read_csv(cfg["data"]["machine_state"])
    inspect("geological_state.csv", cfg["data"]["geological_state"],
            geo_hdr, geo_rows)
    inspect("machine_state.csv", cfg["data"]["machine_state"],
            mac_hdr, mac_rows)

    exp_all, p_cols, name_map = expected_hardness(cfg, geo_rows)
    print(f"\nExpected_Hardness (probabilities x KB median hardness): "
          f"range [{exp_all.min():.2f}, {exp_all.max():.2f}]")
    hard_lo, hard_hi = float(exp_all.min()), float(exp_all.max())

    for c in ("Torque", "Rotational_Speed", "Tool_Wear", "Temperature_Delta",
              "Mechanical_Load", "Failure_Probability"):
        x = to_float(mac_rows, c)
        cfg["_bounds"][c] = (float(np.min(x)), float(np.max(x)))

    pairs, n = build_pairs(geo_rows, mac_rows)
    rows_out = []
    for i, (g, m) in enumerate(pairs):
        r = fuse_row(cfg, g, m, hard_lo, hard_hi)
        rows_out.append(output_row(i + 1, g, m, r,
                                   risk_level(cfg, r["Final_Risk_Score"]),
                                   "SCENARIO"))

    for th in cfg["risk_thresholds"]:
        cfg["risk_thresholds"][th] = float(cfg["risk_thresholds"][th])

    write_csv("output/risk_predictions.csv", OUTPUT_COLUMNS, rows_out)

    scores = np.array([r["Final_Risk_Score"] for r in rows_out])
    levels = [r["Risk_Level"] for r in rows_out]
    print(f"\n=== RESULT SUMMARY (n={n} synthetic pairs) ===")
    print(f"Final_Risk_Score: mean={scores.mean():.4f} std={scores.std():.4f} "
          f"range=[{scores.min():.4f}, {scores.max():.4f}] (all within [0,1])")
    for lv in ("LOW", "MODERATE", "HIGH", "CRITICAL"):
        print(f"  {lv:<9}: {levels.count(lv)}")
    print(f"Expected_Hardness vs Final_Risk_Score corr: "
          f"{np.corrcoef([r['Expected_Hardness'] for r in rows_out], scores)[0,1]:.3f}")
    print("NOTE: Risk score is a knowledge-informed 'geology-aware operational "
          "risk index'.\n      Not a calibrated failure probability; weights and "
          "thresholds are initial design parameters.")

    scenario_2x2(cfg, geo_rows, mac_rows)
    sensitivity(cfg, geo_rows, mac_rows)


if __name__ == "__main__":
    main()
