import numpy as np

import fusion_risk as fr

TIER_LABELS = {0.10: "Low", 0.25: "Medium-Low", 0.50: "Medium",
               0.75: "Medium-High", 0.90: "High"}


def geo_representatives(geo_rows, quantiles):
    median = fr.to_float(geo_rows, "Rock_Median")
    reps = {}
    for q in quantiles:
        v = np.quantile(median, q)
        i = int(np.argmin(np.abs(median - v)))
        reps[q] = geo_rows[i]
    return reps


def machine_representatives(mac_rows, cfg, quantiles):
    reps = {}
    cols = ("Failure_Probability", "Mechanical_Load", "Torque",
            "Tool_Wear", "Temperature_Delta")
    aux_q = cfg["scenario"]["aux_variable_quantile"]
    aux = {c: float(np.quantile(fr.to_float(mac_rows, c), aux_q)) for c in cols}
    for q in quantiles:
        row = dict(aux)
        for c in cols:
            row[c] = float(np.quantile(fr.to_float(mac_rows, c), q))
        row["Rotational_Speed"] = float(
            np.quantile(fr.to_float(mac_rows, "Rotational_Speed"), aux_q))
        reps[q] = row
    return reps


def quantile_scenarios(cfg, geo_rows, mac_rows):
    gq = cfg["scenario"]["geo_quantiles"]
    mq = cfg["scenario"]["machine_quantiles"]
    greps = geo_representatives(geo_rows, gq)
    mreps = machine_representatives(mac_rows, cfg, mq)
    scenario_rows = []
    sid = 0
    for g in gq:
        for m in mq:
            sid += 1
            g_row, m_row = greps[g], mreps[m]
            s = fr.score_arrays(
                cfg,
                hard_n=np.atleast_1d(float(g_row["RMSI"])),
                fp=np.atleast_1d(m_row["Failure_Probability"]),
                load=np.atleast_1d(m_row["Mechanical_Load"]),
                torque=np.atleast_1d(m_row["Torque"]),
                wear=np.atleast_1d(m_row["Tool_Wear"]),
                temp_delta=np.atleast_1d(m_row["Temperature_Delta"]),
                mac_rows=mac_rows)
            s = {k: v[0] for k, v in s.items()}
            row = fr.output_row(m_row, g_row, cfg, s, f"S{sid}", "SCENARIO")
            row["Hardness_Level"] = TIER_LABELS[g]
            row["Load_Level"] = TIER_LABELS[m]
            scenario_rows.append(row)
    return scenario_rows


def random_scenarios(cfg, geo_rows, mac_rows, n):
    rng = np.random.default_rng(cfg["scenario"]["seed"])
    scenario_rows = []
    for i in range(n):
        g_row = geo_rows[int(rng.integers(0, len(geo_rows)))]
        m_row = mac_rows[int(rng.integers(0, len(mac_rows)))]
        s = fr.score_arrays(
            cfg,
            hard_n=np.atleast_1d(float(g_row["RMSI"])),
            fp=np.atleast_1d(float(m_row["Failure_Probability"])),
            load=np.atleast_1d(float(m_row["Mechanical_Load"])),
            torque=np.atleast_1d(float(m_row["Torque"])),
            wear=np.atleast_1d(float(m_row["Tool_Wear"])),
            temp_delta=np.atleast_1d(float(m_row["Temperature_Delta"])),
            mac_rows=mac_rows)
        s = {k: v[0] for k, v in s.items()}
        row = fr.output_row(m_row, g_row, cfg, s, f"R{i+1}", "SCENARIO")
        row["Hardness_Level"] = ""
        row["Load_Level"] = ""
        scenario_rows.append(row)
    return scenario_rows


def main():
    cfg = fr.load_config()
    geo_rows = fr.read_csv(cfg["data"]["geological_state"])[1]
    mac_rows = fr.read_csv(cfg["data"]["machine_state"])[1]
    mode = cfg["scenario"]["mode"]
    if mode == "quantile":
        rows = quantile_scenarios(cfg, geo_rows, mac_rows)
    elif mode == "random":
        rows = random_scenarios(cfg, geo_rows, mac_rows,
                                cfg["scenario"]["random_pairs"])
    else:
        raise ValueError(f"unknown scenario mode {mode}")

    header = fr.RISK_HEADER + ["Hardness_Level", "Load_Level"]
    fr.write_csv("output/risk_predictions.csv", header, rows)

    analysis = [dict(r) for r in rows]
    analysis.sort(key=lambda r: (r["Hardness_Level"], r["Load_Level"]))
    analysis_header = ["Hardness_Level", "Load_Level", "Failure_Probability",
                       "Tool_Wear", "Geological_Risk", "Machine_Risk",
                       "Interaction_Risk", "Risk_Score", "Risk_Level",
                       "Dominant_Factor"]
    fr.write_csv("output/scenario_analysis.csv",
                 analysis_header,
                 [{c: r.get(c, "") for c in analysis_header} for r in analysis])

    print(f"\nScenario matrix ({mode} mode): {len(rows)} pairs, Pair_Type=SCENARIO")
    print("NOTE: scenarios are synthetic geological x machine combinations "
          "for sensitivity study, NOT observed field pairs.")


if __name__ == "__main__":
    main()