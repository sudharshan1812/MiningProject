import csv

import numpy as np

import fusion_risk as fr


def reference_point(cfg, geo_rows, mac_rows):
    q = 0.50
    med = fr.to_float(geo_rows, "Rock_Median")
    g_row = geo_rows[int(np.argmin(np.abs(med - np.quantile(med, q))))]
    aux = fr.to_float(mac_rows, "Rotational_Speed")
    m_row = {
        "Failure_Probability": float(np.quantile(
            fr.to_float(mac_rows, "Failure_Probability"), q)),
        "Mechanical_Load": float(np.quantile(
            fr.to_float(mac_rows, "Mechanical_Load"), q)),
        "Torque": float(np.quantile(fr.to_float(mac_rows, "Torque"), q)),
        "Tool_Wear": float(np.quantile(fr.to_float(mac_rows, "Tool_Wear"), q)),
        "Temperature_Delta": float(np.quantile(
            fr.to_float(mac_rows, "Temperature_Delta"), q)),
        "Rotational_Speed": float(np.quantile(aux, 0.50)),
    }
    return g_row, m_row


def score_point(cfg, mac_rows, g_row, m_row, hardness_scale=1.0,
                load_scale=1.0, wear_scale=1.0):
    hard_n = min(float(g_row["RMSI"]) * hardness_scale, 1.0)
    s = fr.score_arrays(
        cfg,
        hard_n=np.atleast_1d(hard_n),
        fp=np.atleast_1d(m_row["Failure_Probability"]),
        load=np.atleast_1d(m_row["Mechanical_Load"] * load_scale),
        torque=np.atleast_1d(m_row["Torque"]),
        wear=np.atleast_1d(m_row["Tool_Wear"] * wear_scale),
        temp_delta=np.atleast_1d(m_row["Temperature_Delta"]),
        mac_rows=mac_rows)
    return {k: v[0] for k, v in s.items()}


def main():
    cfg = fr.load_config()
    geo_rows = fr.read_csv(cfg["data"]["geological_state"])[1]
    mac_rows = fr.read_csv(cfg["data"]["machine_state"])[1]
    g_row, m_row = reference_point(cfg, geo_rows, mac_rows)
    base = score_point(cfg, mac_rows, g_row, m_row)
    base_risk = float(base["Risk_Score"])
    print(f"Reference point: Rock_Median={g_row['Rock_Median']} "
          f"(RMSI {float(g_row['RMSI']):.4f}), lithology={g_row['Predicted_Lithology']}, "
          f"Load={m_row['Mechanical_Load']:.1f} Nm*rpm, Wear={m_row['Tool_Wear']:.0f} min")
    print(f"Baseline Risk_Score: {base_risk:.4f}\n")

    rows_out = []
    for var, scale_field in (("Hardness", "hardness_scale"),
                             ("Mechanical_Load", "load_scale"),
                             ("Tool_Wear", "wear_scale")):
        prev = base_risk
        for pct in cfg["sensitivity"]["steps"]:
            kw = {scale_field: float(pct)}
            s = score_point(cfg, mac_rows, g_row, m_row, **kw)
            r = float(s["Risk_Score"])
            rows_out.append({
                "Variable": var,
                "Change_Pct": int(round((pct - 1.0) * 100)),
                "Before_Risk_Score": round(prev, 4),
                "After_Risk_Score": round(r, 4),
                "Delta": round(r - prev, 4),
                "Delta_vs_Baseline": round(r - base_risk, 4),
                "Monotonic_Since_Baseline": "yes" if r >= base_risk else "no",
            })
            prev = r

    with open("output/sensitivity_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    print(f"wrote output/sensitivity_results.csv ({len(rows_out)} rows)")
    for var in ("Hardness", "Mechanical_Load", "Tool_Wear"):
        series = [r for r in rows_out if r["Variable"] == var]
        vals = [r["After_Risk_Score"] for r in series]
        mono = all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
        print(f"  {var}: +10/20/30% -> {[f'{v:.4f}' for v in vals]}  "
              f"strictly increasing: {mono}")


if __name__ == "__main__":
    main()