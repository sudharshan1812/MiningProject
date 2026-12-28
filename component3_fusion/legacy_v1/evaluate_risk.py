import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fusion_risk as fr


def load_scenarios(path="output/risk_predictions.csv"):
    with open(path, newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def ablation(cfg, rows):
    geo = np.array([float(r["Geological_Risk"]) for r in rows])
    mach = np.array([float(r["Machine_Risk"]) for r in rows])
    inter = np.array([float(r["Interaction_Risk"]) for r in rows])
    risk = np.array([float(r["Risk_Score"]) for r in rows])
    w = cfg["weights"]
    cw = w["geological"] + w["machine"]
    models = {
        "A_machine_only": mach,
        "B_geology_only": geo,
        "C_machine_plus_geology": (w["geological"] * geo + w["machine"] * mach) / cw,
        "D_full_with_interaction": risk,
    }
    print("\n=== ABLATION (25 scenarios) ===")
    print(f"{'model':<28}{'mean':>8}{'std':>8}{'min':>8}{'max':>8}")
    stats = {}
    for name, v in models.items():
        s = {"mean": float(v.mean()), "std": float(v.std()),
             "min": float(v.min()), "max": float(v.max())}
        stats[name] = s
        print(f"{name:<28}{s['mean']:>8.4f}{s['std']:>8.4f}"
              f"{s['min']:>8.4f}{s['max']:>8.4f}")
    shift = float(models["D_full_with_interaction"].mean()
                  - models["C_machine_plus_geology"].mean())
    print(f"\nInteraction effect: D mean {models['D_full_with_interaction'].mean():.4f} vs "
          f"C mean {models['C_machine_plus_geology'].mean():.4f} "
          f"(shift {shift:+.4f}; C renormalizes geo+machine weights to sum 1, "
          f"D reallocates 30% to interaction)")
    print(f"corr(Interaction_Risk, Risk_Score) = {np.corrcoef(inter, risk)[0, 1]:.4f} "
          f"-> interaction differentiates high hardness x load corners")
    return models, stats


def identical_machine_demo(rows):
    print("\n=== GEO EFFECT UNDER IDENTICAL MACHINE CONDITIONS ===")
    for load_level in ("Low", "Medium", "High"):
        sub = [r for r in rows if r["Load_Level"] == load_level]
        sub.sort(key=lambda r: r["Hardness_Level"])
        vals = ", ".join(f"{r['Hardness_Level']}:{r['Risk_Score']}" for r in sub)
        print(f"  machine load tier '{load_level}': {vals}")


def validation_range(rows):
    v = [float(r["Risk_Score"]) for r in rows]
    ok = all(0.0 <= x <= 1.0 for x in v)
    print("\n=== VALIDATION ===")
    print(f"range check: [{min(v):.4f}, {max(v):.4f}] within [0,1]: {ok}")


def contribution_consistency(cfg, rows):
    w = cfg["weights"]
    errs = []
    for r in rows:
        est = (w["geological"] * float(r["Geological_Risk"])
               + w["machine"] * float(r["Machine_Risk"])
               + w["interaction"] * float(r["Interaction_Risk"]))
        errs.append(abs(est - float(r["Risk_Score"])))
    print(f"contribution consistency: max |w*contrib - Risk_Score| = {max(errs):.2e}")


def robustness_normalization(cfg, rows):
    print("\n--- robustness to normalization bounds ---")
    hard = np.array([float(r["Hardness_N"]) for r in rows])
    fp = np.array([float(r["Failure_Probability"]) for r in rows])
    load = np.array([float(r["Mechanical_Load"]) for r in rows])
    torque = np.array([float(r["Torque"]) for r in rows])
    wear = np.array([float(r["Tool_Wear"]) for r in rows])
    temp = np.array([float(r["Temperature_Delta"]) for r in rows])
    base = np.array([float(r["Risk_Score"]) for r in rows])
    mac_rows = fr.read_csv(cfg["data"]["machine_state"])[1]
    for name, lo, hi in (("P1/P99", 1, 99), ("minmax", 0, 100)):
        ln = fr._norm_against(load, fr.to_float(mac_rows, "Mechanical_Load"), lo, hi)
        tn = fr._norm_against(torque, fr.to_float(mac_rows, "Torque"), lo, hi)
        wn = fr._norm_against(wear, fr.to_float(mac_rows, "Tool_Wear"), lo, hi)
        tpn = fr._norm_against(temp, fr.to_float(mac_rows, "Temperature_Delta"), lo, hi)
        mach = fr.machine_risk(cfg, fp, ln, tn, wn, tpn)
        inter = fr.interaction_risk(cfg, hard, ln, tn, wn)
        risk = fr.final_risk(cfg, hard, mach, inter)
        mad = float(np.mean(np.abs(risk - base)))
        print(f"  {name}: mean abs diff vs P5/P95 = {mad:.4f}; "
              f"spearman = {spearman(risk, base):.3f}")
    return base
def robustness_weights(cfg, rows):
    print("\n--- robustness to weight changes (+-20% per final weight, renormalized) ---")
    hard = np.array([float(r["Hardness_N"]) for r in rows])
    fp = np.array([float(r["Failure_Probability"]) for r in rows])
    load = np.array([float(r["Mechanical_Load"]) for r in rows])
    torque = np.array([float(r["Torque"]) for r in rows])
    wear = np.array([float(r["Tool_Wear"]) for r in rows])
    temp = np.array([float(r["Temperature_Delta"]) for r in rows])
    base = np.array([float(r["Risk_Score"]) for r in rows])
    mac_rows = fr.read_csv(cfg["data"]["machine_state"])[1]
    ln = fr._norm_against(load, fr.to_float(mac_rows, "Mechanical_Load"),
                          cfg["normalization"]["low"], cfg["normalization"]["high"])
    tn = fr._norm_against(torque, fr.to_float(mac_rows, "Torque"),
                          cfg["normalization"]["low"], cfg["normalization"]["high"])
    wn = fr._norm_against(wear, fr.to_float(mac_rows, "Tool_Wear"),
                          cfg["normalization"]["low"], cfg["normalization"]["high"])
    tpn = fr._norm_against(temp, fr.to_float(mac_rows, "Temperature_Delta"),
                           cfg["normalization"]["low"], cfg["normalization"]["high"])
    mach = fr.machine_risk(cfg, fp, ln, tn, wn, tpn)
    inter = fr.interaction_risk(cfg, hard, ln, tn, wn)
    w = cfg["weights"]
    for key in ("geological", "machine", "interaction"):
        for factor in (0.8, 1.2):
            w2 = dict(w)
            w2[key] = w[key] * factor
            tot = sum(w2.values())
            w2 = {k: v / tot for k, v in w2.items()}
            risk = np.clip(w2["geological"] * hard + w2["machine"] * mach
                           + w2["interaction"] * inter, 0.0, 1.0)
            mad = float(np.mean(np.abs(risk - base)))
            print(f"  weight[{key}] x{factor}: mean |dRisk| = {mad:.4f}; "
                  f"spearman = {spearman(risk, base):.3f}")


def figures(rows):
    order = [r["Scenario_ID"] for r in rows]
    hard = np.array([float(r["Hardness_N"]) for r in rows])
    fp = np.array([float(r["Failure_Probability"]) for r in rows])
    wear = np.array([float(r["Tool_Wear"]) for r in rows])
    risk = np.array([float(r["Risk_Score"]) for r in rows])
    inter = np.array([float(r["Interaction_Risk"]) for r in rows])
    levels = [r["Risk_Level"] for r in rows]

    plt.figure(figsize=(7, 4))
    plt.hist(risk, bins=12, edgecolor="white", color="#4C72B0")
    plt.xlabel("Risk_Score"); plt.ylabel("scenarios")
    plt.title("Risk score distribution (25 scenarios)")
    plt.tight_layout(); plt.savefig("figures/risk_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    names = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
    counts = [levels.count(x) for x in names]
    plt.bar(names, counts, color="#4C72B0")
    plt.ylabel("scenarios"); plt.title("Risk level distribution")
    plt.tight_layout(); plt.savefig("figures/risk_level_distribution.png", dpi=150)
    plt.close()

    gl = sorted({r["Hardness_Level"] for r in rows})
    ll = sorted({r["Load_Level"] for r in rows})
    mat = np.zeros((len(ll), len(gl)))
    for r in rows:
        mat[ll.index(r["Load_Level"]), gl.index(r["Hardness_Level"])] = float(r["Risk_Score"])
    plt.figure(figsize=(6.5, 5))
    im = plt.imshow(mat, origin="lower", cmap="YlOrRd", vmin=0, vmax=1)
    plt.colorbar(im, label="Risk_Score")
    plt.xticks(range(len(gl)), gl, rotation=45)
    plt.yticks(range(len(ll)), ll)
    plt.xlabel("Geological hardness tier (RMSI)")
    plt.ylabel("Machine load tier")
    for i in range(len(ll)):
        for j in range(len(gl)):
            plt.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.title("Hardness x load risk map")
    plt.tight_layout(); plt.savefig("figures/risk_map.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6.5, 4.5))
    sc = plt.scatter(fp, risk, c=hard, cmap="viridis", s=60)
    plt.colorbar(sc, label="Hardness_N")
    plt.xlabel("Failure_Probability"); plt.ylabel("Risk_Score")
    plt.title("Failure probability vs risk score")
    plt.tight_layout(); plt.savefig("figures/failure_vs_risk.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6.5, 4.5))
    plt.scatter(wear, risk, c=hard, cmap="viridis", s=60)
    plt.xlabel("Tool_Wear [min]"); plt.ylabel("Risk_Score")
    plt.title("Tool wear vs risk score")
    plt.tight_layout(); plt.savefig("figures/wear_vs_risk.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6.5, 4.5))
    plt.scatter(hard, risk, c=fp, cmap="plasma", s=60)
    plt.colorbar(label="Failure_Probability")
    plt.xlabel("Geological hardness (RMSI)"); plt.ylabel("Risk_Score")
    plt.title("Geological hardness vs risk score")
    plt.tight_layout(); plt.savefig("figures/hardness_vs_risk.png", dpi=150)
    plt.close()
def figure_interaction(rows):
    risk = np.array([float(r["Risk_Score"]) for r in rows])
    inter = np.array([float(r["Interaction_Risk"]) for r in rows])
    geo = np.array([float(r["Geological_Risk"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sc = axes[0].scatter(inter, risk, c=geo, cmap="viridis", s=60)
    axes[0].set_xlabel("Interaction_Risk"); axes[0].set_ylabel("Risk_Score")
    axes[0].set_title("Interaction effect on final risk")
    fig.colorbar(sc, ax=axes[0], label="Geological_Risk")
    order = np.argsort(geo)
    axes[1].plot(np.arange(len(geo))[order], geo[order], "o-", label="Geological_Risk", ms=4)
    axes[1].plot(np.arange(len(geo))[order], inter[order], "s-", label="Interaction_Risk", ms=4)
    axes[1].plot(np.arange(len(geo))[order], risk[order], "^-", label="Risk_Score", ms=4)
    axes[1].set_xlabel("scenario (sorted by hardness)")
    axes[1].legend(fontsize=8); axes[1].set_title("Interaction lifts risk with hardness")
    plt.tight_layout(); plt.savefig("figures/interaction_effect.png", dpi=150)
    plt.close()
    print("saved figures/risk_distribution.png, risk_level_distribution.png,\n"
          "       figures/risk_map.png, failure_vs_risk.png, wear_vs_risk.png,\n"
          "       figures/hardness_vs_risk.png, interaction_effect.png")


def main():
    cfg = fr.load_config()
    rows = load_scenarios()
    geo_rows = fr.read_csv(cfg["data"]["geological_state"])[1]
    mac_rows = fr.read_csv(cfg["data"]["machine_state"])[1]
    fr.pair_rows(cfg, geo_rows, mac_rows)
    models, stats = ablation(cfg, rows)
    identical_machine_demo(rows)
    validation_range(rows)
    contribution_consistency(cfg, rows)
    robustness_normalization(cfg, rows)
    robustness_weights(cfg, rows)
    figures(rows)
    figure_interaction(rows)
    print("\n=== SUMMARY ===")
    v = np.array([float(r["Risk_Score"]) for r in rows])
    print(f"scenarios: {len(rows)} | Risk_Score mean={v.mean():.4f} "
          f"std={v.std():.4f} range=[{v.min():.4f},{v.max():.4f}]")
    lv = sorted({r["Risk_Level"] for r in rows})
    print("levels present:", {k: sum(1 for r in rows if r["Risk_Level"] == k)
                              for k in lv})
    print("NOTE: Risk_Score is a knowledge-informed 'geology-aware operational risk "
          "index'.\n      Not a calibrated probability of failure; no accuracy/"
          "precision/recall metrics apply.")
    print("      Weights/thresholds are initial engineering baselines, configurable "
          "in config.json.")


if __name__ == "__main__":
    main()