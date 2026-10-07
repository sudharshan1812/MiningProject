#!/usr/bin/env python3
"""Overall project architecture diagram.

Component 1 (LWD -> lithology -> hardness -> geological state)
Component 2 (machine telemetry -> failure probability -> machine state)
Component 3 (geological + machine state -> risk fusion -> risk score)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = r"C:\Users\Hp\Downloads\project_architecture_mining_pbl.png"

C = dict(
    data=("#dbe5f1", "#1f4e79"),
    fe=("#e2efda", "#375623"),
    comp=("#fff2cc", "#bf8f00"),
    model=("#fce4d6", "#c55a11"),
    prob=("#deebf7", "#2e75b6"),
    hard=("#e1d5e7", "#7030a0"),
    state=("#d9e1f2", "#1f4e79"),
    fusion=("#f8cbad", "#c00000"),
    risk=("#ff9999", "#833c00"),
)


def box(ax, cx, cy, w, h, text, kind, fs=13, bold=False, lw=1.8, ls="-"):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.35,rounding_size=1.1",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", zorder=3,
            linespacing=1.35)


def arrow(ax, p1, p2, color="#404040", lw=2.2, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=22, color=color, lw=lw,
        linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=1))


def main():
    fig, ax = plt.subplots(figsize=(20, 14))
    ax.set_xlim(-2, 102)
    ax.set_ylim(-10, 104)
    ax.axis("off")

    gl, gm = 24, 76          # geology / machine column centres

    # ---- Component 1 column ----
    box(ax, gl, 94, 40, 9,
        "LWD DATA\n10 log curves: GR, RHOB, NPHI, PEF, DTC, RDEP,\n"
        "RMED, RSHA, RXO, SP  (Equinor VOLVE LAS)", "data", fs=12.5, bold=True)
    box(ax, gl, 81, 40, 8.5,
        "FEATURE ENGINEERING\n10 → 16 physical/ratio → 64 engineered\n"
        "(raw, _MA, _SD, _GRAD; window = 5)", "fe", fs=12.5, bold=True)

    box(ax, gl, 61.5, 44, 25,
        "Component 1 — Lithology Classification", "comp", fs=15, bold=True,
        ls=(0, (4, 2)))
    ax.text(gl, 66.5, "Component 1 — Lithology Classification",
            ha="center", va="center", fontsize=14.5, fontweight="bold",
            color="#7f6000", zorder=3)
    for (cx, cy, txt) in [
        (gl - 10.5, 57.5, "XGBoost\n(primary)"),
        (gl + 10.5, 57.5, "Random Forest"),
        (gl - 10.5, 48.5, "LightGBM"),
        (gl + 10.5, 48.5, "LSTM"),
    ]:
        box(ax, cx, cy, 19, 7.5, txt, "model", fs=11.5,
            bold="primary" in txt or "XGBoost" in txt)

    box(ax, gl, 40.5, 42, 8.5,
        "Lithology Probabilities  P(class)\n+ Predicted_Lithology + Confidence",
        "prob", fs=12.5, bold=True)
    box(ax, gl, 28.5, 42, 8.5,
        "Hardness Knowledge Base → Expected Hardness\n"
        "E[H] = Σ P(Lᵢ)·Hᵢ   +   Hardness_STD", "hard", fs=12.5, bold=True)
    box(ax, gl, 16.5, 42, 8.5, "GEOLOGICAL STATE VECTOR", "state",
        fs=14, bold=True)

    # ---- Component 2 column ----
    box(ax, gm, 94, 40, 9,
        "MACHINE TELEMETRY\nAir/Process temperature, Rotational speed,\n"
        "Torque, Tool wear, Product Type", "data", fs=12.5, bold=True)
    box(ax, gm, 81, 40, 8.5,
        "FEATURE ENGINEERING\n11 features: ΔT, Mechanical_Load = T·RPM,\n"
        "Torque/RPM, Torque·Wear, ΔT·Wear", "fe", fs=12.5, bold=True)

    box(ax, gm, 61.5, 44, 25,
        "Component 2 — Predictive Maintenance", "comp", fs=15, bold=True,
        ls=(0, (4, 2)))
    ax.text(gm, 68.5, "Component 2 — Predictive Maintenance",
            ha="center", va="center", fontsize=14.5, fontweight="bold",
            color="#7f6000", zorder=3)
    box(ax, gm, 60.5, 32, 8, "XGBoost binary classifier\n(primary)", "model",
        fs=12, bold=True)
    box(ax, gm, 49.5, 32, 7.5,
        "comparison: LR · RF · LightGBM · CatBoost", "model", fs=10.5)

    box(ax, gm, 40.5, 42, 8.5,
        "Failure Probability  P(Failure)\n+ Predicted_Failure + Calibration",
        "prob", fs=12.5, bold=True)
    box(ax, gm, 28.5, 42, 8.5,
        "Risk signal / PR-AUC, ROC-AUC\n(Brier score, confusion matrix)", "hard",
        fs=12, bold=True)
    box(ax, gm, 16.5, 42, 8.5, "MACHINE STATE VECTOR", "state",
        fs=14, bold=True)

    # ---- Component 3 ----
    box(ax, 50, 4.5, 60, 10,
        "Component 3 — Geological–Machine Risk Fusion   (main contribution)\n"
        "R = w_G·R_G + w_M·R_M + w_I·R_I", "fusion", fs=14.5, bold=True, lw=2.6)
    box(ax, 50, -6.5, 46, 7.5, "OPERATIONAL RISK SCORE", "risk",
        fs=14, bold=True)

    # ---- flow arrows ----
    for x in (gl, gm):
        arrow(ax, (x, 89.5), (x, 85.3))
        arrow(ax, (x, 76.7), (x, 74.5))
        arrow(ax, (x, 49), (x, 45))
        arrow(ax, (x, 36.2), (x, 32.8))
        arrow(ax, (x, 24.2), (x, 20.8))
    arrow(ax, (gl, 61.5), (gl, 40.5 + 4.3), color="#c00000", lw=2.6)
    arrow(ax, (gm, 61.5), (gm, 40.5 + 4.3), color="#c00000", lw=2.6)

    # states -> fusion
    arrow(ax, (gl, 12.2), (44, 9.6), color="#1f4e79", lw=3.0)
    arrow(ax, (gm, 12.2), (56, 9.6), color="#1f4e79", lw=3.0)
    arrow(ax, (50, -0.6), (50, -2.6), color="#c00000", lw=3.0)
    ax.text(15, 12.0, "Geological\nState", fontsize=11, color="#1f4e79",
            ha="center", va="center", fontweight="bold")
    ax.text(87, 12.0, "Machine\nState", fontsize=11, color="#1f4e79",
            ha="center", va="center", fontweight="bold")

    ax.set_title(
        "Geology-aware Predictive Maintenance for Mining / Drilling Machinery\n"
        "LWD-Derived Lithology + Machine Telemetry → Geological–Machine Risk",
        fontsize=21, fontweight="bold", pad=14)
    ax.text(50, -12.5,
            "Research question: does incorporating the geological state "
            "improve machine-risk assessment vs machine telemetry alone?",
            ha="center", fontsize=13, style="italic", color="#404040",
            bbox=dict(boxstyle="round,pad=0.5", fc="#f2f2f2", ec="#bfbfbf"))

    fig.tight_layout()
    fig.savefig(OUT, dpi=180, facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()