"""
Appendix Code 01: Data visualization and pathology modeling
Corresponding chapter: Chapter 2, Sections 2.1--2.2
Purpose: construct representative V/P trajectories and severity multipliers for typical, warning-risk, and severe-like dengue patients.
Input: optional Vuong-derived patient-day CSV; if unavailable, representative trajectories are used.
Output: pathology trajectories, severity multipliers, and figures for V/P trajectories.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUTPUT_ROOT, PATIENT_TYPES, SCENARIOS, disease_trajectory, ensure_dir, savefig

OUT = ensure_dir(OUTPUT_ROOT / "pathology")
DAYS = range(1, 11)


def find_patient_day_csv():
    candidates = [
        Path("data/Vuong数据可视化结果/清洗后患者日数据.csv"),
        Path("data/病毒动力学参数结果/07_合成患者轨迹.csv"),
        Path("cleaned_patient_day_data.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def representative_trajectories():
    rows = []
    for patient_type in PATIENT_TYPES:
        prev_v, prev_p = None, None
        for day in DAYS:
            v, p = disease_trajectory(day, patient_type)
            rows.append(
                {
                    "patient_type": patient_type,
                    "day": day,
                    "log10_viremia": v,
                    "platelet": p,
                    "d_log10_viremia": 0.0 if prev_v is None else v - prev_v,
                    "d_platelet": 0.0 if prev_p is None else p - prev_p,
                    "source": "representative",
                }
            )
            prev_v, prev_p = v, p
    return pd.DataFrame(rows)


def multipliers_table():
    rows = []
    for patient_type in PATIENT_TYPES:
        sc = SCENARIOS[patient_type]
        rows.append(
            {
                "patient_type": patient_type,
                "viral_production_mult": sc.viral_production_mult,
                "viral_clearance_mult": sc.viral_clearance_mult,
                "immune_response_mult": sc.immune_response_mult,
                "platelet_damage_mult": sc.platelet_damage_mult,
            }
        )
    return pd.DataFrame(rows)


def plot_trajectories(df):
    colors = {"typical": "#1f77b4", "warning_risk": "#ff7f0e", "severe_like": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for patient_type, g in df.groupby("patient_type"):
        axes[0].plot(g["day"], g["log10_viremia"], marker="o", color=colors[patient_type], label=patient_type)
        axes[1].plot(g["day"], g["platelet"], marker="o", color=colors[patient_type], label=patient_type)
    axes[0].set_title("Viremia trajectory")
    axes[0].set_xlabel("Illness day")
    axes[0].set_ylabel("log10 viremia")
    axes[1].set_title("Platelet trajectory")
    axes[1].set_xlabel("Illness day")
    axes[1].set_ylabel("Platelet count")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    savefig(OUT / "fig_01_vp_trajectories.png")


def plot_multipliers(mult):
    x = np.arange(len(mult))
    cols = ["viral_production_mult", "viral_clearance_mult", "immune_response_mult", "platelet_damage_mult"]
    width = 0.18
    plt.figure(figsize=(9, 4))
    for i, col in enumerate(cols):
        plt.bar(x + (i - 1.5) * width, mult[col], width=width, label=col)
    plt.xticks(x, mult["patient_type"])
    plt.ylabel("Multiplier")
    plt.title("Severity-related pathology multipliers")
    plt.axhline(1.0, color="black", lw=0.8, alpha=0.5)
    plt.legend(fontsize=8, frameon=False)
    savefig(OUT / "fig_02_pathology_multipliers.png")


def main():
    data_path = find_patient_day_csv()
    traj = representative_trajectories()
    if data_path is not None:
        traj["source"] = f"representative_from_model_with_optional_data_found:{data_path.as_posix()}"
    mult = multipliers_table()
    traj.to_csv(OUT / "pathology_patient_trajectories.csv", index=False, encoding="utf-8-sig")
    mult.to_csv(OUT / "pathology_severity_multipliers.csv", index=False, encoding="utf-8-sig")
    plot_trajectories(traj)
    plot_multipliers(mult)


if __name__ == "__main__":
    main()
