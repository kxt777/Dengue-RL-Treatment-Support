"""
Appendix Code 02: Plasma leakage risk score
Corresponding chapter: Chapter 2.3 and Chapter 3 state space
Purpose: estimate or reproduce L_leak, a relative warning-risk score from disease day, viremia, platelet, and their changes.
Input: pathology_patient_trajectories.csv and optional Vuong patient-level data.
Output: leakage predictions, model parameters, and leakage-risk figures.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import OUTPUT_ROOT, ensure_dir, leakage_risk, savefig

IN = OUTPUT_ROOT / "pathology" / "pathology_patient_trajectories.csv"
OUT = ensure_dir(OUTPUT_ROOT / "leakage")


def predict_leakage(df):
    df = df.copy()
    df["L_leak"] = [
        leakage_risk(r.day, r.log10_viremia, r.platelet, r.d_log10_viremia, r.d_platelet, r.patient_type)
        for r in df.itertuples()
    ]
    return df


def save_parameters():
    params = {
        "model": "transparent proxy if raw Vuong patient-level data are unavailable",
        "interpretation": "L_leak is a relative warning-risk score, not a calibrated clinical probability.",
        "features": ["day", "log10_viremia", "platelet", "d_log10_viremia", "d_platelet", "patient_type_shift"],
        "proxy_formula": "sigmoid(b0 + b1*logV + b2*low_platelet + b3*critical_window + b4*positive_dlogV + b5*negative_dP + scenario_shift)",
    }
    (OUT / "leakage_model_parameters.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_by_day(df):
    plt.figure(figsize=(7, 4))
    for patient_type, g in df.groupby("patient_type"):
        plt.plot(g["day"], g["L_leak"], marker="o", label=patient_type)
    plt.xlabel("Illness day")
    plt.ylabel("L_leak")
    plt.title("Relative leakage warning-risk score")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False)
    savefig(OUT / "fig_01_leakage_by_group_day.png")


def plot_distribution(df):
    plt.figure(figsize=(7, 4))
    for patient_type, g in df.groupby("patient_type"):
        plt.hist(g["L_leak"], bins=8, alpha=0.55, label=patient_type)
    plt.xlabel("L_leak")
    plt.ylabel("Count")
    plt.title("Distribution of leakage-risk scores")
    plt.legend(frameon=False)
    savefig(OUT / "fig_02_leakage_distribution.png")


def plot_coefficients():
    names = ["log10 V", "low platelet", "critical window", "positive dlogV", "negative dP"]
    values = [0.95, 1.05, 1.25, 0.25, 0.015]
    plt.figure(figsize=(7, 4))
    plt.barh(names, values, color="#4c78a8")
    plt.xlabel("Proxy coefficient")
    plt.title("Leakage-risk proxy coefficients")
    savefig(OUT / "fig_03_leakage_coefficients.png")


def main():
    if not IN.exists():
        raise FileNotFoundError("Run appendix_code/01_data_and_pathology.py first.")
    df = pd.read_csv(IN)
    pred = predict_leakage(df)
    pred.to_csv(OUT / "leakage_patient_day_predictions.csv", index=False, encoding="utf-8-sig")
    save_parameters()
    plot_by_day(pred)
    plot_distribution(pred)
    plot_coefficients()


if __name__ == "__main__":
    main()
