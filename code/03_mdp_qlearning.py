"""
Appendix Code 03: MDP and Q-learning
Corresponding chapter: Chapters 3--4
Purpose: solve the semi-mechanistic dengue supportive-care MDP with Q-learning.
Input: pathology trajectories and L_leak predictions.
Output: learned policy, HCT comparison, convergence curve, and baseline parameter table.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    ACTIONS,
    OUTPUT_ROOT,
    PATIENT_TYPES,
    MDPParams,
    ensure_dir,
    metrics,
    run_policy,
    savefig,
    train_q_learning,
)

OUT = ensure_dir(OUTPUT_ROOT / "qlearning")


def moving_average(x, window=250):
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_convergence(rewards):
    plt.figure(figsize=(7, 4))
    plt.plot(moving_average(rewards), color="#4c78a8")
    plt.xlabel("Episode")
    plt.ylabel("Smoothed return")
    plt.title("Q-learning convergence")
    plt.grid(alpha=0.25)
    savefig(OUT / "fig_01_qlearning_convergence.png")


def plot_policy(traj):
    df = pd.DataFrame(traj)
    fig, axes = plt.subplots(len(PATIENT_TYPES), 1, figsize=(8, 5), sharex=True)
    for ax, patient_type in zip(axes, PATIENT_TYPES):
        g = df[df["patient_type"] == patient_type]
        ax.step(g["day"], g["action"], where="mid", marker="o")
        ax.set_yticks(list(ACTIONS.keys()))
        ax.set_yticklabels(list(ACTIONS.values()), fontsize=8)
        ax.set_ylabel(patient_type)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Illness day")
    fig.suptitle("Greedy policy by patient type")
    savefig(OUT / "fig_02_optimal_policy_by_patient_type.png")


def plot_hct_compare(optimal, no_intervention):
    opt = pd.DataFrame(optimal)
    no = pd.DataFrame(no_intervention)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for patient_type in PATIENT_TYPES:
        axes[0].plot(no[no.patient_type == patient_type]["day"], no[no.patient_type == patient_type]["H"], "--", label=f"{patient_type} no")
        axes[0].plot(opt[opt.patient_type == patient_type]["day"], opt[opt.patient_type == patient_type]["H"], marker="o", label=f"{patient_type} opt")
        axes[1].plot(opt[opt.patient_type == patient_type]["day"], opt[opt.patient_type == patient_type]["U"], marker="o", label=patient_type)
    axes[0].set_ylabel("HCT")
    axes[0].set_xlabel("Illness day")
    axes[1].set_ylabel("Cumulative fluid burden U")
    axes[1].set_xlabel("Illness day")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False)
    savefig(OUT / "fig_03_no_intervention_vs_optimal_H_U.png")


def baseline_parameters(params):
    rows = [
        ("alpha_L", params.alpha_L),
        ("alpha_R", params.alpha_R),
        ("beta_scale", params.beta_scale),
        ("lambda_U_decay", params.lambda_U_decay),
        ("w_L", params.w_L),
        ("w_H", params.w_H),
        ("w_U", params.w_U),
        ("w_D", params.w_D),
        ("gamma", params.gamma),
        ("episodes", params.episodes),
    ]
    return pd.DataFrame(rows, columns=["parameter", "value"])


def plot_parameters(df):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.axis("off")
    table = ax.table(cellText=df.values, colLabels=df.columns, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.25)
    ax.set_title("Baseline semi-mechanistic parameters")
    savefig(OUT / "fig_04_baseline_parameters.png")


def main():
    params = MDPParams()
    Q, rewards = train_q_learning(params)
    optimal, no_intervention, summary = [], [], []
    for patient_type in PATIENT_TYPES:
        opt_rows = run_policy(Q, params, patient_type, fixed_action=None, stochastic=False)
        no_rows = run_policy(Q, params, patient_type, fixed_action=0, stochastic=False)
        optimal.extend(opt_rows)
        no_intervention.extend(no_rows)
        m = metrics(opt_rows)
        m["max_H_no_intervention"] = metrics(no_rows)["max_H"]
        summary.append(m)

    pd.DataFrame(optimal).to_csv(OUT / "qlearning_policy_trajectories.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(OUT / "qlearning_summary_by_patient_type.csv", index=False, encoding="utf-8-sig")
    params_df = baseline_parameters(params)
    params_df.to_csv(OUT / "baseline_parameters.csv", index=False, encoding="utf-8-sig")
    (OUT / "qlearning_report.txt").write_text(
        "Semi-mechanistic Q-learning appendix run. Greedy policies are evaluated without exploration.\n"
        "Actions do not directly change viremia or platelets; a4_monitor does not directly lower HCT.\n",
        encoding="utf-8",
    )
    plot_convergence(rewards)
    plot_policy(optimal)
    plot_hct_compare(optimal, no_intervention)
    plot_parameters(params_df)


if __name__ == "__main__":
    main()
