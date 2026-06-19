"""
Appendix Code 04: Parameter sensitivity analysis
Corresponding chapter: Chapter 5
Purpose: test whether the learned policy direction remains stable under key semi-mechanistic parameter changes.
Input: MDP environment and baseline parameters from common.py.
Output: four parameter-analysis figures and summary CSV files.
"""

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ACTIONS, OUTPUT_ROOT, PATIENT_TYPES, MDPParams, ensure_dir, metrics, run_policy, savefig, train_q_learning, with_params

OUT = ensure_dir(OUTPUT_ROOT / "parameter_sensitivity")


def train_eval(params):
    Q, _ = train_q_learning(params)
    rows = []
    for patient_type in PATIENT_TYPES:
        opt = run_policy(Q, params, patient_type, stochastic=False)
        no = run_policy(Q, params, patient_type, fixed_action=0, stochastic=False)
        m = metrics(opt)
        m["max_H_no_intervention"] = metrics(no)["max_H"]
        m["H_reduction_max"] = m["max_H_no_intervention"] - m["max_H"]
        m["actions"] = ",".join(str(r["action"]) for r in opt)
        rows.append(m)
    return rows


def plot_dual(df, x, y1, y2, title, xlabel, path):
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
    ax2 = ax1.twinx()
    colors = {"typical": "#1f77b4", "warning_risk": "#ff7f0e", "severe_like": "#2ca02c"}
    for patient_type in PATIENT_TYPES:
        g = df[df.patient_type == patient_type]
        ax1.plot(g[x], g[y1], marker="o", color=colors[patient_type], label=f"{patient_type} {y1}")
        ax2.plot(g[x], g[y2], marker="x", linestyle="--", color=colors[patient_type], label=f"{patient_type} {y2}")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(y1)
    ax2.set_ylabel(y2)
    ax1.set_title(title)
    ax1.grid(alpha=0.25)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], fontsize=7, frameon=False)
    savefig(path)


def alpha_sweep(base):
    all_rows = []
    for alpha_L in [1.60, 2.15, 2.70, 3.20]:
        params = with_params(base, alpha_L=alpha_L, episodes=1500, seed=base.seed + int(alpha_L * 100))
        for row in train_eval(params):
            row["analysis"] = "alpha_L"
            row["value"] = alpha_L
            all_rows.append(row)
    df = pd.DataFrame(all_rows)
    plot_dual(df, "value", "max_H", "strong_action_count_a2_a3_a4", "HCT pathological-transfer sensitivity", "alpha_L", OUT / "fig_01_alphaL_pathology_response.png")
    return df


def beta_sweep(base):
    all_rows = []
    for k_beta in [0.70, 0.85, 1.00, 1.15, 1.30]:
        params = with_params(base, beta_scale=k_beta, episodes=1500, seed=base.seed + int(k_beta * 1000))
        for row in train_eval(params):
            row["analysis"] = "k_beta"
            row["value"] = k_beta
            all_rows.append(row)
    df = pd.DataFrame(all_rows)
    plot_dual(df, "value", "H_reduction_max", "final_U", "Fluid-action effect sensitivity", "k_beta", OUT / "fig_02_beta_fluid_effect_response.png")
    return df


def fluid_penalty_sweep(base):
    all_rows = []
    for w_U in [1.50, 2.00, 2.70, 3.50, 4.50]:
        params = with_params(base, w_U=w_U, episodes=1500, seed=base.seed + int(w_U * 100))
        for row in train_eval(params):
            row["analysis"] = "w_U"
            row["value"] = w_U
            all_rows.append(row)
    df = pd.DataFrame(all_rows)
    plot_dual(df, "value", "final_U", "max_H", "Fluid-burden penalty tradeoff", "w_U", OUT / "fig_03_fluid_burden_penalty_tradeoff.png")
    return df


def reward_preference(base):
    scenarios = {
        "baseline": {},
        "risk_averse": {"w_L": 2.8, "w_H": 3.1, "w_D": 5.4},
        "conservative": {"w_U": 4.3, "w_A": 0.75},
        "balanced_low": {"w_L": 1.5, "w_H": 1.9, "w_U": 2.0, "w_D": 3.3},
    }
    rows, dist_rows = [], []
    for name, updates in scenarios.items():
        params = with_params(base, episodes=1500, seed=base.seed + len(name), **updates)
        Q, _ = train_q_learning(params)
        for patient_type in PATIENT_TYPES:
            opt = run_policy(Q, params, patient_type, stochastic=False)
            rows.append({"scenario": name, **metrics(opt)})
            counts = Counter(r["action"] for r in opt)
            for action, label in ACTIONS.items():
                dist_rows.append({"scenario": name, "patient_type": patient_type, "action": label, "proportion": counts[action] / len(opt)})
    dist = pd.DataFrame(dist_rows)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, patient_type in zip(axes, PATIENT_TYPES):
        pivot = dist[dist.patient_type == patient_type].pivot(index="scenario", columns="action", values="proportion").fillna(0)
        pivot.plot(kind="bar", stacked=True, ax=ax, legend=False)
        ax.set_title(patient_type)
        ax.set_xlabel("")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Action proportion")
    axes[-1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=7, frameon=False)
    savefig(OUT / "fig_04_reward_preference_scenarios.png")
    return pd.DataFrame(rows), dist


def main():
    base = MDPParams(episodes=1500)
    sweep = pd.concat([alpha_sweep(base), beta_sweep(base), fluid_penalty_sweep(base)], ignore_index=True)
    reward_rows, dist = reward_preference(base)
    sweep.to_csv(OUT / "parameter_sweep_summary.csv", index=False, encoding="utf-8-sig")
    dist.to_csv(OUT / "action_distribution_by_scenario.csv", index=False, encoding="utf-8-sig")
    reward_rows.to_csv(OUT / "reward_preference_summary.csv", index=False, encoding="utf-8-sig")
    (OUT / "parameter_analysis_report.txt").write_text(
        "Four sensitivity analyses were run: alpha_L, k_beta, w_U, and reward-preference scenarios.\n"
        "The analyses test directional robustness, not clinical parameter truth.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
