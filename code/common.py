from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "appendix_outputs"

PATIENT_TYPES = ["typical", "warning_risk", "severe_like"]
ACTIONS = {
    0: "a0_obs",
    1: "a1_oral",
    2: "a2_IV",
    3: "a3_bolus",
    4: "a4_monitor",
}


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def savefig(path):
    import matplotlib.pyplot as plt

    path = Path(path)
    ensure_dir(path.parent)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def critical_window(day):
    left = sigmoid(2.2 * (day - 3.2))
    right = 1.0 - sigmoid(2.2 * (day - 7.4))
    return float(np.clip(left * right, 0.0, 1.0))


def recovery_weight(day):
    return float(sigmoid(1.4 * (day - 7.2)))


def typical_log10_viremia(day):
    t = float(day)
    return float(9.102486 - 0.777739 * t + 0.013045 * t * t)


def typical_platelet(day):
    t = float(day)
    return float(208.066667 + 0.029526 * t - 9.910256 * t * t + 1.060218 * t**3)


@dataclass(frozen=True)
class Scenario:
    name: str = "typical"
    viral_production_mult: float = 1.00
    viral_clearance_mult: float = 1.00
    immune_response_mult: float = 1.00
    platelet_damage_mult: float = 1.00
    risk_shift: float = 0.00


SCENARIOS = {
    "typical": Scenario("typical", 1.00, 1.00, 1.00, 1.00, -0.20),
    "warning_risk": Scenario("warning_risk", 1.12, 0.88, 0.92, 1.18, 0.25),
    "severe_like": Scenario("severe_like", 1.25, 0.72, 0.82, 1.42, 0.65),
}


@dataclass
class MDPParams:
    day_start: int = 1
    day_end: int = 10
    h_base: float = 42.0
    h_high: float = 48.0
    p_low: float = 100.0
    alpha_L: float = 2.15
    alpha_R: float = 0.72
    sigma_H: float = 0.18
    beta_scale: float = 1.00
    beta0: Tuple[float, float, float, float, float] = (0.0, 0.18, 0.55, 0.95, 0.0)
    fluid_dose: Tuple[float, float, float, float, float] = (0.0, 0.20, 1.00, 1.90, 0.0)
    lambda_U_decay: float = 0.82
    u_high: float = 4.0
    w_L: float = 2.0
    w_H: float = 2.4
    w_dH: float = 0.8
    w_U: float = 2.70
    w_A: float = 0.55
    w_D: float = 4.5
    w_T: float = 5.5
    action_cost: Tuple[float, float, float, float, float] = (0.05, 0.18, 0.75, 1.25, 1.80)
    gamma: float = 0.95
    lr: float = 0.16
    epsilon_start: float = 0.85
    epsilon_end: float = 0.03
    epsilon_decay: float = 0.9994
    episodes: int = 10000
    seed: int = SEED


L_BINS = np.array([0.15, 0.30, 0.50, 0.70])
H_BINS = np.array([40.0, 44.0, 47.0, 50.0])
DH_BINS = np.array([-0.40, 0.40])
DP_BINS = np.array([-18.0, 0.0, 15.0])
U_BINS = np.array([1.0, 3.0, 5.0])
Q_SHAPE = (
    10,
    len(PATIENT_TYPES),
    len(L_BINS) + 1,
    len(H_BINS) + 1,
    len(DH_BINS) + 1,
    len(DP_BINS) + 1,
    len(U_BINS) + 1,
    len(ACTIONS),
)


def get_scenario(scenario=None):
    if isinstance(scenario, Scenario):
        return scenario
    return SCENARIOS.get(str(scenario or "typical"), SCENARIOS["typical"])


def patient_type_index(scenario):
    return PATIENT_TYPES.index(get_scenario(scenario).name)


def disease_trajectory(day, scenario=None):
    sc = get_scenario(scenario)
    t = float(day)
    base_v = typical_log10_viremia(day)
    base_p = typical_platelet(day)
    persistence = (t - 1.0) / 9.0
    logv = base_v + 0.45 * (sc.viral_production_mult - 1.0) + 1.15 * (1.0 - sc.viral_clearance_mult) * persistence
    platelet_drop = max(210.0 - base_p, 0.0)
    platelet = base_p - (sc.platelet_damage_mult - 1.0) * platelet_drop * critical_window(day)
    return float(np.clip(logv, 0.2, 9.5)), float(np.clip(platelet, 20.0, 260.0))


def leakage_risk(day, logV, P, dlogV, dP, scenario=None):
    sc = get_scenario(scenario)
    score = (
        -1.30
        + 0.95 * ((logV - 5.0) / 2.0)
        + 1.05 * ((130.0 - P) / 45.0)
        + 1.25 * (critical_window(day) - 0.45)
        + 0.25 * max(dlogV, 0.0)
        + 0.015 * max(-dP, 0.0)
        + sc.risk_shift
    )
    return float(np.clip(sigmoid(score), 0.02, 0.95))


def bin_index(x, bins):
    return int(np.digitize([x], bins)[0])


def discretize_state(day, logV, P, dlogV, dP, L, H, dH, U, C, scenario=None):
    return (
        day - 1,
        patient_type_index(scenario),
        bin_index(L, L_BINS),
        bin_index(H, H_BINS),
        bin_index(dH, DH_BINS),
        bin_index(dP, DP_BINS),
        bin_index(U, U_BINS),
    )


def terminal_severe_risk(L, H, dH, U):
    return float(sigmoid(-3.0 + 3.0 * L + 0.32 * max(H - 46.0, 0.0) + 0.45 * max(dH, 0.0) + 0.12 * max(U - 4.0, 0.0)))


def step(day, H, prev_H, U, action, params, scenario=None, rng=None, stochastic=True):
    sc = get_scenario(scenario)
    rng = rng or np.random.default_rng(params.seed)
    logV, P = disease_trajectory(day, sc)
    prev_logV, prevP = disease_trajectory(max(params.day_start, day - 1), sc)
    dlogV, dP, dH = logV - prev_logV, P - prevP, H - prev_H
    L = leakage_risk(day, logV, P, dlogV, dP, sc)

    overfluid = max(U - params.u_high, 0.0)
    if action in (2, 3) and L < 0.30 and dH <= 0:
        overfluid += 1.0
    if action == 3 and U > params.u_high:
        overfluid += 1.0
    unsafe = 1.0 if (action == 0 and L > 0.62 and dH > 0.25) else 0.0
    unsafe += 0.7 if (action == 4 and L < 0.45 and H < params.h_high and dH <= 0.25) else 0.0
    rescue = 1.0 if (L > 0.72 and H > params.h_high and dH > 0.25 and action != 4) else 0.0

    reward = (
        -params.w_L * L
        -params.w_H * (1.0 if H > params.h_high else 0.0)
        -params.w_dH * max(dH, 0.0)
        -params.w_U * overfluid
        -params.w_A * params.action_cost[action]
        -params.w_D * (unsafe + rescue)
    )

    beta = tuple(params.beta_scale * b for b in params.beta0)
    G = L * max(H - params.h_base, 0.0)
    leak_drive = params.alpha_L * L * critical_window(day)
    recovery = params.alpha_R * recovery_weight(day) * max(H - params.h_base, 0.0)
    fluid_effect = beta[action] * G
    noise = rng.normal(0.0, params.sigma_H) if stochastic else 0.0
    nextH = float(np.clip(H + leak_drive - fluid_effect - recovery + noise, 35.0, 58.0))
    nextU = float(np.clip(params.lambda_U_decay * U + params.fluid_dose[action], 0.0, 12.0))

    next_day = min(day + 1, params.day_end)
    next_logV, nextP = disease_trajectory(next_day, sc)
    nextL = leakage_risk(next_day, next_logV, nextP, next_logV - logV, nextP - P, sc)
    if day >= params.day_end:
        reward -= params.w_T * terminal_severe_risk(L, H, dH, U)

    return {
        "patient_type": sc.name,
        "day": day,
        "log10_viremia": logV,
        "platelet": P,
        "d_log10_viremia": dlogV,
        "d_platelet": dP,
        "L_leak": L,
        "H": H,
        "dH": dH,
        "U": U,
        "C": critical_window(day),
        "action": action,
        "action_name": ACTIONS[action],
        "reward": float(reward),
        "nextH": nextH,
        "nextU": nextU,
        "nextL": nextL,
        "next_dH": nextH - H,
        "next_dP": nextP - P,
    }


def train_q_learning(params=None, scenarios=None):
    params = params or MDPParams()
    scenarios = [get_scenario(s) for s in (scenarios or PATIENT_TYPES)]
    rng = np.random.default_rng(params.seed)
    Q = np.zeros(Q_SHAPE, dtype=np.float32)
    rewards = np.zeros(params.episodes, dtype=np.float32)
    epsilon = params.epsilon_start
    for ep in range(params.episodes):
        sc = scenarios[int(rng.integers(0, len(scenarios)))]
        H = params.h_base + rng.normal(0, 0.6)
        prev_H, U, total = H, 0.0, 0.0
        for day in range(params.day_start, params.day_end + 1):
            logV, P = disease_trajectory(day, sc)
            prev_logV, prevP = disease_trajectory(max(params.day_start, day - 1), sc)
            dlogV, dP, dH = logV - prev_logV, P - prevP, H - prev_H
            L = leakage_risk(day, logV, P, dlogV, dP, sc)
            s = discretize_state(day, logV, P, dlogV, dP, L, H, dH, U, critical_window(day), sc)
            action = int(rng.integers(0, 5)) if rng.random() < epsilon else int(np.argmax(Q[s]))
            tr = step(day, H, prev_H, U, action, params, sc, rng, stochastic=True)
            total += tr["reward"]
            if day < params.day_end:
                ns = discretize_state(day + 1, tr["log10_viremia"], tr["platelet"], tr["d_log10_viremia"], tr["next_dP"], tr["nextL"], tr["nextH"], tr["next_dH"], tr["nextU"], critical_window(day + 1), sc)
                target = tr["reward"] + params.gamma * float(np.max(Q[ns]))
            else:
                target = tr["reward"]
            Q[s + (action,)] += params.lr * (target - Q[s + (action,)])
            prev_H, H, U = H, tr["nextH"], tr["nextU"]
        rewards[ep] = total
        epsilon = max(params.epsilon_end, epsilon * params.epsilon_decay)
    return Q, rewards


def run_policy(Q, params=None, scenario=None, fixed_action: Optional[int] = None, stochastic=False):
    params = params or MDPParams()
    sc = get_scenario(scenario)
    rng = np.random.default_rng(params.seed + 99)
    H = params.h_base
    prev_H, U, rows = H, 0.0, []
    for day in range(params.day_start, params.day_end + 1):
        logV, P = disease_trajectory(day, sc)
        prev_logV, prevP = disease_trajectory(max(params.day_start, day - 1), sc)
        dlogV, dP, dH = logV - prev_logV, P - prevP, H - prev_H
        L = leakage_risk(day, logV, P, dlogV, dP, sc)
        s = discretize_state(day, logV, P, dlogV, dP, L, H, dH, U, critical_window(day), sc)
        action = fixed_action if fixed_action is not None else int(np.argmax(Q[s]))
        tr = step(day, H, prev_H, U, int(action), params, sc, rng, stochastic=stochastic)
        rows.append(tr)
        prev_H, H, U = H, tr["nextH"], tr["nextU"]
    return rows


def metrics(rows):
    actions = [r["action"] for r in rows]
    return {
        "patient_type": rows[0]["patient_type"],
        "max_H": max(r["H"] for r in rows),
        "final_H": rows[-1]["nextH"],
        "final_U": rows[-1]["nextU"],
        "mean_L": float(np.mean([r["L_leak"] for r in rows])),
        "strong_action_count_a2_a3_a4": sum(a in (2, 3, 4) for a in actions),
        "total_reward": sum(r["reward"] for r in rows),
    }


def with_params(params, **updates):
    return replace(params, **updates)
