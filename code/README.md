# Appendix Code for the Dengue RL Thesis

This folder contains the compact appendix code for the thesis:
**基于半机制病程模型的登革热支持治疗强化学习仿真研究**.

## Files

- `01_data_and_pathology.py` -> Chapter 2.1--2.2, data visualization and representative V/P pathology trajectories.
- `02_leakage_risk.py` -> Chapter 2.3 and Chapter 3 state space, relative leakage warning-risk score `L_leak`.
- `03_mdp_qlearning.py` -> Chapters 3--4, MDP definition and Q-learning solution.
- `04_parameter_sensitivity.py` -> Chapter 5, parameter sensitivity analyses.
- `common.py` -> shared parameters, patient types, actions, MDP transition, reward, Q-learning, and evaluation functions.

## Run Order

```bash
python appendix_code/01_data_and_pathology.py
python appendix_code/02_leakage_risk.py
python appendix_code/03_mdp_qlearning.py
python appendix_code/04_parameter_sensitivity.py
```

All outputs are written to `appendix_outputs/`.

## Dependencies

Required:

- `numpy`
- `pandas`
- `matplotlib`

Optional:

- `scikit-learn`
- `scipy`

The appendix code uses representative trajectories if raw Vuong patient-day data are not available, so the scripts remain runnable for appendix reproduction.
The default Q-learning run uses 10,000 episodes, while parameter sensitivity uses shorter 1,500-episode runs for appendix reproducibility; these can be increased for smoother curves.

## Runtime Environment

The code was prepared for:

- Windows 10/11 or compatible desktop environment
- Python 3.7 or later
- UTF-8 source files
- No GPU requirement
- No LaTeX shell-escape requirement for the appendix listing

## Important Notes

- This code reproduces the semi-mechanistic simulation experiments in the thesis.
- Current parameters are not real clinical causal parameters.
- Treatment actions do not directly change viremia `V` or platelet count `P`.
- `a4_monitor` does not directly lower HCT; it represents monitoring escalation.
- Early transition fitting scripts are not included in the final appendix system because their V/P and leakage-risk functions were replaced by the final pathology model and `L_leak` risk-score code.
- Future EHR/EMS data should be used to re-estimate state-action transition parameters and reward-function weights.
