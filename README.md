# Auditing the Physics Beneath the Policy
[Read the full paper (PDF)](paper/Auditing_the_Physics_Beneath_the_Policy.pdf)

An empirical audit of rigid-body simulation fidelity, out-of-distribution (OOD) calibration transfer, and closed-loop imitation-learning policy sensitivity across **MuJoCo**, **PyBullet**, and **`gym-pusht` (`pymunk`)**.

> **Core Takeaway:** Modern neural manipulation policies do not operate independently of the classical physics and control layers beneath them. Open-loop engines structurally diverge on sharp-corner impacts, unregularized system identification and naive residual ML both fail silently out-of-distribution, and closed-loop neural policies remain acutely vulnerable to undocumented low-level PD gains and precision contact shifts.

---

## Key Findings

### 1. Open-Loop Contact Solver Audit (`MuJoCo` vs. `PyBullet`)
* **Multiplicative friction mismatch:** PyBullet multiplies body and floor friction ($\mu_{\text{eff}} = 0.6 \times 0.6 = 0.36$) whereas MuJoCo uses pair friction ($0.60$), causing a $7.46\text{ cm}$ sliding RMSE until analytically normalized.
* **Topology-dependent divergence:** Once friction semantics are matched, flat sliding ($0.42\text{ cm}$ RMSE) and spherical rolling ($0.09\text{ cm}$ RMSE) align closely and converge smoothly with smaller $\Delta t$. Sharp-corner box impacts retain a persistent structural gap ($1.62\text{ cm}$ pos / $15.81^\circ$ rot RMSE) between MuJoCo's compliant soft-contact solver and PyBullet's rigid-impulse solver.

### 2. Calibration Transfer vs. Uncertainty-Gated Residual Physics
* **Flat-objective unidentifiability (Classical Sys-ID):** Fitting PyBullet to sliding trajectories leaves restitution unexcited ($\Delta = 0.000000\text{ cm}$ between $e=0.899$ and $e=0.000$), causing Powell to drift to $e=0.899$ and explode OOD impact error to **$46.46\text{ cm}$** ($54.77\text{ cm}$ combined loss). Adding a weak MAP L2 prior ($\lambda = 0.05$) pins $e \approx 0.001$ and cuts OOD position RMSE to **$4.86\text{ cm}$**.
* **Epistemic uncertainty gating (Residual ML):** Naive 1-step residual MLPs diverge OOD (**$76.23\text{ cm}$**). Combining multi-step cumulative-sum loss, zero-initialized bounded outputs, and a 3-seed ensemble abstention gate (`Slide+GatedRes`) reduces OOD position RMSE by $>13\times$ to **$5.58\text{ cm}$** (gate openness $\alpha: 0.92 \to 0.18$).
* **Closed-loop velocity-injection instability:** Teacher-forced $480\text{ Hz}$ velocity injection (`Mixed+ResetVel`) triggers artificial rigid-vs-compliant floor depenetration impulses, causing runaway covariate shift (**$584.54\text{ cm}$** OOD).

![Calibration Transfer](results/fig3_calibration_transfer.png)

### 3. Closed-Loop PushT Sensitivity & SIMPLER Ranking Fidelity (`5,400` Rollouts)
* **Live `gym-pusht 0.1.8` (`pymunk 6.11.1`) code audit:**
  1. **Silent `Body`-vs-`Shape` friction bug:** `agent.friction = 1` and `block.friction = 1` attach unused attributes to `pymunk.Body`, leaving actual collision `Shape` friction at `0.0`.
  2. **Quasi-static zero damping:** `space.damping = 0.0` zeroes all velocity every $10\text{ ms}$ substep.
  3. **Hidden $100\text{ Hz}$ PD loop:** Every $10\text{ Hz}$ policy action runs 10 substeps of $a = K_p(x_{\text{target}} - x) - K_v \dot{x}$ with default gains $(K_p=100, K_v=20)$.
* **Hidden PD bandwidth dominates contact physics:** Halving PD bandwidth (`soft_pd`, $K_p=25, K_v=10$) collapses `Flow-Chunk` binary success by **$4.3\times$** ($52.7\% \to 12.3\%$) and hurts open-loop chunked policies $4\times$ harder than 1-step reactive `BC-MLP`.
* **The continuous metric illusion & micro-ranking inversions:** Under `realistic_combo` (friction + inertia + mild PD shift), `Flow-Chunk` continuous coverage barely moves ($0.885 \to 0.848$), yet strict binary success ($\ge 95\%$ overlap) drops **$13.0\text{ pp}$** ($52.7\% \to 39.7\%$, non-overlapping 95% paired bootstrap CIs) and 9-policy SIMPLER ranking fidelity falls to **Spearman $\rho = 0.733$ ($\text{MMRV} = 0.073$)**.

![PushT Physics Sensitivity](results/fig5_pusht_physics_sensitivity.png)
![PushT Ranking Fidelity](results/fig6_pusht_ranking_fidelity.png)

---

## Repository Structure

```text
.
├── src/
│   ├── exp1_engine_sweep.py        # Exp 1: MuJoCo vs. PyBullet contact & dt sweeps
│   ├── exp2_calibration.py         # Exp 2: Multi-start Sys-ID, MAP prior, & GatedResMLP ablation
│   └── exp3_pusht_sensitivity.py   # Exp 3: PushT bug audit, 9-policy training, & 5,400-ep eval
├── results/
│   ├── exp1_sweep.json             # Raw Exp 1 metrics and environment manifest
│   ├── exp2_calibration.json       # Raw Exp 2 multi-start, per-seed, and per-scene logs
│   ├── exp3_pusht_sensitivity.json # Raw Exp 3 5,400-ep bootstrap CIs & SIMPLER metrics
│   ├── fig1_shape_regime.png
│   ├── fig2_impact_dt_convergence.png
│   ├── fig3_calibration_transfer.png
│   ├── fig4_param_identifiability.png
│   ├── fig5_pusht_physics_sensitivity.png
│   └── fig6_pusht_ranking_fidelity.png
└── .gitignore
```

---

## Reproducing the Experiments

All experiments were executed on CPU-only Linux (Python `3.10.12`, `mujoco 3.17.0`, `pybullet 3.2.7`, `gymnasium 1.4.0`, `gym-pusht 0.1.8`, `pymunk 6.11.1`, `torch 2.14.1+cpu`, `numpy 2.2.6`, `scipy 1.15.3`, `pyarrow 25.0.1`, `matplotlib 3.10.9`).

### 1. Install Dependencies
```bash
pip install mujoco pybullet gymnasium gym-pusht pymunk torch numpy scipy pyarrow matplotlib
```

### 2. Run Experiments 1 & 2
```bash
python3 src/exp1_engine_sweep.py     # ~3.5 s on CPU
python3 src/exp2_calibration.py      # ~84 s on CPU
```

### 3. Download PushT Demonstrations & Run Experiment 3
Download the 206 human keypoint episodes (`25,650` frames) from LeRobot:
```bash
mkdir -p data
curl -fL "https://huggingface.co/datasets/lerobot/pusht_keypoints/resolve/main/data/chunk-000/file-000.parquet" -o data/pusht_keypoints.parquet
python3 src/exp3_pusht_sensitivity.py  # ~15 min training (cached) + ~11 min parallel 5,400-ep eval
```
Checkpoints are cached locally in `results/pusht_checkpoints/` (gitignored) so subsequent runs skip retraining.

---

## Acknowledgments

Inspired by the curriculum and readings of the Georgia Tech OMSCS Physical AI seminar.