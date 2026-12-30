# REV8 Stage 3 Frozen Unseen Evaluation Report

## 1. Frozen Test Suite & Protocol
- **Manifest:** `configs/evaluation/rev8_frozen_test_suite_v3.json` (completely disjoint from training seeds, validation seeds `8101..8126`, and earlier exploratory test suite `18000..19199`)
- **Seeds & Scale:** Seeds `60000..65199`, $N = 200$ paired episodes per disturbance class across $6$ classes ($1{,}200$ episodes per controller; $7{,}200$ episodes total in `experiments/runs/rev8_goal_v2/stage3_eval.json`)
- **Controllers Evaluated:**
  1. `CurvFF_PID`: Curvature-feedforward cascaded PID baseline (`use_differential_assist=False`)
  2. `L1_TECS`: Geometric Park $L_1$ + Lambregts TECS (`cand_id=9`, tuned strictly on $N=6$ training-only scenarios via a $12$-candidate grid)
  3. `PPO_Base`: Calm-trained $3.10\text{M}$-step baseline PPO (`44x5`)
  4. `F1_Standalone_FT`: Best validation seed of `S5_MemAW` (`seed101`, fine-tuned from `PPO_Base`, $49$-D leaky/anti-windup integrals + onboard wind estimate, $3.10\text{M}$ steps / $252$ updates)
  5. `F2_Standalone_Scratch`: Best validation seed of `S5_MemAW_Scratch` (`seed101`, score `173.067`, trained from random init through `S1_attitude -> S5 -> S7_waypoints`, $49$-D, $3.10\text{M}$ steps / $252$ updates)
  6. `F3_Residual_5Seed`: Active best validation seed of `S7_Res015` (`seed303`, score `179.013`, residual $\mathbf{u}=\operatorname{clip}(\mathbf{u}_{\text{TECS}} + 0.15\pi_\theta, -1, 1)$, $1.55\text{M}$ steps / $126$ updates before plateau stop; note $3/5$ `F3` seeds collapsed to step-$0$ passive weights while `101, 303` learned active residuals)
- **Primary Safety Metrics:**
  - **Envelope survival:** Zero termination violations (`min_tas=8.0` m/s, `max_roll=45°`, `max_pitch=25°`, `max_alt_deviation=30 m`, `max_cross_track=100 m`, `min_agl=15 m`).
  - **Stall-free survival:** Survived AND minimum episode true airspeed $V_{\text{tas,min}} \ge 8.456\text{ m/s}$ ($1g$ stall at $C_{L,\max}=1.05$, $200\text{ m}$ MSL).
  - **Uncertainty:** Wilson $95\%$ CIs for proportions; paired Wald/Tango $95\%$ CIs and exact two-sided McNemar $p$-values for paired binary comparisons; paired mean $\pm 1.96\,\text{SE}$ for continuous metrics.

---

## 2. Pooled Overall Results ($N = 1{,}200$ Paired Episodes per Controller)

| Controller | Env. Surv. [95% CI] | Stall-Free [95% CI] | Comp. [95% CI] | CT RMS (m) | Alt RMS (m) | Min Margin [Mean] (m/s) | Exec Slew | Non-Completion Causes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `CurvFF_PID` | 99.2% [98.6, 99.6] | 97.4% [96.4, 98.2] | **94.7%** [93.2, 95.8] | $4.39 \pm 0.15$ | $0.87 \pm 0.03$ | `-0.49` [+2.15] | 0.0120 | timeout: 55, min_tas: 9 |
| `L1_TECS` | **99.9%** [99.5, 100.0] | **99.1%** [98.4, 99.5] | 94.0% [92.5, 95.2] | $2.43 \pm 0.10$ | $1.11 \pm 0.09$ | **`-0.40`** [+2.29] | 0.0190 | timeout: 71, max_alt: 1 |
| `PPO_Base` | 95.8% [94.5, 96.8] | 93.3% [91.8, 94.6] | 82.6% [80.3, 84.6] | $8.69 \pm 0.40$ | $1.02 \pm 0.04$ | `-0.50` [+2.09] | 0.0066 | timeout: 158, min_tas: 21, max_ct: 17, max_roll: 12, max_alt: 1 |
| `F1_Standalone_FT` | 94.5% [93.1, 95.7] | 92.2% [90.5, 93.6] | 91.8% [90.1, 93.2] | $3.64 \pm 0.30$ | $0.76 \pm 0.05$ | `-0.50` [+2.05] | 0.0102 | max_roll: 59, timeout: 33, min_tas: 7 |
| `F2_Standalone_Scratch` | 94.7% [93.2, 95.8] | 92.8% [91.1, 94.1] | 91.3% [89.6, 92.8] | $3.74 \pm 0.33$ | **0.69 ± 0.04** | `-0.50` [+1.95] | 0.0070 | timeout: 40, max_roll: 28, min_tas: 23, max_ct: 13 |
| `F3_Residual_5Seed` | **99.9%** [99.5, 100.0] | **99.1%** [98.4, 99.5] | 94.0% [92.5, 95.2] | **2.36 ± 0.09** | $1.11 \pm 0.09$ | `-0.41` [+2.30] | 0.0192 | timeout: 71, max_alt: 1 (`res_raw_slew=0.0035`, `mean_res=0.0073`) |

---

## 3. Per-Class Performance Breakdown ($N = 200$ per Cell)

| Class | Controller | Surv. (%) | Stall-Free (%) | Comp. (%) | CT RMS (m) | Alt RMS (m) | Min Margin (m/s) | Non-Completion Counts |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `nominal` | `CurvFF_PID` | 100.0 | 100.0 | 100.0 | 3.47 | 0.79 | +2.40 | — |
| `nominal` | `L1_TECS` | 100.0 | 100.0 | 100.0 | 1.65 | 0.71 | +2.42 | — |
| `nominal` | `PPO_Base` | 100.0 | 100.0 | 95.5 | 6.05 | 0.81 | +2.06 | timeout: 9 |
| `nominal` | `F1_Standalone_FT` | 100.0 | 100.0 | 100.0 | 1.65 | 0.54 | +1.70 | — |
| `nominal` | `F2_Standalone_Scratch` | 100.0 | 100.0 | 100.0 | 1.49 | 0.55 | +1.23 | — |
| `nominal` | `F3_Residual_5Seed` | 100.0 | 100.0 | 100.0 | 1.58 | 0.71 | +2.42 | — |
| `steady_crosswind` | `CurvFF_PID` | 100.0 | 100.0 | 88.5 | 3.32 | 0.81 | +2.40 | timeout: 23 |
| `steady_crosswind` | `L1_TECS` | 100.0 | 100.0 | 87.0 | 1.66 | 0.74 | +2.41 | timeout: 26 |
| `steady_crosswind` | `PPO_Base` | 100.0 | 100.0 | 75.0 | 8.02 | 0.82 | +1.97 | timeout: 50 |
| `steady_crosswind` | `F1_Standalone_FT` | 100.0 | 100.0 | 88.5 | 2.53 | 0.56 | +1.75 | timeout: 23 |
| `steady_crosswind` | `F2_Standalone_Scratch` | 100.0 | 100.0 | 87.0 | 1.96 | 0.57 | +1.32 | timeout: 26 |
| `steady_crosswind` | `F3_Residual_5Seed` | 100.0 | 100.0 | 87.0 | 1.60 | 0.74 | +2.45 | timeout: 26 |
| `gust_1cos` | `CurvFF_PID` | 95.5 | 84.5 | 95.0 | 3.38 | 1.03 | -0.49 | min_tas: 9, timeout: 1 |
| `gust_1cos` | `L1_TECS` | **100.0** | **95.0** | **99.5** | 1.67 | 0.91 | -0.40 | timeout: 1 |
| `gust_1cos` | `PPO_Base` | 89.5 | 75.0 | 84.0 | 6.89 | 0.94 | -0.50 | min_tas: 21, timeout: 11 |
| `gust_1cos` | `F1_Standalone_FT` | 97.0 | 83.0 | 96.5 | 2.22 | 0.66 | -0.50 | min_tas: 6, timeout: 1 |
| `gust_1cos` | `F2_Standalone_Scratch` | 90.0 | 78.5 | 89.5 | 2.09 | 0.69 | -0.50 | min_tas: 20, timeout: 1 |
| `gust_1cos` | `F3_Residual_5Seed` | **100.0** | **95.0** | **99.5** | 1.60 | 0.91 | -0.41 | timeout: 1 |
| `mass_cg_thrust` | `CurvFF_PID` | 100.0 | 100.0 | 100.0 | 3.47 | 0.79 | +2.42 | — |
| `mass_cg_thrust` | `L1_TECS` | 100.0 | 100.0 | 100.0 | 1.64 | 0.71 | +2.42 | — |
| `mass_cg_thrust` | `PPO_Base` | 100.0 | 100.0 | 93.0 | 6.40 | 0.91 | +1.82 | timeout: 14 |
| `mass_cg_thrust` | `F1_Standalone_FT` | 100.0 | 100.0 | 100.0 | 1.67 | 0.54 | +1.54 | — |
| `mass_cg_thrust` | `F2_Standalone_Scratch` | 100.0 | 100.0 | 100.0 | 1.56 | 0.54 | +0.97 | — |
| `mass_cg_thrust` | `F3_Residual_5Seed` | 100.0 | 100.0 | 100.0 | 1.57 | 0.71 | +2.45 | — |
| `capture_vertical` | `CurvFF_PID` | 100.0 | 100.0 | 100.0 | 5.93 | 0.86 | +2.42 | — |
| `capture_vertical` | `L1_TECS` | 100.0 | 100.0 | 100.0 | 4.36 | 0.76 | +2.40 | — |
| `capture_vertical` | `PPO_Base` | 95.0 | 95.0 | 90.5 | 8.85 | 1.12 | +1.88 | max_roll: 10, timeout: 9 |
| `capture_vertical` | `F1_Standalone_FT` | 78.5 | 78.5 | 78.5 | 8.94 | 1.31 | +0.98 | max_roll: 43 |
| `capture_vertical` | `F2_Standalone_Scratch` | 90.0 | 90.0 | 90.0 | 7.37 | 0.96 | +1.26 | max_roll: 20 |
| `capture_vertical` | `F3_Residual_5Seed` | 100.0 | 100.0 | 100.0 | 4.30 | 0.76 | +2.42 | — |
| `oei_fault` | `CurvFF_PID` | **100.0** | **100.0** | 84.5 | 6.78 | 0.96 | +0.26 | timeout: 31 |
| `oei_fault` | `L1_TECS` | 99.5 | 99.5 | 77.5 | 3.59 | 2.84 | +2.02 | timeout: 44, max_alt: 1 |
| `oei_fault` | `PPO_Base` | 90.0 | 90.0 | 57.5 | 15.94 | 1.53 | -0.34 | timeout: 65, max_ct: 17, max_roll: 2, max_alt: 1 |
| `oei_fault` | `F1_Standalone_FT` | 91.5 | 91.5 | **87.0** | 4.82 | 0.95 | -0.47 | max_roll: 16, timeout: 9, min_tas: 1 |
| `oei_fault` | `F2_Standalone_Scratch` | 88.0 | 88.0 | 81.5 | 7.95 | 0.83 | -0.46 | max_ct: 13, timeout: 13, max_roll: 8, min_tas: 3 |
| `oei_fault` | `F3_Residual_5Seed` | 99.5 | 99.5 | 77.5 | **3.52** | 2.85 | **+2.05** | timeout: 44, max_alt: 1 |

---

## 4. Paired Comparisons ($N = 1{,}200$) & Exact McNemar Tests

| Comparison (A vs B) | $\Delta$ Surv. (pp) [McNemar $p$] | $\Delta$ Stall-Free (pp) [$n_{10}/n_{01}$, $p$] | $\Delta$ Comp. (pp) [$n_{10}/n_{01}$, $p$] | $\Delta$ CT RMS (m) | $\Delta$ Margin (m/s) | $\Delta$ Slew |
|---|---|---|---|---:|---:|---:|
| `L1_TECS` vs `CurvFF_PID` | `+0.67 ± 0.52` ($p=0.0215$) | **`+1.67 ± 0.98`** (`28/8`, $p=0.0012$) | `-0.67 ± 1.15` (`21/29`, $p=0.322$) | **`-1.97 ± 0.08`** | `+0.145 ± 0.019` | `+0.0070` |
| `F1_Standalone_FT` vs `L1_TECS` | `-5.42 ± 1.28` ($p < 10^{-4}$) | **`-6.92 ± 1.56`** (`7/90`, $p < 10^{-4}$) | `-2.25 ± 1.55` (`32/59`, $p=0.0061$) | **`+1.21 ± 0.24`** | `-0.247 ± 0.023` | `-0.0088` |
| `F1_Standalone_FT` vs `CurvFF_PID` | `-4.75 ± 1.31` ($p < 10^{-4}$) | `-5.25 ± 1.42` (`8/71`, $p < 10^{-4}$) | `-2.92 ± 1.53` (`27/62`, $p=2.7\times 10^{-4}$) | `-0.75 ± 0.26` | `-0.102 ± 0.017` | `-0.0019` |
| `F2_Standalone_Scratch` vs `L1_TECS` | `-5.25 ± 1.26` ($p < 10^{-4}$) | `-6.33 ± 1.49` (`6/82`, $p < 10^{-4}$) | `-2.67 ± 1.32` (`17/49`, $p=1.0\times 10^{-4}$) | `+1.31 ± 0.27` | `-0.344 ± 0.029` | `-0.0120` |
| `F1_Standalone_FT` vs `PPO_Base` | `-1.25 ± 1.39` ($p=0.101$) | `-1.17 ± 1.42` (`31/45`, $p=0.135$) | **`+9.17 ± 2.17`** (`148/38`, $p < 10^{-4}$) | **`-5.05 ± 0.40`** | `-0.042 ± 0.015` | `+0.0035` |
| `F1_Standalone_FT` vs `F2_Scratch` | `-0.17 ± 1.35` ($p=0.904$) | `-0.58 ± 1.30` (`28/35`, $p=0.450$) | `+0.42 ± 1.43` (`41/36`, $p=0.649$) | `-0.10 ± 0.25` | `+0.098 ± 0.014` | `+0.0032` |
| `F3_Residual_5Seed` vs `L1_TECS` | `0.00 ± 0.00` ($p=1.00$) | `0.00 ± 0.00` (`0/0`, $p=1.00$) | `0.00 ± 0.00` (`0/0`, $p=1.00$) | **`-0.066 ± 0.007`** | `+0.005 ± 0.001` | `+0.0002` |

---

## 5. Non-Completion Root Causes & OEI / Capture Mechanisms
1. **Why Both Classical Controllers Complete ~87–88.5% in `steady_crosswind`:** Across all well-tracking controllers (`CurvFF_PID` 88.5%, `F1` 88.5%, `L1_TECS` 87.0%, `F2` 87.0%, `F3` 87.0%), non-completions are **100% clean `timeout_incomplete` (100.0% survival, 100.0% stall-free)**. For `L1_TECS`'s $26$ crosswind timeouts, mean route length is $2{,}399.9\text{ m}$, steady wind is $3.91$–$5.98\text{ m/s}$ (mean $5.14\text{ m/s}$ vs.\ $4.15\text{ m/s}$ on completed episodes), and mean groundspeed drops to $7.18\text{ m/s}$ (requiring $>334\text{ s}$ for $2{,}400\text{ m}$), terminating cleanly at `mean route_progress = 0.884` at the $300\text{ s}$ horizon. Furthermore, switching from `XML CD0=0.041` to `VSPAERO CD0=0.0131` leaves crosswind completion **unchanged at `82.0% -> 82.0%`** for both `CurvFF_PID` and `L1_TECS`, proving timeouts are a kinematic groundspeed-horizon bound rather than tracking error.
2. **Why `L1_TECS` Has Lower OEI Completion (77.5% vs `CurvFF_PID` 84.5%) and Higher OEI `alt_rms` (2.84 m vs 0.96 m):** Verified directly from `src/controllers/l1_tecs.py` (`tecs_speed_weight = 1.50` tuned candidate, boosting to $w_V(1+1.8u)$ near underspeed): under `XML CD0=0.041`, single-engine continuous thrust lacks excess power in sustained turns to hold both $11.0\text{ m/s}$ IAS and reference altitude. `L1_TECS` intentionally prioritizes airspeed via `balance_err` (`mar_min = +2.02 m/s`, ZERO stalls), accepting altitude sag (`alt_rms = 2.84 m`, 1 `max_alt_deviation` trip on right-OEI seed `65014`), whereas `CurvFF_PID` pitches to hold altitude (`alt_rms = 0.96 m`) down to `+0.26 m/s` margin. Confirming this exact power-margin mechanism, reducing drag to `VSPAERO CD0=0.0131` restores `L1_TECS` OEI performance to **`100.0%` survival, `100.0%` completion, `alt_rms = 0.74 m`, `CT = 2.39 m`**.
3. **Where Standalone RL (`F1`) Gains vs Fails:** Stage 2 upgrades fix `PPO_Base` tracking/completion (`+9.17 pp` completion, `-5.05 m` CT), and `F1` even finishes `+9.5 pp` more `oei_fault` routes than `L1_TECS` ($p=0.0034$) by maintaining lower altitude error (`0.95 m` vs `2.84 m`). However, this comes at `-8.0 pp` OEI stall-free survival (`16` `max_roll` trips + `1` `min_tas` trip) and a catastrophic **`capture_vertical` collapse** (`78.5%` vs `100.0%`, **43/200 early `max_roll` crashes** within `1.66..59.06 s`, median `2.64 s`, across all 8 mission families). By inspection across left/right OEI (`L: 89.5% comp / 91.4% surv` vs `R: 84.2% comp / 91.6% surv`), Stage 2 DR (`p=0.25` L/R OEI) resolved `PPO_Base`'s severe left-engine bias (`41.0%` L vs `75.8%` R) while still lagging `L1_TECS` on `gust_1cos` (`-12.0 pp` stall-free, $p=1.16\times 10^{-4}$).

---

## 6. Physical Model Sensitivity (`stage3_sensitivity.json`)

### 6.1 Stall-Speed Assumption Sweep ($C_{L,\max} \in [0.90, 1.20]$, $N=1{,}200$)

| Assumed $C_{L,\max}$ | $V_s$ ($1g$, m/s) | `CurvFF_PID` | `L1_TECS` | `PPO_Base` | `F1_Standalone_FT` | `F2_Scratch` | `F3_Residual_5Seed` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.90` | `9.134` | 90.25% | **95.17%** | 88.00% | 87.08% | 86.58% | 95.00% |
| `1.00` | `8.665` | 95.75% | **98.17%** | 91.42% | 91.17% | 91.08% | **98.17%** |
| **`1.05` (Nom.)** | **`8.456`** | 97.42% | **99.08%** | 93.33% | 92.17% | 92.75% | **99.08%** |
| `1.15` | `8.080` | 99.17% | **99.83%** | 95.42% | 94.25% | 94.50% | **99.83%** |
| `1.20` | `7.910` | 99.25% | **99.92%** | 95.75% | 94.50% | 94.67% | **99.92%** |

Controller ranking (`L1_TECS` $\approx$ `F3_Residual` > `CurvFF_PID` > standalone PPOs) is strictly invariant across the entire $C_{L,\max} \in [0.90, 1.20]$ range.

### 6.2 Plant Zero-Lift Drag Sensitivity ($N = 250$ Paired: `XML CD0=0.041` vs `VSPAERO CD0=0.0131`)

| Controller | `XML` Surv / SF / Comp (%) | `VSP` Surv / SF / Comp (%) | `XML -> VSP` CT RMS (m) | $\Delta$ CT (VSP$-$XML) | Mean Final Throttle `XML -> VSP` | $\Delta$ Comp [McNemar $p$] |
|---|---|---|---|---:|---:|---|
| `CurvFF_PID` | 99.2 / 96.4 / 91.6 | 98.8 / 96.8 / 93.6 | $4.39 \to 4.00$ | `-0.39 ± 0.14` | `0.850 -> 0.757` | `+2.0 pp` ($p=0.125$) |
| `L1_TECS` | 100.0 / 99.2 / 91.2 | **100.0 / 99.2 / 96.0** | $2.42 \to 2.21$ | `-0.21 ± 0.07` | `0.847 -> 0.758` | **`+4.8 pp`** ($p=4.9\times 10^{-4}$) |
| `PPO_Base` | 95.6 / 92.4 / 80.0 | 97.6 / 96.0 / 89.6 | $8.54 \to 7.48$ | `-1.06 ± 0.55` | `0.865 -> 0.799` | `+9.6 pp` ($p=3.9\times 10^{-5}$) |
| `F1_Standalone_FT` | 93.6 / 89.6 / 88.0 | 95.6 / 94.8 / 92.0 | $3.97 \to 3.39$ | `-0.58 ± 0.22` | `0.847 -> 0.772` | `+4.0 pp` ($p=0.0064$) |
| `F2_Scratch` | 93.2 / 89.2 / 88.0 | 97.6 / 95.2 / 94.0 | $3.97 \to 3.22$ | `-0.75 ± 0.62` | `0.856 -> 0.764` | `+6.0 pp` ($p=2.8\times 10^{-4}$) |
| `F3_Residual_5Seed` | 100.0 / 99.2 / 91.2 | **100.0 / 99.2 / 96.0** | $2.36 \to 2.15$ | `-0.21 ± 0.07` | `0.847 -> 0.758` | **`+4.8 pp`** ($p=4.9\times 10^{-4}$) |

All controllers benefit from the lower-drag VSPAERO plant (`mean_final_throttle` drops by ~`0.09`), and every relative ranking remains preserved: `F3_Residual_5Seed` preserves the $-0.06\text{ m}$ micro-refinement over `L1_TECS` while both reach $100\%$ survival/completion in OEI ($N=50$) and remain decisively ahead of standalone PPO.
