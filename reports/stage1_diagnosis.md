# Stage 1 Diagnosis & Proposed Stage 2 Training Plan (`reports/stage1_diagnosis.md`)

**Branch:** `rev8-rigor-goal`  
**Base Commit:** `fec25c0d8805e67c14fc267c979321c0f759f86f`  
**Status:** Stage 1 complete — **stopped awaiting user approval before Stage 2 training.**

---

## Summary of Stage 1 Investigation Status

| # | Item | Status | One-Line Root-Cause Summary |
|---|---|---|---|
| 1 | **Residual (`Residual_PPO` vs `L1_TECS`, $\alpha$-sweep)** | **Confirmed** | Weights changed negligibly over `8–12` PPO updates (`||aw|| = 0.0176–0.0261`, `std ≈ 0.100`); `mean(|\alpha \pi|) = 0.0011–0.0036`, so trajectories track `L1_TECS` within `0.016–0.123 m` CT. Nonzero trajectory delta confirmed via new unit test. |
| 2 | **Attribution (`L1_TECS` on 11 val scenarios)** | **Confirmed** | Pure `L1_TECS` ($\alpha=0$) already achieves `100.0%` surv, `81.8%` comp, `1.979 m` CT, `+0.759 m/s` margin, and `4.82 m` left-OEI CT (`True`). Prior attribution of `10.32 -> 1.98 m` and left-OEI rescue to RL was an attribution error. |
| 3 | **Training length (`65k / 98k` vs `3.1M`)** | **Confirmed** | `run_phase3_ablations.py` ran `n_envs=8, n_steps=1024` (`8,192` steps/update): `65,536` steps = **8 updates** (`512` grad steps) and `98,304` steps = **12 updates** (`768` grad steps), vs. `3,096,576` steps (`189` updates @ `16 × 1024`, `n_epochs=6`, `1,008` minibatches/stage) for `PPO_s81_latest`. |
| 4 | **Finalist (`PPO_DR+Mirror` test reversal)** | **Confirmed** | Mirror sign mappings are exact (verified across all 44 obs + 5 act channels + new JSBSim plant reflection test). The prior finalist combined **3 features** (`DR + Airfloor + Mirror`), trained only **12 updates**, and selected `s101` for `100%` val survival (`3/3` val gust seed luck; 5-seed mean `gust_6` was `73%`), while already degrading validation `nominal` (`100% -> 67%` comp, `6.8 -> 7.9 m` CT) and `oei_right` (`100% -> 0%` comp). |
| 5 | **Slew mismatch (`0.0003` Table I vs `0.019` Table II)** | **Confirmed** | Table I (`_eval_val_worker` in `run_phase3_ablations.py`) measured slew on raw residual `actor.predict_action(obs)` (`0.00031–0.00032`) before adding `u_L1_TECS` or multiplying by $\alpha$; Table II (`run_phase4_eval.py`) measured slew on `info["executed_action"]` (`0.0188–0.0190`), dominated by `L1_TECS` (`0.01930` on val, `0.0189` on frozen suite). |
| 6 | **Plant drag, propulsion trace, & `CLmax` / tail** | **Confirmed** | Traced every `rev8_22.xml` coefficient to `scripts/build_uav_rev7_sim.py` & `scripts/rev8.py` (`CD0 = 0.041 = 0.037 + 0.004`, `2.05x` higher than VSPAERO `full.polar` `CD = 0.02497..0.03443`). `CLmax` sensitivity evaluated across `0.90–1.20`; tail incidence effectiveness shown to depend on $\tau_e$ (`1.28–1.54°` elev per `1°` incidence in OpenVSP/`cg_tail.csv`, not `1:1`). |

---

## Detailed Evidence per Stage 1 Item

### 1. Residual Policy Audit (`A6_res_015`, `A7_res_030`, `A8_res_050`, `A6_final_s303`)
Code inspection (`scripts/goal/run_phase3_ablations.py` lines `82–86`, `src/rl/goal_env_wrapper.py` lines `251–255`) and checkpoint weight inspection (`PPO.load`):
- **Action Composition:** `exec_act = np.clip(u_L1_TECS + alpha * np.clip(pi(obs), -1, 1), -1, 1)`.
- **Weight & Std Initialization (`_init_residual_small_weights`):** Shrank `action_net.weight` by `0.05x`, zeroed `action_net.bias`, and set `log_std = -2.3` (`std = 0.1003`). Combined with `alpha = 0.15`, effective exploration noise in physical control space was only `0.15 * 0.1003 = 0.015`.
- **Saved Checkpoint Inspection:**

| Checkpoint | Env Steps | PPO Updates | Output `std` (mean across 5 ch) | `\|\|action_net.weight\|\|` | `max\|action_net.bias\|` | Raw `max\|pi(o)\|` (val) | Scaled `max\|\alpha \pi\|` | `mean\|\alpha \pi\|` | `max\|dCT\|` vs $\alpha=0$ | `max\|dAlt\|` vs $\alpha=0$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L1_TECS` ($\alpha=0$) | — | — | — | — | — | — | `0.0000` | `0.00000` | `0.00000 m` | `0.00000 m` |
| `A6_res_015_s101` | `65,536` | `8` | `~0.1002` | `0.0176` | `0.00059` | `0.0281` | `0.0042` | `0.00107` | `0.01625 m` | `0.00201 m` |
| `A7_res_030_s101` | `65,536` | `8` | `~0.1002` | `0.0178` | `0.00061` | `0.0290` | `0.0087` | `0.00208` | `0.03051 m` | `0.00431 m` |
| `A8_res_050_s101` | `65,536` | `8` | `~0.1002` | `0.0180` | `0.00065` | `0.0298` | `0.0149` | `0.00364` | `0.04723 m` | `0.00742 m` |
| `A6_res_015_final_s303` | `98,304` | `12` | `~0.1005` | `0.0261` | `0.00135` | `0.0561` | `0.0084` | `0.00192` | `0.12328 m` | `0.00654 m` |

- **Why $\alpha \in \{0.15, 0.30, 0.50\}$ were nearly identical:** The residual MLP did load cleanly (`max|pi| = 0.028–0.056 > 0`) and did modify closed-loop controls (`ch_rms = [0.0008–0.0028, ...]`), **but** `lr=5e-5` across only `8` updates (`65k` steps) left `||aw||` at `0.018` vs `0.342` for normal PPO and `std` pinned at `0.100` (`exp(-2.3)`), yielding `< 0.4%` mean action perturbation (`mean|\alpha \pi| <= 0.00364`) — so all three $\alpha$ runs effectively evaluated `L1_TECS`!
- **Regression Tests Added:** `tests/unit/test_residual_rl.py` (`test_nonzero_residual_action_changes_trajectory_vs_alpha_zero` and `test_saved_residual_checkpoint_weight_change_and_nonzero_output`) proves a nonzero residual action changes closed-loop roll (`> 0.015 rad`), altitude (`> 0.05 m`), and cross-track (`> 0.05 m`) relative to $\alpha=0$, and passes.

---

### 2. Attribution on Identical 11 Validation Scenarios
Running pure `ClassicalL1TECS` ($\alpha=0$) and `PID_L1` on the exact `_val_suite_for_model` suite (`8101..8123`, `oei_left`, `oei_right`) alongside Phase 3 checkpoints yields:

| Controller (on exact 11 Val Cases) | Surv. | Comp. | CT RMS (m) | Alt RMS (m) | Min Stall Margin (m/s) | Raw Slew | Exec Slew | `oei_left` CT / Comp | `oei_right` CT / Comp |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`L1_TECS` ($\alpha=0$, no RL)** | **`100.0%`** | **`81.8%`** | **`1.979`** | **`0.960`** | **`+0.759`** | `0.01930` | `0.01930` | `4.82 m / True` | `4.95 m / False` |
| `PID_L1` (`CurvFF_PID`) | `100.0%` | `90.9%` | `3.650` | `0.807` | `+0.015` | `0.01217` | `0.01217` | `8.46 m / True` | `8.73 m / True` |
| `A0_PPO_s81_latest` (Base) | `90.9%` | `72.7%` | `10.317` | `1.052` | `-0.462` | `0.00635` | `0.00635` | `35.43 m / False` | `8.69 m / True` |
| `A5_dr_mirror_final_s101` | `100.0%` | `63.6%` | `10.013` | `0.854` | `-0.393` | `0.00643` | `0.00643` | `31.09 m / False` | `10.72 m / False` |
| `A6_res_015_s101` (screen) | `100.0%` | `81.8%` | `1.981` | `0.960` | `+0.759` | `0.00031` | `0.01931` | `4.84 m / True` | `4.94 m / False` |
| `A6_res_015_final_s303` | `100.0%` | `81.8%` | `1.979` | `0.961` | `+0.761` | `0.00032` | `0.01928` | `4.78 m / True` | `5.07 m / False` |

**Attribution Finding:** Switching to tuned `L1_TECS` alone accounts for **100%** of the `10.317 -> 1.979 m` CT improvement, **100%** of the `+0.759 m/s` stall-margin gate pass, and **100%** of the `oei_left` recovery (`35.43 -> 4.82 m`). Under-trained residual RL contributed near zero additional gain (`1.981` vs `1.979 m` CT).

---

### 3. Training Length & PPO Update Audit
- **Base `PPO_s81_latest` (`configs/training/rev8_altitude.json`):** `n_envs = 16`, `n_steps = 1024` $\implies$ `16,384` env steps/update, `batch_size = 512`, `n_epochs = 6` (`192` grad steps/update), `lr = 1e-4`, `ent_coef = 2e-4`, total `3,096,576` env steps (**`189` PPO rollout updates**, `36,288` grad steps across `S1..S8`). Wait: `validation_history.jsonl` has `62` evaluation points (`every 49,152 steps` = every `3` updates) confirming `3,096,576` total steps at `rollout_0003096576.zip`.
- **Phase 3 Screening (`A1..A8`):** `n_envs = 8`, `n_steps = 1024` $\implies$ `8,192` env steps/update, `n_epochs = 4`, `lr = 5e-5`, `total_steps = 65,536` $\implies$ **only `8` PPO rollout updates (`512` grad steps)** — `2.1%` of base training steps (`4.2%` of base updates).
- **Phase 3 Finalists (`A5_dr_mirror_final`, `A6_res_015_final`):** `98,304` steps $\implies$ **only `12` PPO rollout updates (`768` grad steps)**. Actor weights barely moved from `PPO_s81_latest` (`d_pi0 = 0.0697–0.0907`, `d_aw = 0.0161–0.0226`).

---

### 4. Finalist Audit (`PPO_DR+Mirror` vs `PPO_Base`)
1. **Mirror Sign Audit:** All `18/44` lateral observation channels in `src/rl/mirror_aug.py` (`OBS_MIRROR_FLIP_INDICES`) and `3/5` lateral action channels (`ACT_MIRROR_FLIP_INDICES = (0, 2, 4)`) match `src/sim/schema.py` and `src/envs/fixed_wing_env.py`. Furthermore, new closed-loop JSBSim test `test_jsbsim_plant_and_rev8_mixer_lateral_mirror_symmetry` (`tests/unit/test_mirror_symmetry.py`) proves exact sign inversion across `+aileron/+rudder/+differential` vs negated inputs (`roll = ±0.07475 rad`, `p = ±0.1981 rad/s`, `r = ±0.123 rad/s` to `< 3e-4` over `0.5 s`).
2. **Components Actually Included:** `A5_dr_mirror` combined **three** simultaneous changes (`enable_dr=True`, `enable_airspeed_floor=True`, `mirror_coef=0.25`) — not mirror alone!
3. **Cause of Validation-to-Test Reversal:** Per-case validation breakdown (`phase3_ablations.json`):
   - `A0_baseline`: `nominal (100/100/6.8 m)`, `crosswind_5 (100/67/7.2 m)`, `gust_6 (67/67/9.1 m)`, `oei_left (100/0/35.4 m)`, `oei_right (100/100/8.7 m)`.
   - `A5_dr_mirror_final` (`5`-seed mean): `gust_6` averaged **`73%` surv / `73%` comp (`8.1 m` CT)** — barely different from `A0` (`67%`). Seed `101` happened to pass `3/3` validation gust runs (`100%`), causing `run_phase4_eval.py`'s lexicographic selector `(-surv, -comp, ct)` to pick `s101` **despite** `s101` already degrading `nominal` completion (`100% -> 67%`, CT `6.8 -> 7.9 m`), `crosswind_5` CT (`7.2 -> 8.2 m`), and `oei_right` (`100% -> 0%` comp, `8.7 -> 10.7 m`). Thus, `12`-update DR perturbations noisily weakened nominal/crosswind tracking while `N=3` validation survival selected an outlier seed whose `gust` luck regressed on `N=200` test episodes (`91.5%` vs `90.5%`, while CT degraded in every class: `6.43 vs 5.68 m` nominal, `9.24 vs 8.31 m` crosswind).

---

### 5. Slew Mismatch (`0.0003` Table I vs `0.019` Table II)
Verified directly in `clean_res_probe.py`:
- **Table I (`0.0003`):** `scripts/goal/run_phase3_ablations.py` computed slew on `act = actor.predict_action(obs)` (`raw_slew = 0.00031–0.00032`), i.e., **step-to-step change of the tiny unscaled residual vector alone**, omitting both `u_L1_TECS` and `alpha`.
- **Table II (`0.019`):** `scripts/goal/run_phase4_eval.py` computed slew on `info["executed_action"]` (`exec_slew = 0.01931` on val, `0.0188–0.0190` on frozen suite), i.e., the **actual physical actuator command** `clip(u_L1_TECS + alpha * act, -1, 1)` delivered to the servo model.

---

### 6. Plant Coefficients, Drag Source, `CLmax` Margin Sensitivity, & Tail Incidence Effectiveness
1. **Exact Provenance of `models/aircraft/rev8_22/rev8_22.xml` (`scripts/build_uav_rev7_sim.py`, `scripts/rev8.py`, `docs/UAV_REV7_SIMULATION.md`, `docs/UAV_REV8_SIMULATION.md`):**
   - `CL(alpha)`: OpenVSP `full` sweep at `0°` (`0.439766`) and `4°` (`0.804431`), plus `REV7` thin/clean `8°` (`1.05`) and `-6°` (`-0.077`), plus Stage 1 Viterna-Corrigan post-stall (`>8°`) + `0.20 * fcs/de`.
   - `CD`: `CD0 = 0.041` hardcoded by replacing `<value>0.037</value>` (`0.022` clean wing/tail + `0.015` assumed REV7 installation allowance) with `0.041` (`+0.004` twin nacelle/mount allowance above REV7; `docs/UAV_REV8_SIMULATION.md` line 35 states explicitly no VSPAERO drag saving was credited), plus `0.03 * CL^2 + 0.06 * de^2 + 1.2 * sin^2(alpha)` (assumed extensions) + Stage 1 post-stall drag increment. At `11 m/s` trim (`CL=0.6087, de=-0.281 rad`), `CD = 0.0569` (`D = 2.089 N`) vs. OpenVSP `full.polar` `CD = 0.0289` (`1.016 N`, `2.05x` lower).
   - Pitch/Roll/Yaw: `C_m0 = -0.08314364`, `C_ma = -0.305 /rad` (from OpenVSP `full` `0/2/4°` around `AERORP = 0.307366 m`; balanced at `X_cg = 0.303 m` giving `7.93%` static margin to `NP = 0.31958 m`); `C_mde = -0.36 /rad` (`pitch.polar` gives `-0.3562 /rad`); `C_lda = 0.0375`, `C_ndr = -0.0221`, `C_nda = -0.00205`, `C_ldr = 0.0118` (mapped from thin-surface OpenVSP sweeps); damping (`C_lp=-0.5, C_mq=-5.0, C_nr=-0.08`) and sideslip (`C_Yb=-0.3, C_lb=-0.03, C_nb=0.07`) are explicit provisional surrogate assumptions.
   - Propulsion (`fcs/left-lbs`, `fcs/right-lbs`): Static `3S` A2212 920 KV / `1045` bench points (`50/75/100% -> 210/420/680 gf, 1.8/5.2/10 A`, quadratic continuation `<50%`), scaled by `APC 10x4.5MR` `7000 RPM` `CT(J)/CP(J)` (`J_0 = 0.5879`), capped at `10 A/motor`, multiplied by `0.8x` (`lower` scenario), plus `0.08` windmilling disk drag past `J_0`.
2. **`CLmax` Sensitivity Across All 1,200 Frozen Paired Episodes per Controller (`200 m MSL, rho = 1.2016 kg/m^3`):**

| Assumed `CLmax` | $1g$ $V_s$ (m/s) | `CurvFF_PID` Stall-Free (`N`, mean margin) | `L1_TECS` Stall-Free | `PPO_Base` Stall-Free | `PPO_DR+Mirror` Stall-Free | `Residual_PPO` Stall-Free |
|---:|---:|---|---|---|---|---|
| `0.90` | `9.134` | `89.8%` (`123`, `+1.49`) | `95.8%` (`51`, `+1.62`) | `88.1%` (`143`, `+1.40`) | `89.8%` (`123`, `+1.46`) | `95.8%` (`51`, `+1.62`) |
| `1.00` | `8.665` | `96.1%` (`47`, `+1.96`) | `98.2%` (`21`, `+2.09`) | `93.6%` (`77`, `+1.87`) | `94.5%` (`66`, `+1.93`) | `98.3%` (`20`, `+2.09`) |
| **`1.05` (baseline)** | **`8.456`** | `97.8%` (`26`, `+2.17`) | **`98.9%`** (`13`, `+2.30`) | `95.2%` (`57`, `+2.08`) | `96.5%` (`42`, `+2.14`) | **`98.9%`** (`13`, `+2.30`) |
| `1.15` | `8.080` | `99.7%` (`4`, `+2.54`) | `99.6%` (`5`, `+2.68`) | `98.1%` (`23`, `+2.45`) | `98.2%` (`21`, `+2.52`) | `99.6%` (`5`, `+2.68`) |
| `1.20` | `7.910` | `100.0%` (`0`, `+2.71`) | `100.0%` (`0`, `+2.85`) | `100.0%` (`0`, `+2.62`) | `100.0%` (`0`, `+2.69`) | `100.0%` (`0`, `+2.85`) |

   Notice that at **`CLmax = 0.90`** ($V_s = 9.134\text{ m/s}$), stall violations quadruple for `CurvFF_PID` (`26 -> 123`) and increase nearly `4x` for `L1_TECS` (`13 -> 51`), proving `1g` margin conclusions depend materially on experimental `CLmax` identification.

3. **Tail Incidence Re-Computation Using Control Effectiveness:**
   `paper_revised.tex` incorrectly assumed `1° incidence = 1° ruddervator` (`-4° -> -12.11°`). In fact, the ruddervator spans `35%–59%` local chord (`docs/UAV_REV8_SIMULATION.md`), and `reports/rev8/cg_tail.csv` (`tau_e = 0.667`, `ratio = 1.50° elev / 1° incidence`) or Glauert thin-flap effectiveness ($\tau_e \in [0.65, 0.78] \implies \text{ratio } 1.28\text{–}1.54^\circ$) shifts `-16.11°` cruise trim at `tau_e = 0.667` (`1.50:1`) to **`-13.11°` (`-2°`), `-10.11°` (`-4°`), `-7.11°` (`-6°`), and `-4.11°` (`-8°`)** (range at `tau_e=0.78` is `-10.98°` at `-4°` to `-5.85°` at `-8°`).

---

## Hardware & PC Telemetry (Logged During Active PPO Benchmark)
- **System:** `Infinix GL613`, Microsoft Windows 11 Home (`10.0.26300`), `15.65 GB` physical RAM (`~5.20 GB` free under 12-worker load), Power Plan: `Balanced` (AC plugged in, `99%` battery).
- **CPU:** `12th Gen Intel(R) Core(TM) i5-12450H` (`8` physical cores: `4 P + 4 E`, `12` logical processors).
  - Windows static nominal frequency counter (`\Processor Information(_Total)\Processor Frequency`): `1833 MHz` (`8×2000 + 4×1500 / 12` static average).
  - **Live Boost During Multi-Env PPO Training (`% Processor Performance`):** P-cores `0,0..0,7` boosted to **`193.8%–202.6%` (`3.88–4.05 GHz`)**; E-cores `0,8..0,11` ran at **`143.9%–150.8%` (`2.88–3.02 GHz` on 2000 CPPC scale)**; total utility `75.5%`.
  - **ACPI Thermals:** `44.9 °C` (`318 K`) & `27.9 °C` (`301 K`) — not thermally throttled.
- **Measured Stage 2 PPO Throughput (`n_steps=1024, batch_size=512, n_epochs=6`):**
  - `n_envs = 8`: **`3,667.3 steps/s`** (`2.23 s` per `8,192`-step update $\implies$ `3.10M` steps = `14.1 min`).
  - `n_envs = 12`: **`4,374.6 steps/s`** (`2.81 s` per `12,288`-step update $\implies$ `3.10M` steps = **`11.8 min`**). Adding periodic 11-scenario parallel validation checks (`every 20 updates = 245,760 steps`, `~10 s/eval`) yields **`~3,700–3,800 effective steps/s` (`~13.6 min` per `3.10M`-step run)**.

---

## Proposed Stage 2 Training Plan & Time Estimate (Awaiting Approval)

### Design Principles for Stage 2
1. **Common Base & Reference Budget:** Reference budget = **`3,096,576` steps (`252` updates at `n_envs=12, n_steps=1024, n_epochs=6`)** matching `PPO_s81_latest`, with validation checkpoints every `245,760` steps (`20` updates).
2. **Stated Plateau Criterion:** A run reaches plateau and may stop early after `>= 1,474,560` steps (`120` updates, `10x` longer than Phase 3's `12` updates) only if over `3` consecutive checkpoints (`737,280` steps) validation composite score changes by `< 1.0%`, CT RMS changes by `< 0.15 m`, and stall margin changes by `< 0.05 m/s`. Otherwise it trains the full `3,096,576` steps.
3. **Hyperparameters Fixed Ahead of Training (Zero Test-Seed Access):** `lr = 1e-4` -> `2e-5` linear schedule, `ent_coef = 2e-4`; for **Residual RL**, initialize `action_net.weight` at `0.25x` (`log_std = -1.2`, `std ≈ 0.30`, giving `~0.045–0.15` physical exploration) so gradients actually update the residual head!
4. **Memory Anti-Windup (`+Mem_AW`):** Freeze/back-calculate CT/Alt/IAS integrators during actuator saturation (`|u_raw| > 0.98`) or OEI persistence, plus leak (`0.995/step`).

### Run Matrix & Wall-Clock Projection (`~3,800` effective steps/s @ `n_envs=12`)

| Group | Variant Name | Base | Isolated Change | Seeds | Max Steps / Run | Proj. Time (Full 3.1M) | Proj. Time (w/ Plateau) |
|---|---|---|---|---:|---:|---:|---:|
| **Table A (Single-Change)** | `S0_Base` (`PPO_s81_latest`) | — | Reference checkpoint (`3.10M` calm/steady) | 1 | `0` | `0 min` | `0 min` |
| Single-Change | `S1_DR` | `S0` | **+ Flyable DR** (wind/gust/mass/thrust/OEI) | 1 | `3.10M` | `13.6 min` | `11 min` |
| Single-Change | `S2_Airfloor` | `S1_DR` | **+ Airspeed-floor (`1.15 Vs`)** only | 1 | `3.10M` | `13.6 min` | `11 min` |
| Single-Change | `S3_Mirror` | `S1_DR` | **+ Mirror equivariance** only (`coef=0.25`) | 1 | `3.10M` | `13.6 min` | `11 min` |
| Single-Change | `S4_MemRaw` | `S1_DR` | **+ 49-D Integrals & wind est** (no anti-windup) | 1 | `3.10M` | `14.5 min` | `12 min` |
| Single-Change | `S5_MemAW` | `S1_DR` | **+ 49-D Integrals + Anti-Windup** (leak & clamp) | 1 | `3.10M` | `14.5 min` | `12 min` |
| Single-Change | `S6_AsymCritic` | `S1_DR` | **+ Asymmetric Critic** (`vf` priv, `44-D` pi) | 1 | `3.10M` | `14.5 min` | `12 min` |
| Single-Change | `S7_Res015` | `L1_TECS` | **Residual PPO ($\alpha=0.15$)**, `std=0.30` | 1 | `3.10M` | `14.5 min` | `12 min` |
| Single-Change | `S8_Res030` | `L1_TECS` | **Residual PPO ($\alpha=0.30$)**, `std=0.30` | 1 | `3.10M` | `14.5 min` | `12 min` |
| **Table B (Cumulative)** | `C1_DR_Floor_Mirror` | `S1_DR` | DR + Airfloor + Mirror | 1 | `3.10M` | `13.6 min` | `11 min` |
| Cumulative | `C2_DR_Floor_MemAW_Mirror` | `S1_DR` | DR + Airfloor + Mem-AW + Mirror | 1 | `3.10M` | `14.5 min` | `12 min` |
| **Finalists (5-Seed)** | `F1_Standalone_FT` | Best Full-RL (`S*` or `C*`) | `5` independent seeds (`101..505`), fine-tuned | **5** | `3.10M` | `~70 min` | `~55 min` |
| Finalists (5-Seed) | `F2_Standalone_Scratch` | Random init | Same standalone config trained **from scratch** (S1–S7/DR) | **5** | `3.10M` | `~70 min` | `~65 min` |
| Finalists (5-Seed) | `F3_Residual_5Seed` | `L1_TECS` | Best residual $\alpha$ (`std=0.30`), `5` independent seeds | **5** | `3.10M` | `~72 min` | `~58 min` |
| **Stage 2 Subtotal** | **25 training runs (`10` ablations + `15` finalists)** | — | Logged learning curves every `245k` steps | — | **`~77.4M` max** | **`~5.8 hours`** | **`~4.7 hours`** |
| *Stage 3 Preview* | *New 200-seed suite (`60000..65199`) + XML/VSPAERO drag & `CLmax` sensitivity* | — | *Completely unseen seeds; paired CIs, McNemar, stall-free survival* | — | *Fixed eval* | *~4.2 hours* | *~4.2 hours* |

**Total Projected Wall-Clock Compute (Stage 2 + Stage 3):** **`~9.0–10.0 hours`** (`< 12 hours`, though individual Stage 2 is `~4.7–5.8 hours` and Stage 3 evaluation is `~4.2 hours`).
**Stage 1 Gate:** Stopping here cleanly as instructed. Please confirm approval to proceed with Stage 2 (full budget above, or advise any adjustments to ablations/seeds).
