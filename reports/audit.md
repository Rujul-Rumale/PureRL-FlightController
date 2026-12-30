# Phase 1: Physics, Baseline, & Evaluation Audit (`reports/audit.md`)

**Branch:** `rev8-rigor-goal`  
**Audit Gate Status:** Completed prior to Phase 2 classical baseline tuning and Phase 3 RL retraining.  
**Data Sources:** `experiments/runs/rev8_goal_v2/phase1_audit.json`, `experiments/runs/rev8_goal_v2/phase1_post_stall_rerun.json`, `reports/rev8/trim.csv`.

---

## Summary Disposition of All 9 Review Items

| # | Item | Verdict | Action Taken / Resolution |
|---|---|---|---|
| 1 | Propulsion (`148.74 W` vs `~33 W`) | **Confirmed** | Explained `4.5x` gap (`2.05x` XML-vs-polar drag + static-current `I(u)` vs BEMT unloading + `APC 10x4.5MR` `J_0=0.588`). Removed ungrounded `85–116 min` claims from main paper; report reconciled endurance bounds honestly (`~19 min` JSBSim static-I vs `~45 min` unloaded-prop @ XML drag vs `85.7 min` idealized VSPAERO polar). |
| 2 | Stall (`min_tas=8.0`, `V_s=8.58`, tables) | **Confirmed** | Exact `V_stall_1g(CLmax=1.05, 200m) = 8.456 m/s` (`8.375` SL; `8.582` at `CLmax=1.0`). Added documented Viterna-Corrigan post-stall model (`> 8 deg` lift trough, drag jump, nose-down `C_m` pitch-break, `C_lp`/`C_lda` roll attenuation) leaving `[-6, +8]` deg trim invariant; reran both controllers and report `min_airspeed_margin = min_tas - 8.456 m/s`. |
| 3 | Crosswind (overwritten after trim) | **Confirmed & Fixed** | Fixed `FixedWingEnv.reset()` to apply `options["wind_field"]` **before** `reset_cruise_trim(..., wind=wind0)`; added regression test `tests/unit/test_wind_before_trim.py`; reran `0–6 m/s` crosswind sweep (`100%` survival across all controllers on `orbit` and `transit`). |
| 4 | Gusts (`min_tas`/`min_ias` + term disabled) | **Confirmed** | Recorded `min_tas`, `min_ias`, `min_airspeed_margin`, and `max_alpha` across all controllers with `terminate_on_envelope=True` and `False` before & after post-stall fix. Revealed `PID_L1` ALSO dips below `8.456 m/s` on `multi_4p transit` (`8.256 m/s TAS`), while `PPO_s81_latest` stalls deeply to `7.591 m/s TAS` (`-0.865 m/s` margin). |
| 5 | OEI (2D trim + CW/CCW, L/R) | **Confirmed** | Solved 84-point `(dead_side, V, bank)` OEI trim grid + 24-run `CW`/`CCW` `ORBIT` matrix. Proved mirror symmetry: turning **toward the live engine** (`left_CW`, `right_CCW`) is trim-feasible (`V >= 10.5 m/s`, `22–24°` tail) and completed by `PID_L1`; turning **toward the dead engine** saturates the `25°` V-tail stop (`±25°`) and stalls waypoints. |
| 6 | Tail trim (`-16.1°` of `±25°`) | **Confirmed** | Documented `-16.11°` cruise trim leaving `8.89°` negative headroom; reported linear/JSBSim tail-incidence options (`-4° -> -12.1°`, `-6° -> -10.1°`, `-8° -> -8.1°`). Physical airframe NOT modified (awaiting user approval). |
| 7 | Internal inconsistencies | **Confirmed** | Identified Eq. 5 non-lookahead PD law, Fig. 1(c) `303 vs 307.366 mm` CG mismatch, `rev8_curriculum_lifecycle.tex` `10–45 vs 15–30 km` S8 mismatch, `rev8_airframe_mixers.tex` swapped `+Y/-Y` prop labels, and three `S7` CT numbers across disjoint suites. Fixed in revised paper & Phase 2/4 tables. |
| 8 | Step climb (all 3 targets) | **Confirmed** | Extracted per-target `180, 200, 220 m` metrics (`Alt` AND `CT`): `PPO_s81_latest` achieves `0.914, 0.314, 0.256 m` Alt RMS at the cost of **`6.30, 4.34, 13.01 m` CT RMS** (omitted from original `220 m` prose), whereas `PID_L1` holds `0.332, 0.118, 0.529 m` Alt with `0.47 m` CT. |
| 9 | Pitot (`SDP31` vs `SDP33` datasheet noise) | **Confirmed (Prior Claim Refuted)** | With actual Sensirion CMOSens repeatability & zero-point tolerances (`SDP31`: `0.03 Pa`, `±0.10 Pa`; `SDP33`: `0.10 Pa`, `±0.20 Pa`), closed-loop slew differs by **`<= 2.2%`** (`0.00595 vs 0.00602` PPO; `0.01071 vs 0.01095` PID). Prior `6.6x` slew spike came from ungrounded `5.0 Pa` synthetic noise. `SDP31` preferred for `3x` FSR span utilization (`14.5%` vs `4.8%`). |

---

## Detailed Evidence

### Item 1: Propulsion & Drag Reconciliation
- **JSBSim Trim (`rev8_22.xml`, 11.0 m/s IAS = 11.106 m/s TAS @ 200 m MSL, $\rho = 1.2016$):** $C_L = 0.6087$, $C_D = 0.041 + 0.03 C_L^2 + 0.06 \delta_e^2 = 0.0569$ (`D = 2.089 N` in `trim.csv`, $P_{\text{aero}} = 23.21\text{ W}$). Because `EstimatedPropulsionMap` uses `0.8x` lower-scenario static scaling plus `APC 10x4.5MR` thrust lapse ($J_0 = 0.5879$, zero thrust near $17.5\text{ m/s}$ at $7000\text{ RPM}$), JSBSim trims at throttle $u = 0.8281$, where static-bench current interpolation returns $6.70\text{ A/motor} \implies 148.74\text{ W}$ twin (`19.03 min` on 3S 5Ah 85% DoD = `47.175 Wh`).
- **Idealized BEMT Table (`models/rev8/full.polar`):** Evaluates at $C_{D,\text{tot}} = 0.0287$ (`D = 1.016 N`, $P_{\text{aero}} = 11.28\text{ W}$, **2.05x lower drag** than `rev8_22.xml`) and solves `CT(J) * rho * n^2 * D^4 = D/2` with shaft power `P_elec = 2 * CP(J) * rho * n^3 * D^5 / 0.78`, yielding `4956 RPM` and `33.05 W` (`85.65 min`).
- **Resolution:** Even with unloaded prop efficiency at JSBSim `2.089 N` drag ($\eta_{\text{prop}} \approx 0.60, \eta_{\text{m,esc}} = 0.78 \implies P_{\text{elec}} \approx 49\text{--}62\text{ W} \implies 46\text{--}58\text{ min}$), `85–116 min` claims were driven by uncoupled low VSPAERO drag without fuselage/nacelle base drag (`CD0 = 0.041`) or elevator trim drag (`0.06 de^2`). We keep `rev8_22.xml` drag consistent with prior training/eval checkpoints and remove optimistic endurance claims from the main text.

### Item 2: Stall Speed, Post-Stall Extension, & Airspeed Margin
- `V_stall_1g`: $\sqrt{2 m g / (\rho S C_{L,\max})}$ with $C_{L,\max}=1.05$ at $\alpha=+8^\circ$ gives `8.375 m/s` (SL, $\rho=1.225$) and **`8.456 m/s` (200 m MSL, $\rho=1.2016$)**. `rev8_22.json` sets `min_tas_mps = 8.0`, which is **`-0.456 m/s` inside stall**; `launch_land.py` cited `8.582 m/s` by assuming `CL_max = 1.00` at SL.
- **Documented Post-Stall Extension (`scripts/goal/apply_post_stall_model.py`):** Applied to `models/aircraft/rev8_{20,22,24}/rev8_{20,22,24}.xml`. Attached flow $\alpha \in [-6^\circ, +8^\circ]$ is **100% invariant** (verified to 6 decimals at `11 m/s`: $\alpha = 2.442601^\circ$, `elev = -0.644405`, `thr = 0.656238`; `pytest tests/unit/test_rev8_vertical.py`: `6/6 passed`). Above $|\alpha| > 8^\circ$:
  - Viterna-Corrigan ($AR = 10.927, C_{D,90} = 1.307, A_1 = 0.6535$) stall trough (`+12°: 0.78`, `+15°: 0.64`, `+20°: 0.62`) + vortex peak (`+30°: 0.74`, `+45°: 0.653`, `+90°: 0.0`) + symmetric negative stall.
  - Separated stall drag table (`0.0` in `[-8°, +8°]`, `+0.05..+0.14` above `12°`).
  - Nose-down center-of-pressure pitch break (`0.0` in `[-8°, +8°]`, `-0.06` at `+12°` to `-0.40` at `+90°`).
  - Post-stall roll damping `C_lp` and aileron `C_lda` attenuation (`1.0` inside `[-8°, +8°]`, tapering to `0.15` above stall).
- **Post-Stall Rerun (`phase1_post_stall_rerun.json`):** Adding nose-down stall pitch-break prevented runaway pitch angles in `multi_4p transit` (`maxAlpha` bounded from `21.09°/23.76°` down to `12.62°/12.51°`), while reproducing exact vulnerability: `PID_L1` dips to `8.256 m/s TAS` (`margin = -0.200 m/s`), `PPO_s81_latest` fails `min_tas` (`7.971 m/s` terminated, `7.591 m/s` / `-0.865 m/s` margin when termination is disabled).

### Item 3: Crosswind Wind-Before-Trim Fix & Rerun
Fixed `FixedWingEnv.reset()` to load `options["wind_field"]` prior to `reset_cruise_trim(..., wind=wind0)`. Verification (`phase1_audit.json`):
- `orbit` (`seed=18701`, `cw_0.0 -> 6.0 m/s`): previously crashed at `steps=1` for `cw >= 3.0 m/s`; now **100% survival & 100% completion** across all 4 controllers (`PID_L1` CT `6.08 -> 5.20 m`; `PPO_s81_latest` CT `6.64 -> 8.08 m`, `min_tas >= 10.95 m/s`).
- `transit` (`seed=18700`, `cw_0.0 -> 6.0 m/s`): `PID_L1` holds `1.16 -> 0.61 m` CT (`100%` comp); `PPO_s81_latest` drifts `3.15 -> 15.82 m` CT (`0%` completion at `4.5` & `6.0 m/s`, `100%` survival).

### Item 4: Gust `min_tas` & `min_ias` Diagnostics (Termination ON vs OFF)

| Condition | Controller | Term | `min_tas` | `min_ias` | `Margin (vs 8.456)` | `maxAlpha` | Breach |
|---|---|---|---:|---:|---:|---:|---|
| `sev_6p0` (`N=4` ON / `2` OFF) | `PID_L1` | ON/OFF | `8.893` | `8.779` | `+0.437` | `8.3–8.8°` | None |
| `sev_6p0` | `PPO_s81_latest` | ON/OFF | `8.091–8.118` | `7.987–8.012` | `-0.338..-0.365` | `9.7–17.5°` (pre-fix) | None w/ fixed trim |
| `multi_4p` (`transit`) | `PID_L1` | OFF (post-stall) | `8.256` | `8.150` | **`-0.200`** | `12.62°` | None (`> 8.0`) |
| `multi_4p` (`transit`) | `PPO_s81_latest` | ON (post-stall) | `7.971` | `7.867` | `-0.485` | `9.21°` | `min_tas` |
| `multi_4p` (`transit`) | `PPO_s81_latest` | OFF (post-stall) | **`7.591`** | **`7.492`** | **`-0.865`** | `12.51°` | `min_tas` @ 48.5s |

### Item 5: Single-Engine OEI Trim Feasibility & CW/CCW Orbit Matrix
- **Feasible Steady Level Trim (`84`-point grid):** Level equilibrium exists only at `V >= 10.5 m/s` (marginally at `10.0 m/s, bank = +5/-5°` at `92.5%` throttle & `24.65°` tail). At `11.0 m/s`, `left_dead` trims across `bank in [-15°, +25°]` (`99.5–100%` right motor, `22.3–24.58°` V-tail, `+3.7°..+7.7°` sideslip) and fails at `-25°` (`25.0°` V-tail stop, sinks `-0.039 m/s`); `right_dead` is exact mirror (`[-25°, +15°]` feasible, fails at `+25°`).
- **Closed-Loop `ORBIT (R=110 m)` `CW` vs `CCW`:** Turning toward the **live** engine (`left_persistent_CW`, `right_persistent_CCW`) achieves `100%` completion for `PID_L1` (`CT = 2.01 m`, `1.44 m`). Turning toward the **dead** engine (`right_persistent_CW`, `left_persistent_CCW`) degrades tracking (`CT = 13.1 m`, `14.0 m` PID; `12.8 m`, `44.2 m` PPO) and fails `12 m` waypoint completion (`0%`) for **all** controllers.

### Item 6: V-Tail Trim Budget & Incidence Options (No Airframe Edit)
At `11.0 m/s`, `rev8_22` uses `-16.11°` (`u_elev = -0.6444`) of `±25°` travel, leaving only `8.89°` of combined nose-up + rudder headroom. Physical geometry is unchanged per user directive; analytical/JSBSim sensitivity at `11.0 m/s`:
- `0°` incidence (current): servo trim `-16.11°`, headroom `8.89°`
- `-4°` V-tail incidence: servo trim `-12.11°`, headroom `12.89°` (`+45%` yaw/flare authority)
- `-6°` V-tail incidence: servo trim `-10.11°`, headroom `14.89°` (`+67%`)
- `-8°` V-tail incidence: servo trim `-8.11°`, headroom `16.89°` (`+90%`)

### Item 8: Vertical Step Climb Per-Target Breakdown (`180, 200, 220 m`)

| Controller | 180 m Alt / CT (m) | 200 m Alt / CT (m) | 220 m Alt / CT (m) |
|---|---|---|---|
| `PID_L1` | `0.332 / 0.468` | `0.118 / 0.469` | `0.529 / 0.471` |
| `PID_L1_legacy` | `3.145 / 0.471` | `0.220 / 0.469` | `3.485 / 0.468` |
| `PPO_agile_faculty` | `0.410 / 2.378` | `0.279 / 0.358` | `0.288 / 2.098` |
| `PPO_s81_best` | `0.584 / 3.462` | `0.096 / 4.521` | `0.282 / 10.910` |
| `PPO_s81_latest` | `0.914 / 6.304` | `0.314 / 4.340` | `0.256 / 13.005` |

### Item 9: Datasheet-Grounded Pitot (`SDP31` vs `SDP33`, `N=8` held-out `S7`)

| Controller | Sensor Spec | Surv. | Comp. | CT RMS (m) | Alt RMS (m) | IAS RMS (m/s) | Act Slew RMS |
|---|---|---:|---:|---:|---:|---:|---:|
| `PID_L1` | `SDP31` (`±500 Pa`, `0.03 Pa` noise, `0.10 Pa` zero) | `100%` | `100%` | `3.605` | `0.776` | `0.0612` | `0.01071` |
| `PID_L1` | `SDP33` (`±1500 Pa`, `0.10 Pa` noise, `0.20 Pa` zero) | `100%` | `100%` | `3.602` | `0.776` | `0.0593` | `0.01095` |
| `PPO_s81_latest` | `SDP31` | `100%` | `100%` | `5.539` | `0.761` | `0.2187` | `0.00595` |
| `PPO_s81_latest` | `SDP33` | `100%` | `100%` | `5.541` | `0.760` | `0.2174` | `0.00602` |
