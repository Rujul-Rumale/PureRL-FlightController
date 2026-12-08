# Trim and Control-Surface Sign Validation (`A-004`)

**Status:** Passed (`c172p` validated across 18 cruise operating points and 4 control channels)  
**Aircraft Config:** [configs/aircraft/c172p.json](../configs/aircraft/c172p.json)  
**Adapter:** [src/sim/jsbsim_adapter.py](../src/sim/jsbsim_adapter.py)  
**Actuator Model:** [src/sim/actuators.py](../src/sim/actuators.py)  
**Tests:** [tests/integration/test_jsbsim_adapter.py](../tests/integration/test_jsbsim_adapter.py), [tests/unit/test_actuators.py](../tests/unit/test_actuators.py)

---

## 1. Phase 1 Interface & Actuator Conventions

- **Simulation & control rates:** JSBSim runs at `200 Hz` (`dt = 0.005 s`); the controller/policy interface runs at `50 Hz` (`dt_ctrl = 0.020 s`, exactly `4` FDM substeps per control step).
- **Simulator-independent SI boundary (`SimState`):** All positions (`m`), velocities (`m/s`), attitudes (`rad`), angular rates (`rad/s`), and thrust (`N`) are converted at the JSBSim adapter boundary.
- **Explicit 4-channel actuator model (`ActuatorBank`):** All normalized commands in `[-1.0, 1.0]` pass through clipping $\rightarrow$ integer delay queue (`1` control step = `20 ms`) $\rightarrow$ first-order servo lag ($\tau = 0.04\text{ s}$ surfaces, $\tau = 0.10\text{ s}$ throttle) $\rightarrow$ rate limit (`4.0/s` surfaces, `2.0/s` normalized throttle). Policy actions cannot bypass `ActuatorBank`.
- **Trim-tab consolidation:** On `reset_cruise_trim()`, JSBSim's `do_trim(1)` outputs (including `fcs/pitch-trim-cmd-norm`) are consolidated into `fcs/elevator-cmd-norm` (and `roll-trim`/`yaw-trim` into `aileron`/`rudder`), and trim-tab properties are zeroed so the controller holds full explicit authority over surface commands.
- **Airmass-consistent steady wind:** When `WindVector` is provided at reset, `reset_cruise_trim()` sets both `ic/vw-mag-fps` + `ic/vw-dir-deg` and shifts `ic/vn-fps`, `ic/ve-fps`, `ic/vd-fps` by the wind vector so episodes start in airmass equilibrium ($\beta \approx 0^\circ$) rather than an unphysical $t=0$ sideslip transient.

---

## 2. Trim Envelope Sweep (`c172p`, $\gamma = 0^\circ$, 5.0 s Open-Loop Hold)

Validated across 18 cruise operating points:

| Alt (`ft`) | $V_{\text{IAS}}$ (`kts`) | $\alpha_{\text{trim}}$ (`deg`) | `ail` | `elev` | `rud` | `thr` (`[-1,1]`) | 5s $\Delta\phi$ (`deg`) | 5s $\Delta\theta$ (`deg`) | 5s $\Delta V_{\text{IAS}}$ (`m/s`) | 5s $\Delta h$ (`m`) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 70 | 4.35 | +0.0608 | -0.0404 | -0.0177 | +0.1970 | -0.0002 | +0.0010 | -0.0006 | +0.002 |
| 1000 | 75 | 3.37 | +0.0523 | +0.0032 | -0.0134 | +0.1895 | -0.0001 | +0.0014 | -0.0007 | +0.003 |
| 1000 | 80 | 2.55 | +0.0465 | +0.0516 | -0.0102 | +0.2161 | -0.0001 | +0.0018 | -0.0009 | +0.004 |
| 1000 | 85 | 1.87 | +0.0420 | +0.0934 | -0.0079 | +0.2531 | -0.0001 | +0.0022 | -0.0012 | +0.005 |
| 1000 | 90 | 1.30 | +0.0384 | +0.1293 | -0.0061 | +0.2971 | -0.0001 | +0.0018 | -0.0008 | +0.004 |
| 1000 | 95 | 0.81 | +0.0355 | +0.1601 | -0.0048 | +0.3434 | -0.0001 | +0.0019 | -0.0009 | +0.005 |
| 2000 | 70 | 4.35 | +0.0608 | -0.0404 | -0.0177 | +0.2103 | -0.0002 | +0.0010 | -0.0006 | +0.002 |
| 2000 | 75 | 3.37 | +0.0523 | +0.0032 | -0.0134 | +0.2028 | -0.0001 | +0.0015 | -0.0007 | +0.003 |
| 2000 | 80 | 2.55 | +0.0465 | +0.0516 | -0.0102 | +0.2292 | -0.0001 | +0.0019 | -0.0009 | +0.004 |
| **2000** | **85** | **1.87** | **+0.0420** | **+0.0934** | **-0.0079** | **+0.2660** | **-0.0001** | **+0.0023** | **-0.0012** | **+0.005** |
| 2000 | 90 | 1.30 | +0.0384 | +0.1293 | -0.0061 | +0.3097 | -0.0001 | +0.0018 | -0.0008 | +0.004 |
| 2000 | 95 | 0.81 | +0.0355 | +0.1601 | -0.0048 | +0.3556 | -0.0001 | +0.0020 | -0.0009 | +0.005 |
| 4000 | 70 | 4.35 | +0.0608 | -0.0404 | -0.0177 | +0.2497 | -0.0002 | +0.0011 | -0.0006 | +0.002 |
| 4000 | 75 | 3.37 | +0.0523 | +0.0032 | -0.0134 | +0.2420 | -0.0001 | +0.0015 | -0.0007 | +0.003 |
| 4000 | 80 | 2.55 | +0.0465 | +0.0516 | -0.0102 | +0.2679 | -0.0001 | +0.0019 | -0.0009 | +0.004 |
| 4000 | 85 | 1.87 | +0.0420 | +0.0933 | -0.0079 | +0.3040 | -0.0001 | +0.0024 | -0.0012 | +0.006 |
| 4000 | 90 | 1.30 | +0.0384 | +0.1293 | -0.0061 | +0.3470 | -0.0001 | +0.0019 | -0.0008 | +0.005 |
| 4000 | 95 | 0.81 | +0.0355 | +0.1600 | -0.0048 | +0.3922 | -0.0001 | +0.0021 | -0.0009 | +0.005 |

---

## 3. Control-Surface Sign Validation (`h=2000 ft, vc=85 kts`, `+0.3` Step for `0.5 s`)

| Channel (`+0.3` norm step) | Primary Response | Observed Value | Aerospace Sign Convention | Status |
|---|---|---|---|---|
| `aileron` | Roll rate $p$ | `+0.2690 rad/s` | Positive aileron $\rightarrow$ right wing down ($+p$) | **Pass** |
| `elevator` | Pitch rate $q$ | `-0.2464 rad/s` | Positive elevator (TE down) $\rightarrow$ nose down ($-q$) | **Pass** |
| `rudder` | Yaw rate $r$ | `-0.0905 rad/s` | Positive rudder (TE left) $\rightarrow$ nose left ($-r$) | **Pass** |
| `throttle` | Thrust $\Delta T$ / $\Delta V_{\text{IAS}}$ | `+62.61 N` / `+0.010 m/s` | Positive throttle $\rightarrow$ increased thrust & airspeed | **Pass** |

---

## 4. Determinism & Smoke Test Evidence

- Determinism check (`test_deterministic_reset_repeatability`): `determinism_max_diff = 0.0` across repeated cruise resets over 250 steps (5.0 s).
- `pytest` (`tests/unit/test_actuators.py`, `tests/integration/test_jsbsim_adapter.py`, plus Phase 0 tests): **15 passed**.
