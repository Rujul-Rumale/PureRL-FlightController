# Curriculum-Gated Direct Neural Flight Control and INT8 ESP-DL Verification on Fixed-Wing 6-DOF Dynamics

## Abstract
We present a reproducible, software-first research pipeline training a compact `6,404`-parameter multilayer perceptron (`30 -> 64 -> 64 -> 4`) for end-to-end fixed-wing attitude, path-keeping, and waypoint navigation directly on actuator commands (`aileron, elevator, rudder, throttle`), without inner-loop classical stabilization. Trained via Proximal Policy Optimization (PPO) inside a `200 Hz` JSBSim `c172p` flight dynamics model (`50 Hz` control) with datasheet-grounded COTS sensor noise/lags (`ICM-42688-P`, `BMP390`, `SDP33`, `MAX-M10S`), our staged curriculum enforces a mandatory calm and steady-wind straight-track gate before unlocking discrete `1-cosine` gusts (`<= 6 m/s`). Across `64` frozen held-out test episodes (`seeds 2001–2008`, including smooth continuous-curvature `150 s` multi-lap geometric paths across `200–400 m` altitudes and `180 s` filleted 3D 8-waypoint routes spanning `150–500 m` with `<= 28 m` per-leg vertical steps and `40 m / 55 m` lookahead), our best validation-selected policy (`ppo_curriculum_s44`) reduces track-stage cross-track RMS error by `16.3%` vs. cascaded PID (`28.8 m` vs. `34.4 m`) at `98.4%` vs. `100.0%` survival. Exporting the deterministic actor via `esp-ppq` to `INT8` (`11,824 bytes`, tensor RMSE `0.00853`) and `INT16` (`26,480 bytes`, tensor RMSE `0.00039`) `.espdl` formats preserves **`98.4%` closed-loop survival** (`28.7 m` CT RMS and `12,739.5` return at `INT8`; `28.8 m` CT RMS and `12,704.4` return at `INT16`), and process-boundary UDP co-simulation completes `25,090` steps with `0` failsafe fallbacks.

## 1. Introduction & Related Work Boundary
Direct neural flight control on full 6-DOF fixed-wing airframes remains rare relative to quadrotors, and prior embedded deployments typically either retain classical inner-loop attitude controllers or omit closed-loop post-quantization flight evaluation ([LITERATURE_REVIEW.md](../../docs/LITERATURE_REVIEW.md)). Rather than claiming universal cross-airframe transfer, this study deliberately isolates sensor noise, environmental wind/gusts, curriculum progression, and fixed-point `.espdl` quantization on a single unrandomized reference airframe (`jsbsim==1.3.3` `c172p`, per `ADR-001` in [DECISIONS.md](../../docs/DECISIONS.md)).

## 2. Simulator, Sensor Suite & Curriculum Design
- **Flight Dynamics & Actuators:** `200 Hz` JSBSim FDM stepped at `50 Hz` (`dt = 0.02 s`) with first-order lag (`tau = 0.04 s` surfaces, `0.10 s` throttle), `1-step` transport delay, and physical rate limits ([TRIM_AND_SIGN_VALIDATION.md](../../docs/TRIM_AND_SIGN_VALIDATION.md)).
- **Observation & Action Schema (`SCHEMA_VERSION = "1.0.0"`):** `30` normalized observations clipped to `[-5, 5]` cleanly separate ground-track error (`sin/cos trk_err`) from aircraft heading error (`sin/cos hdg_err`) and prior normalized actuators ([INTERFACE_SCHEMA.md](../../docs/INTERFACE_SCHEMA.md)).
- **Reward Shaping (`v1.2.0`):** Combines an `alive_bonus = +4.0` (eliminating early termination/suicide exploits observed during initial training diagnostics), pseudo-Huber cross-track and altitude errors (preventing gradient plateaus beyond `60 m` lateral offsets), along-track segment advancement (`S6`), and `PPO` horizon `gamma = 0.997` (`tau ~ 6.7 s`) with reward-only `VecNormalize(norm_obs=False, norm_reward=True)` ([MDP_AND_REWARD.md](../../docs/MDP_AND_REWARD.md)).

## 3. Experimental Results

![Curriculum Training Progression](../../reports/figures/fig1_curriculum_learning.png)

![Frozen Held-Out Comparison](../../reports/figures/fig2_frozen_comparison.png)

![Quantization Parity](../../reports/figures/fig3_quantization_parity.png)

![3D Multi-Agent Flight Passes](../../reports/figures/showcase_passes_3d.png)

Full numerical tables generated strictly from saved JSON manifests reside in [results_tables.md](../tables/results_tables.md).

### 3.1 Multi-Seed Generalization & Honest Negative Results
- **`ppo_curriculum_s44`** (`720,896` steps) and **`ppo_curriculum_s43`** (`917,504` steps) passed all 8 validation gates and achieved **`98.4%`** (`12,704.8` return, `28.8 m` CT RMS) and **`89.1%`** (`9,270.0` return, `32.4 m` CT RMS) held-out test survival across `64` extended frozen episodes.
- **`ppo_curriculum_s42`** (`917,504` steps) achieved `89.1%` frozen survival (`7,705.4` return, `28.3 m` CT RMS on surviving trajectories), demonstrating late-stage seed sensitivity in compact `6,404`-parameter networks.
- **`ppo_direct_s42`** (`917,504`-step uniform mix ablation) exhibited early `0%` probe survival through `131k` steps, failed to maintain altitude on multi-lap geometric circuits, and dropped to **`4,073.1` mean return** (`85.9%` survival, over `3.1x` lower return than `s44`).

### 3.2 Closed-Loop Quantization & Host Co-Simulation
- On the 64-episode frozen test suite (`seeds 2001–2008`), `ppo_int16_espdl` (`26,480` bytes) and `ppo_int8_espdl` (`11,824` bytes) both preserved **`98.4%` closed-loop survival** (`28.8 m` CT RMS / `12,704.4` return at `INT16`; **`28.7 m` CT RMS / `12,739.5` return at `INT8`** vs. `28.8 m` Float32 and `34.4 m` PID).
- Separate-process UDP SIL execution (`scripts/run_host_cosim.py`, `25,090` packets) verified `0` protocol errors/fallbacks and `1.56 ms` median RTT (`3.59 ms` p95).

## 4. Limitations & Open Hardware Verification
As detailed in [LIMITATIONS.md](../../docs/LIMITATIONS.md) and [ESP32_BUILD_REPORT.md](../../docs/ESP32_BUILD_REPORT.md), results are scoped to the fixed `c172p` airframe (`S1`–`S7`), takeoff (`S8`) remains deferred, and on-chip ESP32-S3 compilation awaits a host with Espressif ESP-IDF v5.3+ installed.
