# MDP, Curriculum, and Reward Formulation (`A-006`)

**Status:** Implemented and validated (`check_env` passing across `S1`–`S7`)  
**Configs:** [configs/environment/stages.json](../configs/environment/stages.json), [configs/reward/default_reward.json](../configs/reward/default_reward.json)  
**Modules:** [src/envs/fixed_wing_env.py](../src/envs/fixed_wing_env.py), [src/envs/tasks.py](../src/envs/tasks.py), [src/envs/rewards.py](../src/envs/rewards.py), [src/envs/wind.py](../src/envs/wind.py)

---

## 1. Environment & Timing

- **Action Space:** `Box(-1.0, 1.0, shape=(4,), dtype=float32)` (`[aileron, elevator, rudder, throttle]`).
- **Observation Space:** `Box(-5.0, 5.0, shape=(30,), dtype=float32)` per `SCHEMA_VERSION = "1.0.0"`.
- **Control Timestep:** `50 Hz` (`dt_ctrl = 0.020 s`), advancing JSBSim `4` substeps at `200 Hz` (`dt_sim = 0.005 s`).
- **Termination vs. Truncation:**
  - `terminated = True`: Any flight-envelope violation (`min_agl`, `max_agl`, `max_roll`, `max_pitch`, `min_tas`, `max_tas`, `max_rate`, `non_finite_state`) OR waypoint route completion (`S7`).
  - `truncated = True`: Episode horizon reached (`30 s` for `S1`, `60 s` for `S2`–`S5`, `90 s` for `S6`, `120 s` for `S7`).

---

## 2. Decomposed Reward Terms (`default_reward.json`, v1.0.0)

Each term is logged individually in `info["reward_components"]`:
- `att_tracking` (`S1` only): $-w_{\text{att}} \left[(\Delta\phi / 0.35)^2 + (\Delta\theta / 0.20)^2\right]$
- `rate_damping` (all stages): $-w_{\text{rate}} (p^2+q^2+r^2) / 0.80^2$
- `cross_track`, `track_direction`, `along_track_progress` (`S2`–`S7`): penalizes cross-track error $e_{\text{ct}}$ and ground-track error $e_\chi$, plus bounded along-track progress $\Delta s \in [-1, 1]\text{ m/step}$
- `alt_tracking`, `vspeed_damping` (`S3`–`S7` only — disabled in `S1`/`S2`): $-w_{\text{alt}}(\Delta h / 25)^2 - w_{\text{vs}}(\dot{h}/3)^2$
- `ias_tracking` (all stages): $-w_{\text{ias}}(\Delta V_{\text{IAS}} / 5)^2$
- `sideslip_damping` (all stages): $-w_\beta (\beta / 0.15)^2$
- `ctrl_effort` & `ctrl_slew` (all stages): quadratic command magnitude & step-to-step difference
- `waypoint_bonus` (`S7`): $+5.0$ per waypoint accepted, $+20.0$ on route completion
- `envelope_penalty`: $-25.0$ on envelope violation termination
