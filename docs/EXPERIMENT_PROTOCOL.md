# Experiment Protocol

## 1. Research Question & Fixed Scope
- **Aircraft Model (`ADR-001`):** Bundled `jsbsim==1.3.3` Cessna 172P (`configs/aircraft/c172p.json`, 200 Hz simulation / 50 Hz control loop). All mass, CG, inertia, aerodynamic, propulsion, and first-order actuator parameters remain strictly fixed throughout all experiments.
- **Sensor Suite (`cots_esp32s3_v1`):** Specified in `configs/sensors/cots_esp32s3_suite.json` (`ICM-42688-P` IMU, `BMP390` barometer, `SDP33` differential airspeed, `MAX-M10S` 10 Hz ZOH GNSS, effective AHRS attitude drift).
- **Control Interface (`SCHEMA_VERSION = "1.0.0"`):** Direct normalized neural actor outputs `[aileron, elevator, rudder, throttle]` in `[-1, 1]^4` from 30-dimensional normalized observations clipped to `[-5, 5]` (`src/sim/schema.py`), with zero hidden PID loops or classical inner-loop overrides in the neural control path.

## 2. Dataset & Seed Splits (Strict Separation)
- **Training seeds:** Policy/optimizer seeds `42, 43, 44` (each generating randomized initial conditions, winds, gusts, and procedural paths during rollouts).
- **Validation seeds (gate checks & checkpoint selection):** `1001, 1002, 1003, 1004, 1005` (`5` episodes per stage).
- **Frozen held-out test suite (`configs/evaluation/frozen_test_suite.json`):** `2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008` (`8` episodes per stage x `8` stages = `64` episodes per evaluated controller). Neither training hyperparameters nor PID gains are ever tuned on the frozen test seeds.

## 3. Environmental Progression & Gust Gate
Curriculum stages (`configs/environment/stages.json`) enforce progressive environmental difficulty:
1. **Calm air (`S1_attitude`, `S2a_straight_calm`)** -> attitude stabilization and calm straight ground-track keeping.
2. **Bounded steady wind (`S2b_straight_wind`, `S3_level_flight`, `S4_combined_refs`, `<= 8.0 m/s`)** -> wind-corrected track keeping (explicit crabbing vs. heading separation) and altitude/airspeed regulation.
3. **Mandatory Gust Gate (`S2a` & `S2b`):** Discrete 1-cosine gusts (`S5_coordinated_turns`, `S6_geometric_paths`, `S7_waypoints`) remain programmatically locked in `CurriculumManager.can_enter_phase` until both `S2a_straight_calm` and `S2b_straight_wind` straight-track gates and calm-retention check pass.

## 4. Fair Baseline & Ablation Design
- **PID Baseline (`pid_c172p_v1`):** Classical cascaded PID baseline (`src/controllers/pid.py`) reading the exact same `SensorMeasurement` objects and actuator lag/rate limits as PPO, evaluated under identical `reward_version = "1.1.0"`.
- **Non-Curriculum Ablation (`direct_mix`):** Identical `2x64` Tanh PPO architecture, identical total step budget, identical `VecNormalize(norm_obs=False, norm_reward=True)`, trained uniformly across `S1..S7` from initialization without staged curriculum gating.
- **Quantization Parity (`A-012`):** Exported `INT16` and `INT8` `.espdl` actors (`target = "esp32s3"`, calibrated on closed-loop JSBSim flight states) evaluated in full closed-loop JSBSim on the frozen test suite alongside Float32 PPO and PID.
