# Research Scope, Boundaries & Limitations

## 1. Aircraft Model Boundary (`ADR-001`)
- All training, validation, closed-loop testing, and quantization evaluations use the bundled `jsbsim==1.3.3` **Cessna 172P (`c172p`)** flight dynamics model (~1,150 kg full-scale manned general-aviation aircraft), because candidate public UAV models (`Rascal 110` from ArduPilot/ThunderFly and `Skywalker X8`) fail JSBSim full longitudinal/lateral trim (`do_trim(1)`) or lack runnable propulsion/propeller files without unvalidated aerodynamics edits (`docs/AIRCRAFT_MODEL_AUDIT.md`).
- **Scope Discipline:** Claims apply strictly to the fixed-parameter JSBSim `c172p` dynamics and COTS sensor noise/lag model; zero-shot sim-to-real transfer to a small foam/composite sub-2 kg RC UAV is **not** claimed and requires future model retuning after primary verification.

## 2. Fixed Physical Dynamics & Environmental Bounds
- Mass, center-of-gravity, inertia tensor, aerodynamic derivatives, propeller curve, and first-order actuator time constants/rate limits remain **100% unrandomized** throughout the baseline and multi-seed studies, isolating environmental disturbances (bounded steady winds <= 8 m/s and 1-cosine gusts) and sensor noise from structural parameter variation.
- Stage `S8_takeoff` (ground-roll and liftoff) remains documented in the curriculum specification (`configs/environment/stages.json` scope notes) as a post-gate extension and is excluded from the primary airborne evaluation suite (`S1_attitude`–`S7_waypoints`).

## 3. Target Hardware Compilation Status
- The ESP-IDF C++ target firmware project (`embedded/esp_idf/`) embeds the exported schema normalization (`SCHEMA_VERSION = "1.0.0"`), HAL boundaries, and `.espdl` binary model linkage, while quantized execution parity and process-boundary timing are verified on the host via `esp_ppq.executor.TorchExecutor` over UDP SIL co-simulation (`A-012`/`A-013`).
- Because neither `idf.py` (Espressif ESP-IDF) nor an Xtensa-LX7 cross-compiler / Docker toolchain is installed on this host workstation (`docs/ESP32_BUILD_REPORT.md`), target ESP32-S3 binary flash footprint, SRAM arena peak, and on-chip Cycle/us latency were **not** executed and are not fabricated.

## 4. Training Compute & Skill-Retention Boundaries
- PPO policies are trained with a lightweight `2x64` Tanh MLP (`~6,300` parameters, deployable directly inside ESP32-S3 internal SRAM without PSRAM overhead) using `VecNormalize` **strictly on rewards (`norm_obs=False`)** so exported quantized actors operate directly on schema-normalized sensor vectors without hidden runtime statistics.
- Because on-policy PPO discards old rollouts between updates, catastrophic forgetting under naive sequential curriculum transitions is explicitly mitigated (and empirically compared against direct uniform-mix training) via explicit prior-stage task mixing rather than an off-policy replay buffer.
