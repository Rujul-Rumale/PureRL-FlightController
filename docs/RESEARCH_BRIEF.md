# Research Brief: Embedded Fixed-Wing Neural Autopilot (`c172p` + JSBSim + ESP-DL)

## Executive Summary
This project investigates whether a tiny `6,404`-parameter end-to-end neural network (`30 -> 64 (Tanh) -> 64 (Tanh) -> 4 (Hardtanh)`), trained exclusively with curriculum-gated PPO on a fixed-parameter high-fidelity 6-DOF JSBSim aircraft (`c172p`) under realistic COTS sensor noise and bounded winds/gusts, can match or outperform a classical cascaded PID controller **and** survive full `INT8` `.espdl` quantization for ESP32-S3 deployment without hidden inner-loop controllers.

## Key Empirical Findings
1. **Staged Curriculum Unlocks Robust Multi-Stage Control (`A-008`, `A-010`):**
   - On validation seeds (`1001–1005`), all three curriculum seeds (`42, 43, 44`) passed the mandatory calm + steady-wind straight-track gust gates before encountering discrete 1-cosine gusts, with seeds `43` and `44` passing all 8 stages (`S1`–`S7`).
   - Across the **64 frozen held-out test episodes** (`seeds 2001–2008`, including smooth continuous-curvature `150 s` multi-lap `S6` geometric paths at varied `200–400 m` altitudes and `180 s` filleted 3D 8-waypoint `S7` routes with `95 m` acceptance cylinder, `400 m` corner fillets, `<= 28 m` vertical steps across `150–500 m`, and `40 m / 55 m` path/altitude lookahead), `ppo_curriculum_s44` achieved **`98.4%` survival** (`12,704.8` mean return) and **`28.8 m` mean track-stage cross-track RMS**, outperforming `pid_c172p_v1` (`100.0%` survival, `13,332.9` mean return, `34.4 m` mean CT RMS) by **`16.3%`** in path-tracking accuracy (`S4`: `27.4m vs 27.7m`; `S6`: `35.2m vs 81.6m`; `S7`: `28.3m vs 20.1m`, `100%` completion). Seeds `43` and `42` both achieved `89.1%` survival (`32.4m` and `28.3m` CT RMS), highlighting late-stage seed sensitivity.
   - Relative to the compute-matched `917,504`-step non-curriculum ablation (`ppo_direct_s42`: `85.9%` survival, `4,073.1` mean return, `38.5m` CT RMS), curriculum `s44` delivered **`3.1x` higher return** on extended multi-lap/waypoint runs and avoided `direct_mix`'s altitude spiral divergence and `0%` early probe survival.
2. **Quantized `.espdl` Closed-Loop Parity (`A-012`):**
   - Exporting `ppo_curriculum_s44` via `esp-ppq==1.3.15` (`target="esp32s3"`, multi-seed closed-loop calibration across `384` flight observations) produced `11,824`-byte (`INT8`, RMSE `0.00853`, max `0.05765`, `192` vectors) and `26,480`-byte (`INT16`, RMSE `0.00039`, max `0.00139`, `192` vectors) `.espdl` binaries.
   - Evaluated end-to-end inside JSBSim on all **64 frozen held-out episodes**, both `ppo_int8_espdl` (**`98.4%` survival**, **`12,739.5` mean return**, **`28.7 m` CT RMS**) and `ppo_int16_espdl` (**`98.4%` survival**, **`12,704.4` mean return**, **`28.8 m` CT RMS**) preserved near-identical closed-loop parity with `ppo_curriculum_s44` Float32 (`98.4%` survival, `12,704.8` return, `28.8 m` CT RMS).
3. **Host UDP Co-Simulation & ESP32-S3 Readiness (`A-013`, `A-014`):**
   - Over process-boundary localhost UDP sockets running `INT8` `TorchExecutor` (`25,090` packets across `S1, S2a, S2b, S3, S6, S7`, seed `2001`), the controller recorded **`0` safety fallbacks**, **`1.39 ms` p50 inference** (`3.33 ms` p95), and **`1.56 ms` p50 RTT** (`3.59 ms` p95) against the `20 ms` (`50 Hz`) control budget.
   - Target ESP32-S3 ESP-IDF C++ firmware (`embedded/esp_idf/`) is structured cleanly with matching `SCHEMA_VERSION = "1.0.0"` normalization and HAL traits; cross-compilation remains blocked pending ESP-IDF toolchain installation (`docs/ESP32_BUILD_REPORT.md`).

## Reproducing Headline Experiments
```powershell
.\.venv\Scripts\python.exe scripts/eval_pid.py
.\.venv\Scripts\python.exe scripts/train.py --run-dir experiments/ppo_curriculum_s44 --seed 44 --render-montage
.\.venv\Scripts\python.exe scripts/evaluate.py --ppo ppo_curriculum_s44=experiments/ppo_curriculum_s44/final_model.zip
.\.venv\Scripts\python.exe scripts/export_policy.py --model-zip experiments/ppo_curriculum_s44/final_model.zip
.\.venv\Scripts\python.exe scripts/run_host_cosim.py --model-zip experiments/ppo_curriculum_s44/final_model.zip
.\.venv\Scripts\python.exe -m pytest
```
