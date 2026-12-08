# ESP32-S3 Firmware Target & Build Report (`A-014`)

## 1. Host Toolchain Availability Check
Executed on Windows host (`2026-12-03`):
```text
idf.py : NOT FOUND
gcc : NOT FOUND
g++ : NOT FOUND
cmake : NOT FOUND
docker : NOT FOUND
xtensa-esp32s3-elf-gcc : NOT FOUND
```
**Build Execution Status:** Cross-compilation of `embedded/esp_idf/` (`idf.py set-target esp32s3 && idf.py build`) is **BLOCKED by missing target toolchain** on this host workstation. Target ELF/flash memory map and on-chip ESP32-S3 Cycle/us execution latency were **not** executed and are **not** estimated or fabricated.

## 2. Firmware Project Structure (`embedded/esp_idf/`)
The complete ESP-IDF C++17 target skeleton and shared protocol contracts have been authored for direct build on any machine with Espressif ESP-IDF v5.3+:
- `embedded/esp_idf/CMakeLists.txt` — Top-level ESP-IDF CMake project (`neural_fixedwing_autopilot`).
- `embedded/esp_idf/main/idf_component.yml` — Espressif Component Manager dependency (`espressif/esp-dl >= 3.0.0`, `idf >= 5.3.0`).
- `embedded/esp_idf/main/CMakeLists.txt` — Registers `main.cpp` with `esp_timer`, `driver`, and `.espdl` flash rodata linkage (`autopilot_actor_int8.espdl`).
- `embedded/esp_idf/main/sensor_hal.hpp` — `RawSensorFrame`, `GuidanceRef`, and `SensorHAL` interface matching `cots_esp32s3_v1`.
- `embedded/esp_idf/main/actuator_hal.hpp` — Normalized 4-channel `ActuatorOutputs` (`[-1, 1]`) and `ActuatorHAL` interface with neutral failsafe contract.
- `embedded/esp_idf/main/policy_runner.hpp` — Exact C++ mirror of `src/sim/schema.py` (`SCHEMA_VERSION = "1.0.0"`, `OBS_DIM = 30`, clipped to `[-5, 5]`) and `PolicyRunner` entrypoint.
- `embedded/common/protocol.h` — Packed wire packet definitions (`NFWA`, `PROTOCOL_VERSION = 1`) matching `embedded/common/protocol.py` used by host UDP SIL (`A-013`).

## 3. Verified Model Export Footprint (`esp-ppq==1.3.15`, `target="esp32s3"`)
From `experiments/exported_policy/autopilot_actor_export_report.json`:
- **Architecture:** `30 -> 64 (Tanh) -> 64 (Tanh) -> 4 (Hardtanh(-1, 1))`, **`6,404` parameters**.
- **`autopilot_actor_int8.espdl`:** **`11,824` bytes** (`~11.5 KiB`), closed-loop calibration RMSE vs. Float32 PyTorch = **`0.00853`** (`192` test vectors).
- **`autopilot_actor_int16.espdl`:** **`26,480` bytes** (`~25.9 KiB`), closed-loop calibration RMSE vs. Float32 PyTorch = **`0.00039`** (`192` test vectors).

## 4. Next Steps to Complete On-Target Build (Hardware Machine)
On a host with ESP-IDF >= 5.3 installed:
```bash
cd embedded/esp_idf
idf.py set-target esp32s3
idf.py build
idf.py size
```
And verify flash/SRAM usage, 50 Hz FreeRTOS jitter via `esp_timer_get_time()`, and USB/UART or UDP HIL closed-loop parity against `tests/fixtures/policy_test_vectors.npz`.
