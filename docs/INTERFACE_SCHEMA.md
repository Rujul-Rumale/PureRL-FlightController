# Observation, Action, and Sensor Interface Schema (`A-005`)

**Schema Version:** `1.0.0`  
**Control Frequency:** `50 Hz` (`dt_ctrl = 0.020 s`; JSBSim internal step `200 Hz`)  
**Source Modules:** [src/sim/schema.py](../src/sim/schema.py), [src/sim/sensors.py](../src/sim/sensors.py), [configs/sensors/cots_esp32s3_suite.json](../configs/sensors/cots_esp32s3_suite.json)

---

## 1. Action Tensor Contract (`shape=(4,)`, `float32`, `[-1.0, 1.0]`)

| Index | Name | Physical Mapping (`c172p`) | Sign Convention |
|---|---|---|---|
| `0` | `aileron` | `fcs/aileron-cmd-norm` ($\pm 20^\circ/-15^\circ$) | `+` $\rightarrow$ right wing down ($+p$) |
| `1` | `elevator` | `fcs/elevator-cmd-norm` ($[-28^\circ, +23^\circ]$) | `+` $\rightarrow$ trailing-edge down, nose down ($-q$) |
| `2` | `rudder` | `fcs/rudder-cmd-norm` ($\pm 16^\circ$) | `+` $\rightarrow$ trailing-edge left, nose left ($-r$) |
| `3` | `throttle` | `fcs/throttle-cmd-norm` $= 0.5 \cdot (u + 1) \in [0, 1]$ | `-1` idle, `+1` full throttle |

All commands pass through `ActuatorBank` (clipping $\rightarrow$ 1-step delay $\rightarrow$ first-order servo lag $\rightarrow$ rate limit).

---

## 2. Observation Tensor Contract (`shape=(30,)`, `float32`, clipped to `[-5.0, 5.0]`)

| Index | Name | Formula / Units | Normalization / Bounds |
|---|---|---|---|
| `0` | `sin_roll` | $\sin(\phi_{\text{meas}})$ | `[-1, 1]` |
| `1` | `cos_roll` | $\cos(\phi_{\text{meas}})$ | `[-1, 1]` |
| `2` | `sin_pitch` | $\sin(\theta_{\text{meas}})$ | `[-1, 1]` |
| `3` | `cos_pitch` | $\cos(\theta_{\text{meas}})$ | `[-1, 1]` |
| `4` | `p_norm` | $p_{\text{meas}} / \pi$ | `[-5, 5]` |
| `5` | `q_norm` | $q_{\text{meas}} / \pi$ | `[-5, 5]` |
| `6` | `r_norm` | $r_{\text{meas}} / \pi$ | `[-5, 5]` |
| `7` | `ay_g` | $a_{y,\text{meas}} / 9.80665$ | `[-2, 2]` |
| `8` | `ias_err_norm` | $(V_{\text{IAS,meas}} - V_{\text{ref}}) / 15.0\text{ m/s}$ | `[-5, 5]` |
| `9` | `ias_rel_norm` | $(V_{\text{IAS,meas}} - 43.7278) / 20.0\text{ m/s}$ | `[-5, 5]` |
| `10` | `alt_err_norm` | $(h_{\text{ref}} - h_{\text{baro}}) / 50.0\text{ m}$ (`0` if `!alt_active`) | `[-5, 5]` |
| `11` | `climb_rate_norm` | $\dot{h}_{\text{est}} / 10.0\text{ m/s}$ | `[-5, 5]` |
| `12` | `sin_hdg_err` | $\sin(\text{wrap}(\psi_{\text{ref}} - \psi_{\text{meas}}))$ (`0` if inactive) | `[-1, 1]` |
| `13` | `cos_hdg_err` | $\cos(\text{wrap}(\psi_{\text{ref}} - \psi_{\text{meas}}))$ (`1` if inactive) | `[-1, 1]` |
| `14` | `sin_trk_err` | $\sin(\text{wrap}(\chi_{\text{ref}} - \chi_{\text{meas}}))$ (`0` if `!track_active`) | `[-1, 1]` |
| `15` | `cos_trk_err` | $\cos(\text{wrap}(\chi_{\text{ref}} - \chi_{\text{meas}}))$ (`1` if `!track_active`) | `[-1, 1]` |
| `16` | `roll_err_norm` | $\text{wrap}(\phi_{\text{ref}} - \phi_{\text{meas}}) / (\pi/2)$ (`0` if `!att_active`) | `[-5, 5]` |
| `17` | `pitch_err_norm` | $\text{wrap}(\theta_{\text{ref}} - \theta_{\text{meas}}) / (\pi/4)$ (`0` if `!att_active`) | `[-5, 5]` |
| `18` | `cross_track_err_norm` | $e_{\text{ct}} / 50.0\text{ m}$ (`0` if `!track_active && !wp_active`) | `[-5, 5]` |
| `19` | `curvature_ref_norm` | $\kappa_{\text{ref}} \cdot 250.0$ (`0` if inactive) | `[-5, 5]` |
| `20` | `wp_dist_norm` | $\min(d_{\text{wp}} / 500.0\text{ m}, 2.0)$ (`0` if `!wp_active`) | `[0, 2]` |
| `21..24` | `prev_aileron..prev_throttle` | Last applied normalized actuator command | `[-1, 1]` |
| `25..29` | `att_active..wp_active` | Explicit binary task-mode flags (`0.0` or `1.0`) | `{0.0, 1.0}` |

---

## 3. Sensor Noise & Resolution Model (`cots_esp32s3_v1`)

Implemented in `SensorSuite`:
- **IMU (`ICM-42688-P`):** 16-bit ADC quantization (`±500 dps` gyro FSR, `±8g` accel FSR), per-episode uniform bounded ZRO (`±0.5 °/s`), zero-g (`±20 mg`), and scale (`±0.5%`), plus white Gaussian noise (`2.8 mdps/√Hz`, `70 µg/√Hz` over `25 Hz` BW).
- **Barometer (`BMP390`, 50 Hz):** Per-episode bounded relative offset (`±3.0 Pa` / `12.01 Pa/m` $\approx \pm 0.25\text{ m}$) + `0.02 Pa` RMS noise.
- **Pitot Airspeed (`SDP33`, 50 Hz, `±1500 Pa`):** Per-episode bounded `±3%` differential pressure span scale + `0.02 Pa` noise floor.
- **GNSS (`MAX-M10S`, 10 Hz ZOH):** Updated every 5 control steps (`50 Hz / 10 Hz = 5`); horizontal position $\sigma = 1.5 / 1.17741\text{ m}$ (`1.5 m CEP`), velocity $\sigma = 0.05 / 0.67449\text{ m/s}$ (`0.05 m/s` median dynamic).
- **Effective AHRS (`roll`, `pitch`, `yaw`):** Bounded static tolerance (`±0.5°` roll/pitch, `±1.0°` heading) + step RMS jitter (`0.15°` roll/pitch, `0.25°` heading), representing fused IMU+RM3100+GNSS attitude estimation.
