# REV8 Paper Canonical Verified Tables

## Table I: 10-Inch Propeller & 2212-Class Motor Empirical Comparison (REV8 2.2 kg @ 11 m/s)

| Prop / Model | Source | Peak Eta | Static CT0 | 11 m/s RPM | Elec Power (W) | 3S 5Ah Endur. (min) | Max 3S Climb (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| APC 10x4.5MR (Sim Ref) | APC 7000 RPM Sim | 0.612 | 0.1076 | 4956 | 33.0 | 85.7 | +3.08 |
| APC 10x5E (Thin Elec) | UIUC (6710 RPM) | 0.665 | 0.0994 | 4470 | 24.3 | 116.5 | +3.71 |
| APC 10x4.7SF (Slow Flyer) | UIUC (6513 RPM) | 0.656 | 0.1299 | 4374 | 33.3 | 84.9 | +4.61 |
| Aeronaut CAM 10x5 (Fold) | UIUC (6052 RPM) | 0.680 | 0.0958 | 4680 | 26.9 | 105.0 | +3.16 |
| APC 10x5 Sport | UIUC (6309 RPM) | 0.634 | 0.1061 | 4320 | 25.8 | 109.5 | +3.94 |
| Master Airscrew 10x5 | UIUC (6517 RPM) | 0.535 | 0.1021 | 4278 | 35.6 | 79.6 | +3.78 |
| GWS 10x4.7SF | UIUC (5015 RPM) | 0.600 | 0.1374 | 4632 | 39.8 | 71.2 | +4.30 |

## Table II: Closed-Loop Benchmark Comparison Across Missions & Stress Suites (REV8)

| Suite | Controller | N | Surv. | Comp. | CT RMS (m) | Alt RMS (m) | IAS RMS (m/s) | Roll RMSE (deg) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S8_long (15--30 km) | PID_L1 | 8 | 100.0% | 100.0% | 3.60 | 0.31 | 0.107 | 4.94 |
| S8_long (15--30 km) | PPO_s81_best | 8 | 100.0% | 100.0% | 6.81 | 0.55 | 0.104 | 5.25 |
| S8_long (15--30 km) | PPO_s81_latest | 8 | 100.0% | 100.0% | 5.38 | 0.54 | 0.155 | 5.26 |
| S7_waypoints (2--14 km) | PID_L1 | 16 | 100.0% | 100.0% | 3.63 | 0.54 | 0.100 | 4.58 |
| S7_waypoints (2--14 km) | PID_L1_diff | 16 | 100.0% | 100.0% | 3.78 | 0.54 | 0.100 | 4.52 |
| S7_waypoints (2--14 km) | PPO_s81_latest | 16 | 100.0% | 100.0% | 5.42 | 0.58 | 0.151 | 4.97 |
| 45 deg--60 deg Capture Offset | PID_L1 | 8 | 100.0% | 100.0% | 5.28 | 0.46 | 0.097 | 5.20 |
| 45 deg--60 deg Capture Offset | PPO_agile_faculty | 8 | 100.0% | 100.0% | 6.11 | 0.76 | 0.193 | 6.31 |
| 45 deg--60 deg Capture Offset | PPO_s81_latest | 8 | 100.0% | 100.0% | 6.75 | 0.57 | 0.207 | 6.47 |
| Vertical Step Targets (180--220 m) | PID_L1 | 3 | 100.0% | 100.0% | 0.47 | 0.33 | 0.077 | 0.34 |
| Vertical Step Targets (180--220 m) | PID_L1_legacy | 3 | 100.0% | 100.0% | 0.47 | 2.28 | 0.212 | 0.34 |
| Vertical Step Targets (180--220 m) | PPO_agile_faculty | 3 | 100.0% | 100.0% | 1.61 | 0.33 | 0.148 | 0.50 |
| Vertical Step Targets (180--220 m) | PPO_s81_best | 3 | 100.0% | 100.0% | 6.30 | 0.32 | 0.196 | 1.00 |
| Vertical Step Targets (180--220 m) | PPO_s81_latest | 3 | 100.0% | 100.0% | 7.88 | 0.49 | 0.284 | 1.33 |
| S4A Ramps (+/-20--60 m) | PID_L1 | 6 | 100.0% | 0.0% | 0.30 | 0.46 | 0.065 | 0.35 |
| S4A Ramps (+/-20--60 m) | PPO_agile_faculty | 6 | 100.0% | 0.0% | 3.80 | 0.87 | 0.145 | 0.50 |
| S4A Ramps (+/-20--60 m) | PPO_s81_latest | 6 | 100.0% | 0.0% | 10.76 | 0.76 | 0.347 | 0.96 |
| Mass Gen. (rev8_20) | PID_L1 | 8 | 100.0% | 100.0% | 3.49 | 0.51 | 0.112 | 4.63 |
| Mass Gen. (rev8_22) | PID_L1 | 8 | 100.0% | 100.0% | 3.54 | 0.50 | 0.113 | 4.63 |
| Mass Gen. (rev8_24) | PID_L1 | 8 | 100.0% | 100.0% | 3.60 | 0.50 | 0.113 | 4.62 |
| Mass Gen. (rev8_20) | PPO_s81_latest | 8 | 100.0% | 100.0% | 5.53 | 1.12 | 0.222 | 5.16 |
| Mass Gen. (rev8_22) | PPO_s81_latest | 8 | 100.0% | 100.0% | 5.40 | 0.59 | 0.199 | 5.14 |
| Mass Gen. (rev8_24) | PPO_s81_latest | 8 | 100.0% | 87.5% | 6.01 | 0.50 | 0.181 | 4.97 |
| Gust (mild_2p5) | PID_L1 | 4 | 100.0% | 100.0% | 3.29 | 0.58 | 0.140 | 4.57 |
| Gust (mod_4p5) | PID_L1 | 4 | 100.0% | 100.0% | 3.24 | 0.70 | 0.256 | 4.56 |
| Gust (sev_6p0) | PID_L1 | 4 | 100.0% | 100.0% | 3.24 | 0.79 | 0.227 | 4.67 |
| Gust (mild_2p5) | PPO_s81_latest | 4 | 100.0% | 100.0% | 5.30 | 0.74 | 0.283 | 4.68 |
| Gust (mod_4p5) | PPO_s81_latest | 4 | 100.0% | 100.0% | 5.79 | 0.81 | 0.384 | 4.92 |
| Gust (sev_6p0) | PPO_s81_latest | 4 | 75.0% | 75.0% | 6.24 | 0.90 | 0.402 | 4.06 |
| OEI (left_persistent) | PID_L1 | 2 | 100.0% | 100.0% | 5.73 | 0.39 | 0.587 | 8.59 |
| OEI (left_transient_15s) | PID_L1 | 2 | 100.0% | 100.0% | 4.45 | 0.37 | 0.062 | 5.53 |
| OEI (right_persistent) | PID_L1 | 2 | 50.0% | 50.0% | 13.54 | 5.79 | 0.898 | 4.77 |
| OEI (right_transient_15s) | PID_L1 | 2 | 100.0% | 100.0% | 4.61 | 0.35 | 0.070 | 5.45 |
| OEI (left_persistent) | PID_L1_diff | 2 | 100.0% | 100.0% | 5.73 | 0.39 | 0.587 | 8.59 |
| OEI (left_transient_15s) | PID_L1_diff | 2 | 100.0% | 100.0% | 4.57 | 0.37 | 0.063 | 5.47 |
| OEI (right_persistent) | PID_L1_diff | 2 | 50.0% | 50.0% | 13.54 | 5.78 | 0.898 | 4.77 |
| OEI (right_transient_15s) | PID_L1_diff | 2 | 100.0% | 100.0% | 4.73 | 0.36 | 0.072 | 5.39 |
| OEI (left_persistent) | PPO_s81_latest | 2 | 50.0% | 0.0% | 36.56 | 3.38 | 0.822 | 9.54 |
| OEI (left_transient_15s) | PPO_s81_latest | 2 | 100.0% | 100.0% | 4.84 | 0.52 | 0.178 | 5.47 |
| OEI (right_persistent) | PPO_s81_latest | 2 | 50.0% | 50.0% | 17.61 | 5.83 | 1.189 | 4.77 |
| OEI (right_transient_15s) | PPO_s81_latest | 2 | 100.0% | 100.0% | 4.90 | 0.50 | 0.171 | 5.43 |

## Table III: 44x5 Edge Quantization Parity & Pitot/GNSS Sensor Ablation

| Variant / Profile | Bytes / Noise | N (S7+S4A) | Surv. | S7 WP Comp. | CT RMS (m) | Alt RMS (m) | IAS RMS (m/s) | Max / Slew |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Quant FLOAT32 | FP32 | 12 | 100.0% | 100.0% | 7.18 | 0.72 | 0.255 | max 0.0000 |
| Quant INT16 | 23.7 KB | 12 | 100.0% | 100.0% | 7.18 | 0.72 | 0.255 | max 0.0017 |
| Quant INT8 | 12.8 KB | 12 | 100.0% | 100.0% | 8.40 | 0.69 | 0.294 | max 0.0926 |
| sdp31_tight_500pa | 0.01 Pa | 6 | 100.0% | 100.0% | 8.96 | 0.84 | 0.254 | slew 0.0067 |
| sdp33_cfg_nominal_0p02pa | 0.02 Pa | 6 | 100.0% | 100.0% | 9.04 | 0.84 | 0.257 | slew 0.0067 |
| sdp33_bench_0p80pa | 0.80 Pa | 6 | 100.0% | 100.0% | 9.04 | 0.84 | 0.257 | slew 0.0098 |
| noisy_pitot_2p75pa | 2.75 Pa | 6 | 100.0% | 100.0% | 9.02 | 0.84 | 0.257 | slew 0.0254 |
| high_noise_5p0pa | 5.00 Pa | 6 | 100.0% | 100.0% | 8.98 | 0.84 | 0.259 | slew 0.0443 |
| sdp33_gnss_outage_5s | 0.02 Pa | 6 | 100.0% | 100.0% | 9.12 | 0.84 | 0.257 | slew 0.0066 |

## Table IV: Standalone T1 Hand-Launch & L1 Prop-Off Belly Landing Envelopes

| Config | T/W0 | Stall Vs (m/s) | Safe Launch Rate (0.35s) | Min Safe v0 @ 10deg (m/s) | Mean Belly Sink (m/s) | Mean Total Rollout (m) |
|---|---:|---:|---:|---:|---:|---:|
| rev8_20 | 0.544 | 8.18 | 71.4% | 8.0 | 0.408 | 206.1 |
| rev8_22 | 0.495 | 8.58 | 57.1% | 8.5 | 0.422 | 209.2 |
| rev8_24 | 0.453 | 8.96 | 42.9% | 9.0 | 0.441 | 205.9 |
| rev8_sunnysky_3s | 0.791 | 8.58 | 66.7% | 8.0 | -- | -- |
| rev7_pusher_3s | 0.247 | 8.58 | 0.0% | None | -- | -- |
