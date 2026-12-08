# Generated Results Tables

All numbers below are parsed directly from committed JSON experiment outputs.

## Table 1: Aggregate Frozen Held-Out Test Performance (Seeds 2001–2008)

| Controller | Kind | Mean Survival | Mean Return | Mean Track-Stage CT RMS (m) |
| --- | --- | ---: | ---: | ---: |
| `pid_c172p_v1` | `pid` | 96.9% | 6271.0 | 30.4 |
| `ppo_curriculum_s42` | `ppo_zip` | 75.0% | -2747.1 | 25.8 |
| `ppo_curriculum_s43` | `ppo_zip` | 79.7% | -778.3 | 32.7 |
| `ppo_curriculum_s44` | `ppo_zip` | 95.3% | 4249.3 | 28.0 |
| `ppo_curriculum_s44_v2` | `ppo_zip` | 82.8% | 6220.5 | 17.8 |
| `ppo_curriculum_s44_v3` | `ppo_zip` | 93.8% | 5812.9 | 25.1 |
| `ppo_direct_s42` | `ppo_zip` | 48.4% | -1469.3 | 33.4 |

## Table 2: Per-Stage Comparison (PID vs. Best Curriculum Seed vs. Quantized INT8/INT16)

| Stage | PID Surv | PID CT (m) | PPO-F32 Surv | PPO-F32 CT (m) | INT16 Surv | INT16 CT (m) | INT8 Surv | INT8 CT (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_attitude` | 100% | 0.0 | 100% | 0.0 | 100% | 0.0 | 100% | 0.0 |
| `S2a_straight_calm` | 100% | 24.3 | 100% | 32.6 | 100% | 32.6 | 100% | 34.0 |
| `S2b_straight_wind` | 100% | 26.3 | 100% | 33.0 | 100% | 33.0 | 100% | 34.3 |
| `S3_level_flight` | 100% | 2.3 | 100% | 11.7 | 100% | 11.7 | 100% | 11.7 |
| `S4_combined_refs` | 100% | 27.7 | 88% | 25.2 | 88% | 25.2 | 88% | 26.3 |
| `S5_coordinated_turns` | 100% | 58.5 | 100% | 23.8 | 100% | 23.8 | 100% | 23.3 |
| `S6_geometric_paths` | 75% | 57.2 | 75% | 32.6 | 75% | 32.6 | 75% | 32.5 |
| `S7_waypoints` | 100% | 16.7 | 88% | 16.6 | 88% | 16.6 | 88% | 15.0 |

## Table 3: ESP-DL Quantization Tensor Parity & Artifact Sizes

| Variant | Target | Param Count | `.espdl` Size (bytes) | Test Vectors | Max Abs Err | Mean Abs Err | RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `int8` | `esp32s3` | 6404 | 12176 | 192 | 0.04610 | 0.00755 | 0.01000 |
| `int16` | `esp32s3` | 6404 | 26480 | 192 | 0.00184 | 0.00037 | 0.00047 |

## Table 4: Host SIL UDP Co-Simulation Telemetry (Process-Boundary Runtime)

- Quantized INT8 host-process packets served: `27000`
- Failsafe/fallback triggers: `0`
- Inference latency (p50 / p95): `1542.0 us` / `3763.0 us`
- End-to-end UDP round-trip latency (p50 / p95 / max): `1733.0 us` / `4059.3 us` / `19301.5 us`
