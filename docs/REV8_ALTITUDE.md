# REV8 vertical tracking campaign · seed 81

This is a simulated 2.2 kg twin tractor with the existing CG, zero tail incidence, two 3S motors and unchanged safety limits. The current [feedback studio](http://127.0.0.1:8789/) starts at the requested altitude and trim speed. Older servers on 8787/8788 retain the code they loaded at startup.

## Diagnostics

[Authority sweep](../reports/rev8/authority.csv) covers 8 symmetric one-second pulses and 96 thirty-second rate commands. A stable sample requires the entire test to survive, mean IAS within 0.45 m/s, mean vertical rate within 0.18 m/s, bank error below 3 degrees, throttle between 3 and 98 percent, and rate standard deviation below 0.08 m/s over the last five seconds. These are finite-duration closed-loop measurements. The fastest tested successful rate is a lower bound on simulated capability.

At 11 m/s IAS the tested straight and 25 degree bank cases sustained +0.798 and +0.762 m/s respectively, and −1.494 and −1.532 m/s. Taking 80 percent of the smaller magnitudes and rounding down gives +0.60 and −1.19 m/s. The compiler checks slope at 13 m/s. These limits apply to the nominal 11 m/s operating point. Performance at non-nominal IAS differs. A one-second −4 degree pulse gave about +13 degrees of pitch change. There is no reason to reward motion for its own sake. Propulsion and derivatives remain estimates.

[Matched-start flight comparison](../reports/rev8/altitude/comparison.png) uses a 440 m ramp and 220 m level segment, with feedback controllers initialized at exactly 200 m and 11 m/s on seed 801. RMS compares actual altitude with the one-second guidance reference. The original controller is evaluated using the same geometry, initial conditions and termination logic for a fair comparison. The revised controller combines route feedforward, vertical-rate feedback, limited integral correction, bank compensation and IAS regulation. The measured policy runs independently of the feedback controller.

## Training and gates

The [configuration](../configs/training/rev8_altitude.json) uses fresh PPO weights with a trim bias, 64 by 64 actor and critic, five outputs and the rev8-44x5-v2 schema. Inputs 41–44 are measured-navigation desired climb, desired minus measured climb, eight-second mean gradient times 11, and total specific energy error divided by 5 m. The energy error uses altitude and indicated airspeed as a proxy. Disabled altitude tasks zero all four inputs. The legacy REV8 policy uses its original 40-input configuration.

S4A introduces straight climbs and descents. S4B adds level segments and reversals. S4 combined references retains the existing stage name for compatibility. S5 adds climbing turns. S6–S8 use randomized hardware. S7 and S8 include multi-altitude routes. Optional vertical_profile knots are pairs of along-route fraction and MSL metres. The analytic path is split at the knots without changing its horizontal geometry. Active waypoint missions require 3 m altitude acceptance. No extra sensors or spatial restrictions were introduced.

The run uses 16 environments based on the [throughput benchmark](../reports/rev8/benchmark.json). Four validation workers run 12 seeds per check. Training stops at the first failed phase budget, or after all gates pass. Phase budgets round down to complete 16,384-step rollouts within the 18 million ceiling. Every 49,152 steps and at phase ends, evaluation records trajectories at 5 Hz and aggregate metrics at 50 Hz. The first five seconds ramp tracking terms from 20 to 100 percent, with full envelope penalties. A gate requires two consecutive passes after the minimum budget and retention checks. Final acceptance rechecks prior phases and evaluates 25 held-out S7 plus 25 held-out S8 seeds. The validated policy server on 8790 starts only on acceptance. A final_model.zip alone does not certify success.

## Operations

Run these commands from the repository root with the project environment active. Use the first only for a fresh campaign. Use a matching step checkpoint, training JSON, normalization and RNG sidecars for recovery. Resume restarts episodes, so its trajectories may differ. Use the most recent completed step checkpoint within an unfinished phase. The campaign launcher advances to the next stage when resuming a completed promotion. Keep prior logs.

```powershell
python -m scripts.rev8_campaign
python -m scripts.rev8_campaign --resume experiments/runs/rev8_altitude_s81/checkpoints/step_0196608_S1_attitude.zip
python -m scripts.rev8_live --port 8789
python -m scripts.rev8_review --watch
```

The [validation history](../experiments/runs/rev8_altitude_s81/validation_history.jsonl), heartbeat, compressed samples, episode logs, optimizer CSV and checkpoint sidecars are in the run directory. The [progress plot](../reports/rev8/altitude/progress.png) and [per-seed results](../reports/rev8/altitude/episodes.csv) update after evaluations. The stage label in a training heartbeat can reflect a mixed prior task. Use validation history for promotion status.

The campaign invokes `python -m scripts.rev8_review --final` at exit to compare the best current-stage policy and render the same climb for each evaluation checkpoint at 1080p. Successful curriculum runs also produce full held-out replays and per-family metrics. The video uses a simplified enlarged twin and recorded attitude. The studio uses the cut meshes and actual simulated control channels. The preview is an early checkpoint and is not an accepted policy.
