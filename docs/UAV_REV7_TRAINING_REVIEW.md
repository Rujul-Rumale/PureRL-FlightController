# REV 7 first PPO flight training review

This run demonstrates learned straight-flight control of the **simulated 2.0 kg REV 7 with conservative 3S propulsion**. It does not establish real aircraft flight readiness or navigation performance on complex routes.

## Run and selection

Artifacts: `experiments/runs/uav_rev7/ppo_2kg_3s_s42/`. PPO trained from a fresh 64 x 64 tanh policy, initialized around the simulated trim controls, for 264,192 transitions with six CPU environments. Training took approximately 459 seconds. The task was airborne S3 level flight, 45 seconds, nominal 10 m/s at 200 m altitude, calm air, randomized heading, altitude offset up to 2 m and airspeed offset up to 0.15 m/s. This is one training seed (42), not multiple independent training runs.

The selected checkpoint is `checkpoints/step_0202752_S3_level_flight.zip`. Selection used validation seeds 4101–4103, ranking survival first and return second, before evaluating fresh seeds. Preserve its normalization, training-state and RNG sidecars when resuming. The last checkpoint is retained for comparison; its course control regressed.

## Fresh-seed evaluation

Values below are means of per-episode RMS errors, not pooled sample RMS. Short tests use seeds 5101–5108; longer tests use 6101–6103.

| Policy | Duration | Survived | Cross-track RMS | Altitude RMS | Airspeed RMS |
|---|---:|---:|---:|---:|---:|
| Initial | up to 45 s | 0/8 | 146.07 m | 1.40 m | 0.033 m/s |
| Final, 264,192 transitions | 45 s | 8/8 | 40.84 m | 1.39 m | 0.446 m/s |
| Selected, 202,752 transitions | 45 s | 8/8 | 5.27 m | 3.65 m | 0.095 m/s |
| Selected, longer flights | 120 s | 3/3 | 15.26 m | 8.92 m | 0.104 m/s |

Initial flights terminated at approximately 44 seconds on `max_cross_track`, around 300 m. Their maximum banks were only about 5 degrees: these recordings show loss of course, not evidence of a stall or bank-envelope crash. Selected short flights held course much better, with maximum bank around one degree. All successful evaluations ended at the time limit. This straight-flight task has no finite route-completion objective; survival must not be described as completed waypoint missions.

The final training-stage gate failed. Its cross-track error exceeds the configured 10 m mean-RMS gate even though survival is 100%. Selected short-test averages satisfy the numeric survival/altitude/airspeed/cross-track thresholds, but that does not retroactively change the training manifest. Longer selected flights expose persistent drift: cross-track maxima reach 32.8 m and mean altitude RMS rises to 8.92 m. Their mean return is negative. Maintaining airspeed alone does not establish good altitude or energy control.

## Diagnosis and next experiments

1. **Retain validation-selected checkpoints.** More PPO updates did not monotonically improve performance. Compare several independent training seeds, use fixed validation criteria including altitude and cross-track, and keep a separate untouched final test set. Do not tune against the held-out seeds reported here.
2. **Train longer altitude/course regulation before complex routes.** Extend episodes gradually to 120–300 seconds and monitor terminal altitude error, vertical speed, cross-track slope, control saturation and reward components. A small continuing bias is cheap over 45 seconds and substantial over two minutes. The present data establish drift; they do not isolate its cause to a specific reward term.
3. **Audit longitudinal trim and control authority.** The nominal elevator action is approximately -0.764 and throttle approximately 0.887 at the training trim. This leaves limited control/power margin. Check the assumed CG, tail incidence, pitching moment and actuator mapping against aerodynamic analysis and measurements before compensating through reward tuning. Log actual throttle and ruddervator saturation during turns and climbs.
4. **Introduce controlled generalization.** Expand initial heading/cross-track/altitude errors, then mild steady wind and sensor noise variations. Randomize plausible mass, CG, inertia, aerodynamic derivatives, actuator lag and propulsion bounds after establishing their ranges. Report each disturbance family separately. Current fresh seeds only test a narrow calm straight-flight distribution.
5. **Port and validate the coordinate curriculum for this aircraft.** Scale speed, turn radius, bank limits, altitude gradients and mission duration for the REV 7. Progress through coordinate lines, gentle turns, orbits, figure eights, waypoint routes and search grids. Existing C172 results and maps are not proof that this UAV policy can fly them. Obstacles and no-fly zones remain outside this work.
6. **Compare 3S and 4S explicitly.** Only conservative 3S at 2 kg was trained here. Validate the 4S model and repeat controlled trials rather than assuming the 3S policy transfers. A modeled current cap is not a demonstrated motor thermal limit.

The two-minute traces show a consistent climb: final altitudes are 214.54, 216.35 and 214.64 m against a 200 m target. This is a persistent bias rather than a short initial transient. A useful next ablation is the time horizon: at 50 Hz, gamma = 0.997 gives a discount e-folding time of about 6.66 seconds, and gamma times GAE lambda = 0.96709 gives an advantage-trace e-folding time of about 0.60 seconds. The value function still bootstraps future rewards, so these are not hard memory limits. Compare a longer discount horizon and longer rollouts under otherwise identical conditions before increasing penalties. The altitude pseudo-Huber penalty also caps beyond roughly 19.4 m error (scale 5 m, cap 3); log how often this cap is reached in harder training.

## Model uncertainty

See [simulation assumptions](UAV_REV7_SIMULATION.md). Geometry is based on the REV 7 design, while important aerodynamic derivatives, stall behavior, damping, inertias and dynamic propeller behavior remain estimated. Propulsion uses a lower-envelope estimate built from sparse static measurements and a computed propeller analogue. Battery sag, endurance and thermal behavior are not validated. These are airborne-start simulations; takeoff and landing were not demonstrated.

## Videos and plots

`videos/complete_uav_training.mp4` contains every recorded checkpoint replay and every held-out evaluation flight in order. Individual compilations are `learning_progression.mp4`, `initial.mp4`, `final.mp4`, `best_validation.mp4` and `selected_120s.mp4`. Video is 1920 x 1080 at 24 fps; short episodes use 1x playback and 120-second episodes use 2x. Recorded trajectories are complete, with one-second end holds. Attitude is interpolated between recorded samples, the aircraft is enlarged for visibility, and vertical exaggeration is labeled. The mesh is a simplified REV 7 representation. Checkpoint replays are samples of learning, not a recording of every training episode.

`learning_progress.png` shows validation progress; `heldout_comparison.png` compares the initial, final and selected policies on seed 5101. Raw evidence includes `manifest.json`, `validation_history.jsonl`, `heldout_results.json`, `heldout_flights.json.gz`, `episodes.jsonl`, optimizer logs, snapshots and `provenance.json`.

Additional plots are `optimizer_progress.png` (all logged PPO updates), `long_flight_drift.png` (all three long evaluations) and `selected_flights_3d.png` (full trajectories). Regenerate them without rerunning simulation using `python -m scripts.plot_uav_training experiments/runs/uav_rev7/ppo_2kg_3s_s42`.

## Reproduction

From the repository root with its Python environment and dependencies installed:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m scripts.train --config configs/training/ppo_uav_rev7_2kg.json --run-dir experiments/runs/uav_rev7/new_run --snapshot-stage S3_level_flight
python -m scripts.report_uav_training experiments/runs/uav_rev7/new_run
python -m scripts.render_uav_training experiments/runs/uav_rev7/new_run --workers 6
```

Keep the original run and source configuration copies intact. Configuration changes create a new experiment and must not be mixed with these results.
