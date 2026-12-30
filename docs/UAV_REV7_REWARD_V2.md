# REV 7 reward and training revision V2

This experiment adapts the 2 kg conservative-3S surrogate's training contract. It starts a fresh 64 x 64 PPO actor with seed 43; it does not resume the previous policy. The aerodynamic and propulsion model is unchanged. Earlier artifacts remain intact.

## Changes and rationale

| Setting | Previous | V2 |
|---|---:|---:|
| Altitude reward scale | 5 m | 2 m |
| Cross-track reward scale | 10 m | 5 m |
| Airspeed reward scale | 1 m/s | 0.5 m/s |
| Course-angle reward scale | 0.35 rad | 0.17 rad |
| Altitude pseudo-Huber cap | 3 | 20 |
| Cross-track pseudo-Huber cap | 6 | 25 |
| Altitude weight | 1.7 | 2.0 |
| Survival bonus per step | 2 | 1 |
| Termination penalty | 250 | 1,000 |
| Episode length | 45 s | 120 s |
| Discount gamma at 50 Hz | 0.997 | 0.9993 |
| GAE lambda | 0.97 | 0.995 |
| Rollout steps per worker | 512 | 1,024 |
| Learning rate | 0.00015 | 0.0001 |

The old altitude penalty flattened at about 19.4 m error, although termination permitted 120 m. V2 penalties keep increasing throughout the new tracking corridor. An optional altitude recovery term rewards vertical velocity toward the target: desired climb = altitude error / 15 seconds, bounded to +0.3 m/s climb and -0.6 m/s descent. The shallow climb target reflects limited modeled 3S power reserve. It is reward shaping, not an extra controller or sensor input. Vertical-speed damping is reduced so it does not strongly oppose recovery. These are initial tuning choices to test, not proven optimum weights.

V2 observations use airframe-specific normalization: airspeed error / 1 m/s; relative airspeed (IAS - 10 m/s) / 2 m/s; altitude error / 5 m; climb rate / 1 m/s; cross-track error / 10 m. The previous scales were respectively 15, a C172-centered reference, 50, 10 and 50. Observation order and dimension stay the same, but the numerical contract differs. **A V2 checkpoint must be deployed with its V2 observation scales.** Existing exporters and embedded consumers must explicitly carry this configuration before deployment; an old runtime cannot silently consume this policy.

The approximately 28.6-second discount e-folding time and 3.5-second GAE trace are longer than the earlier 6.7 and 0.6 seconds. Value bootstrapping means these are not hard memory limits. Multiple changes are tested together, so an improvement cannot be attributed solely to reward weights.

## Provisional training guardrails

Bank is limited to 45 degrees, pitch to 25 degrees, body rates to 2 rad/s and TAS to 8–16 m/s. Tracking termination occurs beyond 100 m lateral error or 30 m altitude error. The soft bank penalty begins at 25 degrees. These are conservative operating choices for a straight-flight experiment, not measured structural, stall or motor limits. The 8 m/s lower TAS limit is inherited and does not validate stall margin. No startup exemption or weakened termination is introduced.

The task remains calm airborne-start level flight at 10 m/s and 200 m altitude, with random heading, altitude offsets up to 3 m and IAS offsets up to 0.2 m/s. It does not yet train turns, coordinate routes, takeoff, landing or wind robustness.

## Run, evaluation and reproducibility

Configuration: `configs/training/ppo_uav_rev7_2kg_v2.json`. Run directory: `experiments/runs/uav_rev7/ppo_2kg_3s_v2_s43`. Budget: 491,520 transitions with eight CPU workers, checkpoints and three-seed validation every 49,152 transitions. Validation seeds are 7101–7103; each validation flight lasts 120 seconds.

Select a checkpoint by survival first, then the lowest worst normalized physical error (altitude / 3 m, cross-track / 8 m, IAS / 0.5 m/s), then their sum. Selection does not use held-out flights or raw reward return. Test the selected checkpoint and the old selected checkpoint on identical conditions at 45 seconds (8101–8106), 120 seconds (8201–8206), and 300 seconds (8301–8303). Both use the V2 physical and tracking limits; the old policy retains its original observation normalization. Report survival and physical tracking errors, with terminal errors and reasons. Early termination shortens RMS averaging, so RMS must always be read with survival/duration.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m scripts.train --config configs/training/ppo_uav_rev7_2kg_v2.json --run-dir experiments/runs/uav_rev7/ppo_2kg_3s_v2_s43 --snapshot-stage S3_level_flight
python -m scripts.evaluate_uav_v2 experiments/runs/uav_rev7/ppo_2kg_3s_v2_s43
```

The training run writes episode telemetry, compressed flight samples, optimizer CSV/TensorBoard, snapshots, validation recordings, checkpoints and continuation sidecars. A source snapshot with hashes records the configuration and modified training-contract code.

## Bounded-credit follow-up (V2b)

The first candidate repeatedly hit the 100 m cross-track boundary in validation. Its terminal cross-track penalty was approximately -19 per 20 ms control step. This raised a possible incentive problem: prolonged recovery can accumulate costs greater than the terminal penalty. The observation alone does not prove intentional early termination or isolate the cause of failure.

A separately logged fresh run, `ppo_2kg_3s_v2b_s44`, uses `ppo_uav_rev7_2kg_v2b.json` and `uav_rev7_v2b.json`. The dynamics, operating guardrails, observation scales, 120-second task, PPO horizon and 491,520-transition budget stay the same. Seed changes to 44. Tracking quality earns bounded positive credit: cross-track and altitude use weight / sqrt(1 + normalized_error squared), and course and airspeed use weight / (1 + normalized_error squared). The vertical recovery target earns bounded credit too. Cross-track and course weights are 2 each, altitude 2, airspeed 1 and recovery 0.8. The constant survival bonus is 0.25. Duplicated TECS penalties are disabled for this level-flight experiment; damping, effort, slew and envelope penalties remain. These terms reward accurate sustained flight while reducing accumulating tracking costs as a reason to terminate early. This is another experimental candidate, not a claim of optimal reward design.

V2b uses the same validation suite for selection. Only the selected contender is compared against the previous selected policy on the predeclared fresh test seeds. Validation-guided changes must not use those test seeds for further tuning.

The first V2 run completed all 491,520 transitions in 782 seconds and failed its final stage gate. No validation checkpoint achieved a surviving flight. It is retained as a failed experiment and is not promoted. The `gusts_unlocked` flag reflects an empty gate list; both experiments use calm air throughout.

To reproduce the follow-up, use the same thread environment variables as above:

```powershell
python -m scripts.train --config configs/training/ppo_uav_rev7_2kg_v2b.json --run-dir experiments/runs/uav_rev7/ppo_2kg_3s_v2b_s44 --snapshot-stage S3_level_flight
python -m scripts.evaluate_uav_v2 experiments/runs/uav_rev7/ppo_2kg_3s_v2b_s44
```

## Verification update

22 targeted tests passed covering new recovery direction, increasing large-error penalties, UAV normalization and configurable altitude termination, plus existing UAV propulsion/trim, observation schema and Gym behavior. Defaults retain the previous C172 observation and reward behavior. The initial new termination test needed a mock accepting the adapter's wind argument; the corrected test and the full targeted set passed.

After adding the optional bounded-credit mode, all 23 targeted tests passed, including monotonic positive tracking credit and correct vertical recovery direction.

## Completed V2b training

V2b completed 491,520 transitions in approximately 868 seconds. Its final checkpoint passed the S3 gate on all three 120-second validation seeds: cross-track RMS 2.251 m, altitude RMS 0.497 m and IAS RMS 0.124 m/s. The validation selection rule chose `checkpoints/step_0491520_S3_level_flight.zip`. Intermediate checkpoints regressed several times; the complete history is retained. Combined, the two fresh experiments trained 983,040 transitions. Passing this S3 gate establishes only calm airborne-start level-flight performance in the surrogate.

Fresh-seed matched-test results are stored in `experiments/runs/uav_rev7/ppo_2kg_3s_v2b_s44/RESULTS.md`, with raw metrics in `comparison.json` and full recorded trajectories in `comparison_flights.json.gz`.
