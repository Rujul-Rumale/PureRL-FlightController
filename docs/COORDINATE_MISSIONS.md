# Coordinate missions in JSBSim

## Run a line and an orbit

The [sample sequence](../configs/missions/line_orbit.json) starts at latitude 10°, longitude 76° and 300 m MSL. It runs 2 km north, turns clockwise around a center 600 m east of the line, then continues north 1.5 km to a required fix. All commands use the endpoint of the previous command as their start. Removing the last two commands gives a single two-coordinate line.

From the repository root, validate the geometry or simulate a saved 39-input PPO model.

```powershell
.\.venv\Scripts\python.exe -m scripts.fly_coordinates --plan configs/missions/line_orbit.json
.\.venv\Scripts\python.exe -m scripts.fly_coordinates --plan configs/missions/line_orbit.json --model models/mission_v3/selected.zip --out experiments/coordinate_replay.json.gz
```

The second command writes the plan, position samples, control diagnostics, reward terms and episode metrics to a gzip JSON file. The default example seed is 31002. Each simulation starts in cruise with sampled wind, hardware variation, speed and altitude error. The CLI disables the additional randomized heading offset.

## Fly a search grid

The [search grid example](../configs/missions/search_grid.json) uses `SURVEY` to fly ten parallel passes spaced 1,210 m apart. The start fix and first pass endpoint set the direction and length. Each turn is a semicircle with a radius equal to half the spacing. The selected overnight checkpoint completed this 46.60 km route in 17 minutes 25 seconds during held-out evaluation on seed 23004.

```powershell
.\.venv\Scripts\python.exe -m scripts.fly_coordinates --plan configs/missions/search_grid.json
```

This is a lawn-mower flight pattern. Sensor coverage and target detection are outside the simulation.

## Write a plan

Use JSON with `version` 3, optional `type` of `SEQUENCE`, an `origin` containing latitude and longitude in degrees, a `start` fix, and an ordered `commands` array. Each fix is `[latitude_deg, longitude_deg, altitude_m_MSL]`. The aircraft starts over `origin`. Set it to the horizontal coordinates of `start` for an aligned position. A small sideways separation creates an acquisition exercise. Keep center altitudes equal to the entry altitude.

| Command | Fields | Geometry |
| --- | --- | --- |
| LINE, WAYPOINT | `to`, optional `fly_over`, `accept_m` | Straight segment to the next fix with rounded intermediate corners by default |
| ORBIT | `center`, `radius_m`, `direction`, optional `laps` | One or more full turns from a tangent entry |
| HOLD | Orbit fields and `straight_m` | Racetrack with two semicircles and two straights per lap |
| FIGURE8 | Orbit fields and `second_center` | Opposite turns around two centers equally spaced either side of the crossover |
| SPIRAL | Orbit fields and `end_alt_m` | Uniform climb or descent over all laps |
| SURVEY | First pass endpoint `to`, `passes`, `spacing_m`, `side` | Parallel level passes connected by semicircles |

Directions are `CW` or `CCW`. Survey sides are `left` or `right`. Radius, spacing and lengths are in meters. Keep at least eight decimal places when specifying tangent points. A circle entry must be within 0.1 m of the requested radius. The compiler rejects discontinuous joins, infeasible corners and invalid climb gradients. It does not insert an arbitrary connector to a distant orbit. Supply a tangent approach explicitly.

For a fly-by, progress follows the tangent arc in command order. For a required overflight, set `fly_over` to true. The approach runs through the fix and progress requires entry within `accept_m` horizontally and 20 m vertically. The default acceptance radius is 95 m. The last fix always requires spatial acceptance. A closed path must also reach the end of its ordered length before it can finish. A time limit counts separately from completion and an envelope violation.

The design limits are 35° bank and 1.5 m/s vertical speed at 58 m/s. The resulting minimum radius is about 490 m. The simulator keeps the 60° bank termination. The planning limits cannot guarantee tracking in wind. Plan length is limited to 100 km with at most 256 commands and 512 analytic segments. Command altitudes span 150–500 m MSL. The time budget is 1.25 times route length divided by 43.7278 m/s.

## Guidance and scope

The simulator projects WGS84 coordinates to a local north/east plane, keeping altitude separate. The measured navigator uses onboard position, altitude, speed and track estimates. It computes the local line or arc, cross-track error and previews at 1, 2 and 4 seconds. A second navigator uses simulator truth for scoring and termination. Dense plot points are generated offline. No external track, terrain model, obstacles, exclusion zones or extra sensors are inputs.

The coordinate curriculum uses the same geographic frame and route navigator across its navigation stages.

| Stage | Exercise |
| --- | --- |
| S1 | Roll, pitch and rate tracking from a geographic launch position |
| S2a and S2b | Offset capture of a line between two fixes in calm air or wind |
| S3 | Altitude and airspeed tracking along a line between two fixes |
| S4 | A coordinate fly-by with a climb or descent along the outbound leg and a timed airspeed change |
| S5 | Coordinated turns around a coordinate center in wind and gusts |
| S6 | Coordinate-defined orbit, racetrack, figure eight or S-turn route |
| S7 | Ordered coordinate missions with waypoint and route completion |

S1 has no route and uses its attitude targets. S2–S6 run for their original exercise durations. S2 keeps altitude tracking inactive. The navigator converts route-plane bearings to local true bearings before comparing them with estimated headings and tracks. Simulation truth supplies scoring and envelope checks. Evaluation logs store the planned coordinates, and S7 also logs the measured navigator's completion result.

This revision covers simulator training and replay. The ESP32 still needs a measured GNSS fix input and a guidance implementation. The published v3 environment configuration remains available to reproduce the results in the original report.

Use `--coordinate-curriculum` to train from scratch, or use the default settings of `scripts.resume_missions` to continue from a bundled checkpoint with the geographic curriculum. The observation width remains 39. The earlier navigation exercises now populate the route preview channels, so re-evaluate an existing policy before comparing its scores with the previous curriculum.

```sh
python -m scripts.train --coordinate-curriculum --run-dir experiments/runs/geographic_training --no-snapshots
python -m scripts.fly_coordinates --stage S3_level_flight --plan configs/missions/line_orbit.json --model models/mission_v3/selected.zip
```

## Training and evaluation

The [campaign](../scripts/mission_campaign.py) runs two short parallel-worker checks including checkpoint restore. Pilot A uses the original progress reward. Pilot B caps positive progress credit in both progress-dependent terms at commanded cruise distance per control tick. Both begin from the same 7,680,012-step checkpoint and train for 196,608 additional transitions each. The selection rule requires at least 10% lower mean IAS RMS, no loss of completion or survival and at most 5% increases in mean cross-track and altitude RMS. Otherwise A continues.

The winner trains for up to eight hours with eight training environments, three evaluation workers, periodic checkpoints and earlier-stage practice. Sampled lengths range from 4 to 80 km. Closed shapes may need a minimum full lap, and rounded corners shorten straight legs. Initial offset limits ramp toward 150 m laterally and 60° in heading. The campaign checks 12 development cases and increases sampling weights for families with incomplete routes.

The final selection uses the development scores and five S4/S6 retention flights for each of the top three candidates. It freezes the choice before the 128 reserved flights. Each bucket has 32 distinct seeds. The buckets cover ordinary routes, four new command combinations, long routes and difficult starts with 100–150 m of lateral separation and 40–60° heading perturbations. A bucket passes with survival of at least 95%, completion of at least 90% and mean per-flight IAS RMS below 2 m/s.

## Resume on another machine

Use Python 3.11. From the repository root, create and activate a virtual environment and install the project.

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Bash or zsh: source .venv/bin/activate
python -m pip install -e .
```

The validated runtime used JSBSim 1.3.3, Stable-Baselines3 2.9.2, PyTorch 2.15.0 CPU, Gymnasium 1.4.0 and NumPy 2.4.6. Keep the model archive, training JSON, normalization and RNG sidecars together. Load checkpoint files from trusted sources. The optimizer, normalization and training counters are restored. Flights restart from fresh simulator states.

```sh
python -m scripts.fly_coordinates --plan configs/missions/search_grid.json --model models/mission_v3/selected.zip
python -m scripts.resume_missions --resume models/mission_v3/selected.zip --run-dir experiments/runs/continue_v3 --steps 393216
```

Use `models/mission_v3/latest.zip` to continue from 26,534,340 total steps. The demo selection at 8,794,124 steps is the default continuation. Both bundles use the original progress reward. Use `--legacy-curriculum` to reproduce the earlier navigation exercises of the published v3 run. The training command takes an additional transition budget and logs optimizer updates, telemetry, route validation and recovery checkpoints. Use `--n-envs 2 --eval-workers 1` on a smaller machine. Changing the worker count changes the rollout batch and episode sequence. For a later continuation, point `--resume` at the new `final_model.zip` and choose a fresh output directory.

To regenerate complete learning reports from your own detailed run archives, point `scripts.build_learning_report --roots` at their supervisor directories containing `segment_*`. The release includes the [compact demo and scores](../reports/mission_v3/README.md).
