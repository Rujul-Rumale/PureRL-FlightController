# REV 8 twin tractor | design and simulation record

[Editable OpenVSP](../models/rev8/REV8.vsp3) · [Offline model viewer](../reports/rev8/model.html) · [Three views](../reports/rev8/model.png) · [Power and trim](../reports/rev8/performance.png) · [Balance](../reports/rev8/balance.png)

## Installation and balance

The Clark Y wing retains its 2° incidence, 2,286 mm span and 209.21 mm chord. The wing leading edge remains 266.014 mm aft of the nose. Two A2212 920 KV motors sit at ±350 mm lateral stations. Counter-rotating nominal 10×4.5 propellers are 70 mm ahead of the leading edge. The nominal plane-to-plane lateral disk gap is 446 mm. The nacelles are 209 mm long and up to 46 mm wide. These are aerodynamic envelopes. The design still needs mechanical mounting, wiring, spar and prop clearance detail. Inward top rotation is the intended installation, clockwise on the aircraft's left as seen from behind. Native props have opposite ReverseFlags. Check actual blade handedness against the motor installation. The old pusher is absent and the body tapers to a point at 860 mm. No new manufacturing STEP was created.

Use **303 mm from the nose**, or **37 mm behind the wing leading edge**, as the initial simulation balance. The neutral point from a linear fit of pitch moment against lift is 319.58 mm for the full geometry and 324.14 mm for the thin surfaces. The aerodynamic reference remains 307.366 mm. Calculating Xnp = Xref − chord × dCm/dCL gives 7.93% static margin at 303 mm for the full model. An assumed 8% target was rounded to a millimetre. This is a preliminary choice from three unpowered points at 0°, 2°, 4° and 15 m/s. Propwash, Reynolds number, actual construction and control rigging could change it. Keep the wing in place until the assembled mass moments are known.

Use the aircraft centerline, with FC center at 303 mm, both 70 g motor centers at 216.5 mm and 450 g battery center as follows. All stations in mm aft of nose. The remaining assembly includes everything else, including ESCs, mounts, props, servos and cables.

| Total mass | Remaining assembly | Battery for 340 mm remaining CG | 350 mm | 360 mm | 370 mm |
|---|---:|---:|---:|---:|---:|
| 2,000 g | 1,310 g | 222 | 193 | 164 | 135 |
| 2,200 g | 1,510 g | 206 | 172 | 139 | 105 |
| 2,400 g | 1,710 g | 189 | 151 | 113 | 75 |

Battery station = (303 × total grams − 140 × 216.5 − 100 × FC station − residual grams × residual station) / 450. The 360 mm residual station is an assumption. At 2.2 kg, moving the pack 10 mm moves the loaded CG 2.05 mm. A provisional 100–235 mm center adjustment range covers residual stations about 331–372 mm. Pack length, height, internal structure and forward taper constrain the usable range. The full-width external fuselage section begins around 92 mm, so the 139 mm position provides only 47 mm forward before the taper. Avoid committing to a fixed tray based on this estimate. If the measured aircraft is still tail-heavy with the pack at its forward fit limit, consider shifting the wing aft and repeat the aerodynamic and mass calculations. Moving the wing also moves the motors. Recompute with `python -m scripts.rev8_balance --arm 360 --fc 303`. [Mass moments](../reports/rev8/battery.csv) include mathematical solutions outside the fuselage.

## Control audit and solver limitations

The original STEP had separate ruddervator solids 37 and 38, about 39.6 mm in longitudinal extent and 163 mm projected lateral extent each. The native skinned V-tail uses trailing-edge controls from 8 to 91% of panel span with 35 to 59% local chord. This approximates the STEP. The two main-wing control regions are 200 × 52.3 mm with about 143 mm tip clearance. The [cut OpenVSP assembly](../models/rev8/REV8_cut.vsp3), [assembled STL](../models/rev8/REV8_cut.stl) and [individual parts](../models/rev8/parts/) use separate, capped meshes for each movable panel and remove its volume from the parent. The [inspection drawing](../reports/rev8/cutouts.png) shows the right wing and tail with their panels removed and the midspan travel sections. The offline viewer rotates all four panels around the [recorded hinge axes](../models/rev8/parts/hinges.json). Select Right wing or V-tail and toggle Show cutouts only.

The mechanical model assumes straight hinges through the control endpoints, 1 mm end gaps, a 0.8 mm neutral hinge gap and a 27 degree bevel on the moving leading edge. The modeled span lengths are 200 mm and 212.15 mm respectively. Boolean intersections with each fixed parent were empty at neutral and both extremes. The hinge frame bound x cos(limit) - |z| sin(limit) + 0.4 mm gives minimum axial clearances above 0.77 mm for ailerons through +/-20 degrees and 0.76 mm for ruddervators through +/-25 degrees. These are provisional rigid geometry checks. Hinge hardware, linkage, load deformation, manufacturing tolerances and gap aerodynamics remain unmodeled.

Keep REV8.vsp3 as the editable aerodynamic source. The clean solver tag key maps the four control tags to the four existing lifting panels. REV8_cut.vsp3 replaces the three native wing geometries with seven mesh objects and drops the obsolete control groups. Use it for mechanical inspection only. JSBSim uses the existing coefficient model. At 2.2 kg and 11 m/s IAS, the recorded 2.443 degree alpha gives Cm = -0.08314364 - 0.305 alpha = -0.09615 with alpha in radians. The -0.36 per radian pitch control term alone requires about -15.3 degrees before other moments. The simulation trims at -16.11 degrees. The geometric split does not recalibrate this result. Check tail incidence, neutral rigging and pitch derivatives before changing travel or CG.

Rebuild from the paired REV8.stl and REV8.vsp3 in the repository root environment with trimesh, scipy and manifold3d installed in addition to the plotting dependencies.

```powershell
python scripts/rev8_cut.py --vspscript experiments/runs/uav_rev7/tools/OpenVSP-3.57.1-win64/vspscript.exe
python scripts/rev8_view.py
```

The inherited +1/−1 aileron group gave nearly zero roll moment and a lift increment of 0.046 at 0° incidence in the solver sweep. After changing to +1/+1 on these reflected surfaces, 10° gave CMx 0.01510, CMz −0.00103 and ΔCL −0.00046. Keep the mirrored geometric convention distinct from physical servo directions. Tail group angles right/left +10°/−10° changed CMy by −0.0620 with negligible roll. +10°/+10° produced CMz −0.00386 and CMx 0.00209. Combined +15°/−5° and 10° aileron produced CMx 0.01614 and CMz −0.00303. [Aerodynamic cases](../reports/rev8/aerodynamics.csv) use solver axes. JSBSim uses the project's positive roll and negative rudder-to-yaw convention. Physical hinge and linkage travel remains unmeasured.

Windows displayed repeated vsploads.exe memory-write errors during the OpenVSP 3.57.1 runs. The parent process did not signal failure. The crash cause and affected load outputs could not be established. All 18 rows of CL, CD and three moment coefficients matched the final wake iteration of the corresponding .history files exactly. This is internal consistency only. Do not use sectional or structural loads from these runs. Sweep execution is opt-in. The saved polars are sufficient to regenerate the balance report without running OpenVSP. The full sweep includes the nacelles and body, excludes powered disks, and has a small residual asymmetric moment. The full geometry recorded lower drag than the thin model at 2°, so no drag saving was credited. The simulator uses an assumed CD0 of 0.041 including a 0.004 installation allowance above REV 7. Damping and high-angle behavior remain estimates. The [incidence sensitivity](../reports/rev8/cg_tail.csv) uses a linear 1.5× assumed effectiveness, not a new CFD incidence sweep. Tail incidence is unchanged.

## Performance

At 200 m MSL, 11 m/s indicated, lower 3S thrust model, 10 A simulation cap per motor. Input load uses static electrical estimates. The excess-power estimate uses full throttle thrust minus trim thrust times TAS divided by weight. It neglects transient and pitch effects.

| Aircraft | Throttle per motor | Tail trim | Total input | Estimated climb | Highest converged IAS |
|---|---:|---:|---:|---:|---:|
| REV 7 2.2 kg | 97.7% | −18.2° | 106 W | 0.08 m/s | 11.25 m/s |
| Twin 2.0 kg | 81.9% | −15.5° | 145 W | 1.30 m/s | 12.25 m/s |
| Twin 2.2 kg | 82.8% | −16.1° | 149 W | 1.13 m/s | 12.25 m/s |
| Twin 2.4 kg | 83.9% | −16.7° | 153 W | 0.97 m/s | 12.00 m/s |

All four held their exact airborne trim for 120 s in calm simulation. The upper speeds are solver results on a 0.25 m/s grid. At 2.2 kg the nominal model estimates 13.4 A combined, or 3.58 minutes per Ah with 80% capacity usable. A 450 g battery alone does not determine capacity. Static twin thrust is approximately 10.67 N in the lower scenario. At 11 m/s the twin gains throttle reserve but costs about 40% more estimated electrical power. See [trim and endurance](../reports/rev8/trim.csv), [force curves](../reports/rev8/forces.csv), [voltage and wash sensitivity](../reports/rev8/sensitivity.csv) and [REV 7 propulsion assumptions](UAV_REV7_SIMULATION.md). Wash sensitivity scales local dynamic pressure over two disk widths only. No coupled rotor wake, torque imbalance, discharge or thermal model is claimed.

For 2.2 kg and assumed CLmax 0.9–1.2, the equivalent 1 g stall estimate spans 7.8–9.1 m/s. At 25° bank and 11 m/s TAS a level turn would need about 26.5 m radius. The [bank and stall table](../reports/rev8/stall_turns.csv) is an analytic sensitivity. A 30 s bank-only command targeting 25° with fixed elevator and throttle lost 31.3 m. The aircraft requires coordinated energy control in turns. At 0.5 s after losing either motor the model yawed at about ±0.18 rad/s. The failure model removes thrust, with no additional stopped-prop drag. No sustained one-motor recovery was demonstrated. [Control and failure responses](../reports/rev8/response.csv) include independent +0.15 command steps. The inertia tensor is an estimate scaled from REV 7, removing the rear motor and adding two 90 g motor/mount assemblies including 20 g per mount. At 2.2 kg the diagonal is 0.288, 0.044 and 0.322 kg m². Battery position enters the balance calculation, while its distributed inertia is contained in the lumped airframe estimate.

## Simulation and retraining

Run from repository root in the project virtual environment. The model generator and performance study need no OpenVSP executables.

```powershell
python -m scripts.rev8
python -m scripts.rev8_balance
python -m scripts.rev8_view
python -m scripts.rev8_live
```

Open http://127.0.0.1:8787/ and click Fly. See the [3D mission studio and V-tail study](REV8_STUDIO.md). The local grid uses WGS84 coordinates. Drag fixes, edit MSL altitude, choose orbit radius, direction and laps, or specify a survey with pass count and twice-radius spacing. Use the JSON panel for import/export. Apply future edits keeps the active and already flown legs fixed. The demonstration starts at 200 m, uses calm JSBSim feedback, and takes no real vehicle inputs. [Example plan](../reports/rev8/demo.json) completed 1,802 m in 154.9 s with 5.42 m cross-track, 0.99 m altitude and 0.080 m/s IAS RMS from decimated telemetry. [Trace](../reports/rev8/demo_flight.jsonl) records north, east, MSL, IAS, roll, pitch, yaw, time, cross-track, left and right throttle. Playback rates depend on host throughput.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m scripts.train --config configs/training/rev8.json --run-dir experiments/runs/rev8_s80 --snapshot-stage S3_level_flight
python -m scripts.rev8_live --model experiments/runs/rev8_s80/final_model.zip
```

Start a fresh policy. The 40 inputs are the coordinate schema with UAV scaling, curvature scaled by 45 m and previous requested differential appended. Outputs are aileron, elevator, rudder, collective and differential. Collective maps to u in [0,1], then left/right = u ± differential × min(0.25,u,1−u). Both channels have lag and rate limiting. The reward adds differential, collective-cubed power proxy and tail saturation costs. Existing four-action checkpoints and embedded runtimes are incompatible with this policy. The training config uses 8 CPU workers, snapshots and detailed telemetry. S1 through S5 use 75, 120/160, 200, 300 and 360 s. S6 and S7 use length / 11 × 1.30, with a 13 m/s design speed, 25° bank and default 12 m acceptance. Require 90% completion on S6/S7. Select a passing checkpoint using validation performance and reserve fresh seeds for evaluation. Training has not been launched. The model is for simulation, with provisional CG, structural and handling limits.
