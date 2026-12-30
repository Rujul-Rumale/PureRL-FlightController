# REV 7 provisional simulation

The repository now includes runnable JSBSim six-degree-of-freedom models for the 2.2 kg REV 7 with A2212 920 KV motor, 1045 propeller, Clark Y wing at 2 degrees incidence, proposed 200 mm ailerons, and a mixed V-tail. Both battery cases default to the lower thrust scenario. These engineering estimates support simulation development. They require aircraft measurements and aerodynamic validation before predicting real flight performance.

## Run

From the repository root with dependencies installed, generate the aircraft files and run the flight checks.

```powershell
python -m scripts.build_uav_rev7_sim
python -m scripts.simulate_uav_rev7 --duration 120
```

The checked-in XML files can be used directly. Regenerate them after changing the propulsion assumptions or builder coefficients. Model paths in the aircraft JSON files resolve relative to the JSON file, making the models portable to another machine.

Outputs go to `experiments/runs/uav_rev7/simulation`. The directory contains `thrust_curves.png`, `thrust_curves.csv`, `flight_checks.png`, `3S_flight.csv`, `4S_flight.csv` and `summary.json`. Curve CSVs cover 0–100% throttle in 5% increments and 0–25 m/s in 0.25 m/s increments, including estimated current and electrical power. The XML force tables cover forward speeds through 100 m/s, while the configured flight envelope stops at 25 m/s.

Use the UAV through the normal Gym interface for the supplied attitude and straight-flight exercises.

```python
from src.envs.fixed_wing_env import FixedWingEnv

env = FixedWingEnv(
    aircraft_config_path="configs/aircraft/uav_rev7_3s.json",
    stages_config_path="configs/environment/uav_rev7.json",
)
observation, info = env.reset(seed=7)
```

Use `uav_rev7_4s.json` for the second battery case. The adapter initializes a level-flight trim at 11 m/s and 100 m altitude. The UAV trim solver solves longitudinal acceleration and pitch acceleration for angle of attack, elevator command and throttle. It reports failure if no converged balance is found within the assumed limits. The supplied stage file uses modest attitude disturbances. Existing C172 navigation curricula and trained policies contain speeds and route assumptions that need adaptation before UAV training across those missions. The demonstration uses a simple feedback controller.

## Propulsion derivation

The 3S reference is the manufacturer's 11.1 V A2212 920 KV / 1045 table at 50%, 75% and 100% throttle, giving 210, 420 and 680 gf with 1.8, 5.2 and 10 A. Piecewise linear interpolation connects the measured points. A quadratic continuation below 50% connects to zero throttle. The source does not establish the actual ESC starting threshold. [Motor manual](https://m.media-amazon.com/images/I/71nvwCWKsIL.pdf#page=1)

A similar APC 10x4.5 MR computed propeller curve supplies the advance-ratio trend. Seven selected points at 7000 RPM are stored in `data/propulsion/apc_10x45mr_reference.json`. The source defines J = V/(nD), T = Ct rho n² D⁴ and shaft power = Cp rho n³ D⁵. This propeller is an analogue for the user's unspecified 1045 blade geometry. [APC data](https://www.apcprop.com/files/PER3_10x45MR.dat)

At each throttle, the reference static thrust determines an equivalent loaded RPM using Ct at zero advance ratio. Voltage scales that RPM, with an additional limit derived from shaft power and the motor's unloaded KV speed. A 65% motor efficiency and 10 A input-current cap are assumptions. The 10 A cap is a simulation limiter, not a verified electrical or thermal rating. Input power scales approximately with voltage cubed before reaching that cap. Current and power outputs retain the estimated static electrical load as conservative consumption estimates as speed increases. Battery discharge, voltage sag, temperature and ESC protection are unmodeled.

The central curve applies the inferred RPM and interpolated Ct(J). The lower curve multiplies positive thrust by 0.8. The 4S lower case applies another factor of 0.85, giving 0.68 of central thrust. The factors are chosen sensitivity cases, with no statistical confidence interpretation. There are no measured 4S points for this combination. Equivalent loaded RPM is held constant with speed, omitting the possible gain from motor unloading. Beyond positive thrust, an assumed windmilling disk drag coefficient of 0.08 is blended in. Negative thrust in the curves represents this drag.

JSBSim uses generated two-dimensional throttle/airspeed force tables and scales them by local density relative to sea-level density. This approximation holds table RPM fixed with altitude. `EstimatedPropulsionMap` additionally allows explicit voltage and density inputs for analysis. The flight configs use fixed nominal voltages of 11.1 and 14.8 V. Total aircraft mass remains 2.2 kg in both cases.

`StaticPropulsionMap` continues to expose only the measured interval. `EstimatedPropulsionMap` is the explicit full-range estimate. Neither class overwrites the original bench values.

## Aerodynamic and mass assumptions

| Quantity | Value or basis |
|---|---|
| Mass | User-provided 2.2 kg |
| Wing area, span, chord | 0.478258 m², 2.286003 m, 0.209211446 m |
| CG in OpenVSP coordinates | X = 0.307366 m, Y = 0, Z = 0.005 m, provisional |
| Ixx, Iyy, Izz | Assumed 0.28, 0.07, 0.34 kg m², products zero |
| Lift near the analysis range | Neutral-tail VSPAERO values at 0 and 4 degrees, with an assumed full-angle extension |
| Pitch moment | Approximately -0.091914 - 0.413 alpha - 0.36 delta_e at the provisional CG, angles in radians |
| Additional drag | Baseline CD = 0.037 includes an assumed 0.015 allowance beyond the approximately 0.022 lifting-surface baseline |
| Remaining drag | 0.03 CL² + 0.06 delta_e² + 1.2 sin²(alpha), assumed extensions |
| Aileron authority | Assumed roll coefficient 0.042 per normalized command |
| Damping | Assumed Clp = -0.5, Cmq = -5, Cnr = -0.08 |
| Lateral stability | Assumed Clbeta = -0.03, Cnbeta = 0.07, CYbeta = -0.3 |
| Tail travel | Assumed 25 degrees per surface, with elevator/rudder mixing and individual saturation |
| Thrust location | X = 0.8965 m, Y = 0, Z = 0.027 m, includes thrust-offset pitching moment |

The earlier neutral and tail-deflection VSPAERO sweeps support the local lift and pitch terms. Full-airframe CFD convergence remains unresolved. The assumed drag, damping, inertia and stall behavior complete a runnable surrogate. Its stall behavior, launch capability, gust response and control authority are unvalidated. Ground contact and takeoff are outside this model's current airborne initialization.

## Results from the lower scenario

Both 3S and 4S completed 120 seconds at 11 m/s with simple altitude, pitch, roll and speed feedback after initial 5 degree roll and 2 degree pitch offsets. Neither crossed the configured flight-envelope limits. Trim throttle was approximately 97.1% for 3S and 72.3% for 4S. Tail pitch trim was approximately -18.2 degrees. The large trim deflection consumes some available pitch and yaw authority through the shared tail travel.

The coarse speed sweep converged at 9, 10 and 11 m/s for 3S and at 9, 10, 11 and 12 m/s for 4S. Higher tested speeds did not converge within the assumed limits. A solver failure alone does not prove a physical maximum speed. The 9 m/s solution requires approximately 24 degrees tail travel and uses extrapolated lift coefficients, so it is not a demonstrated stall margin or recommended flight speed.

The low 3S power reserve at 11 m/s is the main result to carry into further simulation. Real-aircraft feasibility still depends strongly on propeller performance in forward flight, drag, loaded CG, actual inertia and tail travel.

Verification covers the full estimated throttle range, finite and monotonic speed trends, measured/estimated data separation, both UAV trims and control signs, the normal Gym reset/step path, and the existing C172 adapter checks. Eleven tests passed.
