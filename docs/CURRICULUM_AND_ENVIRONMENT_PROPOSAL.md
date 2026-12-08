# Proposed Curriculum, Sensor Model, and Environment Progression

**Status:** Approved baseline curriculum & COTS sensor variation (`cots_esp32s3_v1`)  
**References:** `PROJECT_PLAN.md` (§4.4, §4.5, §5.2, §5.3) and `AGENTS.md` (Mandatory Engineering Rules)

---

## 1. Curriculum Design Principles

1. **Single shared policy:** One compact continuous-action MLP policy with normalized outputs $a = [a_{\text{ail}}, a_{\text{elev}}, a_{\text{rud}}, a_{\text{thr}}] \in [-1, 1]^4$ conditioned on explicit task/reference observations (no task-specific controllers, no hidden PID controller in the neural path).
2. **Explicit task separation:**
   - **Attitude stabilisation** (Stage 1) is *not* level flight.
   - **Straight flight / ground-track keeping** (Stage 2) regulates cross-track error $e_{\text{ct}}$ and ground-track error $e_\chi$ while allowing altitude to vary; nose heading $\psi$ and ground track $\chi$ are explicitly distinguished (crucial under crosswind crabbing).
   - **Level flight** (Stage 3) regulates altitude $h$ and vertical speed $\dot{h}$ (with airspeed $V_a$), distinct from directional track keeping.
3. **Explicit environmental separation:**
   - **Aircraft physics remain strictly fixed** throughout the initial study: fixed mass, CG, inertia, geometry, aerodynamics, propulsion, and actuator limits/rate/lag/delay. No physical-parameter domain randomisation.
   - **Disturbance ladder:** `Calm Air` $\rightarrow$ `Bounded Steady Wind (including crosswind)` $\rightarrow$ `Bounded Isolated Gusts`. Gusts are **strictly gated** behind passing the straight-track gate in calm air and bounded steady wind.
4. **Anti-forgetting task mixing:** When advancing to Stage $k$, episodes are sampled as a mixture of the new stage (e.g., 60–70%) and previously passed stages (30–40%) via explicit episode/task selection, rather than treating PPO's on-policy rollout buffer as persistent replay.

---

## 2. Proposed 8-Stage Curriculum & Measurable Promotion Gates

*Note: Exact numerical thresholds below are calibrated for a `c172p`-scale reference aircraft (cruise $V_{\text{trim}} \approx 85\text{ kts} \approx 43.7\text{ m/s}$, stall $\approx 47\text{ kts} \approx 24\text{ m/s}$). If a smaller aircraft model is selected instead, linear distance/speed scales must be rescaled accordingly before architecture freeze.*

| Stage | Task Name | Controlled Targets / References | Environment Allowed | Key Metrics Evaluated | Proposed Promotion Gate (across $\ge 3$ dev/val seeds, 20 eval episodes/seed) |
|---|---|---|---|---|---|
| **S1** | **Attitude stabilisation** | Step/randomised $\phi_{\text{ref}} \in [-30^\circ, 30^\circ]$, $\theta_{\text{ref}} \in [-12^\circ, 12^\circ]$; rate damping $p,q,r$ | Calm air; safe airborne IC offsets ($\Delta \phi \le \pm 35^\circ$, $\Delta \theta \le \pm 15^\circ$, $\Delta V_a \le \pm 10\%$) | Roll/pitch RMSE, settling time, overshoot, envelope violation rate, action total variation | Episode survival $\ge 98\%$; roll RMSE $\le 3.0^\circ$, pitch RMSE $\le 2.0^\circ$ in steady phase; 0 NaN/envelope crashes |
| **S2a** | **Straight ground-track keeping (calm)** | Straight 2D ground-track ray $(p_0, \chi_{\text{ref}})$; altitude unconstrained within safe band $[300\text{ m}, 1000\text{ m}]$ | Calm air; randomised initial heading offset $\Delta \chi_0 \in [-45^\circ, 45^\circ]$ and lateral offset $\Delta y_0 \in [-100\text{ m}, 100\text{ m}]$ | Cross-track error ($e_{\text{ct}}$ RMS, max), ground-track error $e_\chi$, along-track progress, heading $\psi$ vs. track $\chi$ | Survival $\ge 98\%$; steady-state $e_{\text{ct}}$ RMS $\le 10\text{ m}$, $|e_\chi|$ RMS $\le 3^\circ$ over final 30 s of 60 s episode |
| **S2b** | **Straight ground-track keeping (steady wind) — GUST GATE** | Same straight ground-track target $(p_0, \chi_{\text{ref}})$ | **Bounded steady wind:** speed $W \in [0, 8]\text{ m/s}$ ($\approx 15.5\text{ kts}$, $\le 20\%$ of cruise), all azimuths $0^\circ$–$360^\circ$ (head, tail, crosswind) | $e_{\text{ct}}$ RMS/95th/max, $e_\chi$ RMS, **crab angle** $(\psi - \chi)$ reported separately from $e_\chi$, airspeed/altitude bounds, envelope violations | **MANDATORY GUST GATE:** Survival $\ge 95\%$ across full steady-wind grid; steady $e_{\text{ct}}$ RMS $\le 15\text{ m}$, max $|e_{\text{ct}}| \le 40\text{ m}$, $|e_\chi|$ RMS $\le 4^\circ$, 0 stall/ground violations |
| **S3** | **Level flight (altitude & airspeed regulation)** | Constant $h_{\text{ref}}$, $\dot{h}_{\text{ref}} = 0$, $V_{a,\text{ref}}$ around trim; track hold maintained | Calm air, then bounded steady wind ($W \le 8\text{ m/s}$) | Altitude RMSE, $|\dot{h}|$ RMS, airspeed RMSE, pitch/throttle effort | Survival $\ge 95\%$; altitude RMSE $\le 5\text{ m}$, airspeed RMSE $\le 1.5\text{ m/s}$ ($\approx 3\text{ kts}$), S2b retention $\le 10\%$ degradation |
| **S4** | **Heading, altitude & airspeed commands** | Simultaneous step changes in $\chi_{\text{ref}}$ (or $\psi_{\text{ref}}$), $h_{\text{ref}} \pm 60\text{ m}$, $V_{a,\text{ref}} \in [75, 95]\text{ kts}$ | Bounded steady wind ($W \le 8\text{ m/s}$) | Step settling time, overshoot, cross-coupling error during altitude/speed changes | Survival $\ge 95\%$; steady track/alt/speed errors within S2b/S3 bounds after 15 s settling |
| **S5** | **Coordinated turns** | Banked turn rate / heading change with $\Delta h \approx 0$, $\Delta V_a \approx 0$, bounded sideslip $\beta$ | Steady wind first, then **bounded gusts** (once S2b + S5 steady-wind pass) | Sideslip $\|\beta\|$ RMS/max, altitude loss in turn, airspeed drop, turn-rate/bank tracking | Survival $\ge 95\%$; $\|\beta\|$ RMS $\le 3^\circ$, altitude error $\le 8\text{ m}$ during $90^\circ$/$180^\circ$ turns |
| **S6** | **Geometric trajectory tracking** | Procedural curves: straight segments, orbits/circles ($R \in [250, 500]\text{ m}$), ovals/racetracks, rectangles, figure-eights, S-curves (held-out shapes reserved for test) | Steady wind + bounded gusts (S2b gate passed) | Along-track progress, $e_{\text{ct}}$ RMS/95th/max, curvature tracking, altitude/speed hold | Survival $\ge 95\%$; $e_{\text{ct}}$ RMS $\le 20\text{ m}$ on training/val geometries; S1–S5 retention verified |
| **S7** | **Waypoint navigation** | Ordered 3D local-NED waypoints with acceptance radius $R_{\text{wp}}$ (e.g., $50\text{ m}$) and explicit sequential transition logic | Steady wind + bounded gusts | Route completion rate, waypoint acceptance rate, $e_{\text{ct}}$ between legs, control effort | Route completion $\ge 95\%$ on validation waypoint sequences; held-out waypoint routes untouched until final eval |
| **S8** | **Takeoff task (deferred)** | Runway ground roll, nosewheel steering, rotation at $V_R \approx 55\text{ kts}$, liftoff, and climb to safe AGL ($150\text{ m}$) | Calm air -> bounded head/crosswind | Runway lateral deviation, pitch rotation rate, tail-strike / wing-strike rate, climb-out airspeed | Evaluated separately after S1–S7 airborne policy & actuator model are validated; phase-specific resets permitted if needed |

---

## 3. Gust Profile Specification (Enabled Only After Stage S2b Gate Passes)

Per `PROJECT_PLAN.md` §5.3, do not enable stochastic turbulence (Dryden/von Kármán) in the initial study. Instead, use **explicit, parameterised isolated gusts** injected via JSBSim wind NED properties:

- **Profile shape:** Smooth `1 - cosine` discrete gust pulse on horizontal ($N, E$) and/or vertical ($D$) wind components:
  $$w_{\text{gust}}(t) = \begin{cases} \frac{A_g}{2}\left(1 - \cos\left(\frac{2\pi (t - t_0)}{T_g}\right)\right), & t_0 \le t \le t_0 + T_g \\ 0, & \text{otherwise} \end{cases}$$
- **Proposed parameter bounds (for human approval):**
  - Lateral/longitudinal gust amplitude $A_{g,h} \in [2.0, 6.0]\text{ m/s}$ (isolated discrete pulses on top of steady wind $W \le 8\text{ m/s}$, keeping total instantaneous wind $\le 12\text{ m/s}$).
  - Vertical gust amplitude $A_{g,v} \in [-2.5, 2.5]\text{ m/s}$.
  - Gust duration $T_g \in [2.0, 6.0]\text{ s}$; onset time $t_0$ sampled after initial settle window.
- **Gust evaluation metrics:** Peak cross-track deviation, peak roll/pitch rate excursion, recovery time back inside tracking tolerance, and envelope violation rate.

---

## 4. Representative COTS Sensor Suite & Datasheet Specifications

Because no physical flight-controller board exists, the simulator sensor abstraction must trace noise/error/update-rate assumptions to real COTS sensors compatible with an ESP32-S3 autopilot stack. **No datasheet values are fabricated; unretrieved sub-specifications are explicitly flagged as gaps.**

| Measurement | Representative COTS Sensor | Primary Datasheet Specifications Verified | Statistical Nature Preserved | Nominal Update Rate | Identified Gaps / Unverified Specs |
|---|---|---|---|---|---|
| **Angular rates ($p,q,r$) & Specific force ($a_x,a_y,a_z$)** | **TDK InvenSense ICM-42688-P** (6-axis MEMS IMU) | Gyro noise density: `2.8 mdps/sqrt(Hz)` (Low-Noise mode); Gyro ZRO initial tol: `±0.5 °/s` (25 °C); Gyro sensitivity tol: `±0.5%`; Accel noise density: `65 µg/sqrt(Hz)` (X/Y), `70 µg/sqrt(Hz)` (Z); Accel zero-g tol: `±20 mg`; Accel sensitivity tol: `±0.5%`; 16-bit ADC output (selectable gyro FSR up to `±2000 dps`, accel `±2g`–`±16g`); ODR up to `32 kHz`. | Noise densities are **typical** spectral densities ($\sigma_{\text{step}} = \text{ND} \cdot \sqrt{f_{\text{BW}}}$); ZRO/zero-g/sensitivity are **initial tolerances at 25 °C** (per-episode constant bias bounded within tolerance, not Gaussian $\sigma$). | `200 Hz` (downsampled/filtered from high ODR) | Temperature drift over flight, vibration rectification, and Allan-variance bias instability require full PDF extraction if thermal drift is later modeled (not planned for initial fixed-temp study). |
| **Barometric altitude ($h_{\text{baro}}$)** | **Bosch Sensortec BMP390** | Pressure RMS noise: down to `0.02 Pa RMS` (highest-res mode); Relative accuracy: typically `±0.03 hPa` (`±3 Pa`, approx. `±20` to `±25 cm`). | `0.02 Pa` is **RMS** noise; `±0.03 hPa` is **typical** relative accuracy. | `50 Hz` (typical autopilot baro polling) | Full BMP390 datasheet PDF needed to verify exact ODR at ultra-high-resolution oversampling and absolute pressure accuracy (`±0.5 hPa` typical not yet confirmed from primary PDF). |
| **Indicated airspeed ($V_{\text{IAS}}$ via Pitot $\Delta P$)** | **Sensirion SDP33** (`±1500 Pa` range) *(Note: SDP31 `±500 Pa` is insufficient for `c172p` cruise $q \approx 1170\text{ Pa}$)* | Differential pressure range: `±1500 Pa`; Accuracy: `3%` to `6%` of measured value (variant-dependent; `SDP31` `±500 Pa` has `3%` span accuracy and `<0.02 Pa` noise floor). | Span accuracy is **bounded % of measured reading** (scale/calibration error), distinct from random white noise. | `50 Hz`–`100 Hz` | Exact zero-point offset (`Pa`), noise floor (`Pa`), and max I2C sample rate for the specific `SDP33` variant require primary Sensirion datasheet PDF verification before `A-006`. |
| **GNSS position & ground velocity ($p_N, p_E, v_N, v_E$)** | **u-blox MAX-M10S** (or `NEO-M9N`) | Horizontal position accuracy: `1.5 m CEP` (concurrent GNSS); Velocity accuracy: `0.05 m/s` (50% at `30 m/s` dynamic); Max update rate: `10 Hz` default multi-constellation (up to `20 Hz` on MAX-M10S; `25 Hz` on NEO-M9N). | **CEP / 50% percentile** (NOT $1\sigma$ Gaussian; for isotropic 2D Gaussian, $\text{CEP} \approx 1.1774 \sigma$). | `10 Hz` (held zero-order between GNSS updates in 50 Hz control loop) | Vertical position accuracy, GNSS fix latency/transport delay, and vertical velocity accuracy require full u-blox integration manual/datasheet check. |
| **Magnetic heading / field** | **PNI RM3100** (or Bosch BMM150) | `RM3100`: Cycle Count 100 -> `~26 nT` resolution, `~20 nT` noise; Cycle Count 200 -> `~13 nT` resolution, `~15 nT` noise, `~147 Hz` max 3-axis ODR (`534 Hz` at CC=50). (`BMM150`: `~0.3 µT` res, `0.3–1.4 µT` noise, `≤30 Hz` ODR). | Noise figures are **typical RMS** per cycle-count setting. | `50 Hz` (CC=100–200) | Vehicle hard-iron/soft-iron interference and AHRS/EKF attitude estimation error (which fuses gyro/accel/mag/GNSS) are system-level, not raw sensor datasheet numbers. |

### Critical Sensor Architecture Question for Human Review

In `PROJECT_PLAN.md` §4.1 & §4.4, the policy observes **state estimates** ($\phi, \theta$, rates $p,q,r$, sideslip, airspeed, altitude, vertical speed, heading/track). Because a physical autopilot runs an AHRS/EKF between raw IMU/baro/GNSS and the flight controller, we must freeze one of two clean conventions in `A-005`:
1. **Filtered-state observation with datasheet-grounded effective noise + sensor rate/latency:** Raw IMU/baro/Pitot/GNSS measurements are corrupted per datasheet tolerances and fused (or passed through a documented complementary/EKF observer or explicit delayed/quantized measurement model) so the policy never sees uncorrupted oracle state.
2. **Direct sensor + minimal attitude-estimator baseline:** Explicitly document the attitude estimation error budget from the IMU+GNSS specs alongside raw gyro/baro/Pitot/GNSS update rates (`200 Hz` IMU, `50 Hz` baro/airspeed, `10 Hz` GNSS).

---

## 5. Safe Initial-Condition & Fixed-Aircraft Policy

- **Fixed Aircraft:** All XML parameters (mass, CG, inertia, aero tables, engine, propeller) remain **100% locked** across training, validation, and held-out test sets.
- **Initial-Condition Perturbations (Airborne Stages S1–S7):** Sampled strictly inside safe recoverable margins around trim (e.g., $|\phi_0| \le 35^\circ$, $|\theta_0 - \theta_{\text{trim}}| \le 12^\circ$, $|V_{a,0} - V_{\text{trim}}| \le 10\%$, $h_0 \ge 500\text{ m}$ AGL) so episodes never start post-stall or unrecoverable.
- **Frozen Evaluation Protocol:** Training, validation, and held-out test scenario seeds/wind-gust manifests will be partitioned and committed before final multi-seed training begins.
