# JSBSim Aircraft Model Inventory and Audit (`A-002`)

**Status:** Completed (Phase 0 — **Human decision required before architecture freeze**, see §6)  
**JSBSim Version Audited:** `jsbsim==1.3.3` (Python wheel `jsbsim-1.3.3-cp311-cp311-win_amd64.whl`, JSBSim-ML v2.0, commit `66f7fafc07fe13e7ede9db20873030fed2881713`)

---

## 1. Bundled JSBSim Inventory (`jsbsim==1.3.3`)

Running `inventory_bundled_aircraft()` against `jsbsim.get_default_root_dir()/aircraft` yielded **60 directories**:

`737, 787-8, A320, A4, B17, B747, Boeing314, C130, Camel, Concorde, DHC6, F450, F4N, F80C, J246, J3Cub, L17, L410, MD11, OV10, Pterosaur, SGS, Short_S23, Shuttle, Submarine_Scout, T37, T38, X15, XB-70, ZLT-NT, ah1s, ball, ballx, blank, c172p, c172r, c172x, c182, c310, dr1, f104, f15, f16, f22, fokker100, fokker50, global5000, minisgs, mk82, p51d, pa28, paraglider, pc7, pogo-jsbsim, sgs126, sgs233, t6texan2, weather-balloon, wrightFlyer1903, x24b`

**Key inventory finding:**  
- **Rascal 110 is NOT bundled** in upstream `jsbsim==1.3.3`.
- **59 of 60** bundled models are full-scale manned aircraft, gliders, missiles/munitions, airships, balloons, or multirotors (`F450`).
- The only small RC-scale model bundled is `minisgs` (8 ft wingspan, 11.07 lbs empty), which is an **unpowered glider** (`<propulsion></propulsion>` empty -> no throttle channel) and fails `do_trim(1)`.

---

## 2. Detailed Candidate Audit

### 2.1 Candidate Summary Table

| Candidate | Source / Provenance | Bundled in `jsbsim 1.3.3`? | Scale / Mass / Span | Control Channels | Landing Gear (Takeoff?) | `do_trim(1)` in `jsbsim 1.3.3` | Sign Check | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Rascal 110 (ArduPilot)** | `ArduPilot/ardupilot` `Tools/autotest/aircraft/Rascal/Rascal.xml` (adapted from FlightGear) | No (external) | RC UAV: 9.17 ft (2.79 m) span, 13 lb empty + 1.5 lb tank | 4-ch (`ail`, `elev`, `rud`, `thr`) | Taildragger (`LEFT_MLG`, `RIGHT_MLG`, `TAIL_LG`) | **FAILED** (`udot`, `wdot`, `qdot`, `rdot` fail across 20–70 kts) | Blocked by trim failure | **Blocked** without custom trim / model fix (see §3.1) |
| **Rascal 110 (ThunderFly / Auterion)** | `ThunderFly-aerospace/FlightGear-Rascal` / `Auterion/FlightGear-Rascal` `Rascal110-JSBSim.xml` | No (external) | RC UAV: 9.17 ft span, 13 lb empty + 1.5 lb tank | 4-ch (`ail`, `elev`, `rud`, `thr`) | Taildragger | **FAILED** (`Sorry, udot doesn't appear to be trimmable` across 25–45 kts) | Blocked by trim failure | **Blocked** without custom trim / model fix (see §3.2) |
| **Skywalker X8** | `AOS55/Fixedwing-Airsim` `x8/x8.xml` (A. Quessy 2020, citing Gryte 2019 wind-tunnel model) | No (external; `electric800W.xml` missing/404) | Small UAV: 2.10 m span, 3.364 kg | 3-ch flying wing (elevons + throttle; **no rudder**) | **None** (`<ground_reactions>` commented out) | Not runnable without missing engine file | N/A | **Unsuitable** (missing rudder, missing gear, missing engine XML, XML typos) |
| **`minisgs`** | Bundled JSBSim (`Unknown`, 2003-01-01) | Yes | RC glider: 8.0 ft span, 11.07 lb | 3-ch + flaps (**no engine / no throttle**) | Bogeys at `(0,0,0)` | **FAILED** at `reset00.xml` | N/A | **Unsuitable** (unpowered glider) |
| **`c172p`** | Bundled JSBSim (FlightGear/JSBSim, v1.29 2013) | **Yes** | Manned GA: 35.8 ft span, 1500 lb empty + 180 lb pilot + 200 lb fuel | **4-ch** (`ail`, `elev`, `rud`, `thr`) + flaps | Tricycle (`NOSE` steerable 10°, `LEFT_MAIN`, `RIGHT_MAIN`) | **PASSED** (`75, 85, 90 kts`, `gamma=0°`; `reset00` ground trim `do_trim(2)` also passes) | **Verified** (`+ail -> +p`, `+elev -> -q`, `+rud -> -r`, `+thr -> +thrust`) | **Recommended Reference Model** (with explicit manned-scale caveat) |
| **`J3Cub`** | Bundled JSBSim (E. Hofman, Aeromatic 3.2.0, 2015, cites Du 2011 Cranfield thesis & USA-35B polar) | **Yes** | Manned GA: 35.25 ft span, 765 lb empty + 137.2 lb pilot | **4-ch** (`ail`, `elev`, `rud`, `thr`) | Taildragger | **PASSED** (`55, 65, 75 kts`, `gamma=0°`) | **Verified** (`+ail -> +p`, `+elev -> -q`, `+rud -> -r`) | **Strong Alternate Reference** (negative cruise $\alpha$ `-2.0°` at 65 kts due to 2° incidence) |
| **`c172x`** | Bundled JSBSim (T. Peden, 1999, cites Cessna 172P Manual & FAA TCDS 3A12) | **Yes** | Manned GA: 36.0 ft span, 1454 lb empty | **4-ch** + flaps | Tricycle | **PASSED** (`reset01`, 94.28 kts) | **Verified** | **Secondary** (has 80 lb asymmetric `PesticideBomb` pointmass at `y=144 in` -> `ail=-0.083` trim bias) |
| **`pa28` / `pc7` / `t6texan2`** | Bundled JSBSim | Yes | Manned GA / trainers | 4-ch | Tricycle | **FAILED** at tested ICs (`reset00` static / `wdot` trim fail) | N/A | **Not selected** |

---

## 3. Evidence & Diagnostics on Public RC/UAV Models

### 3.1 `ArduPilot/ardupilot` Rascal 110 (`Tools/autotest/aircraft/Rascal/Rascal.xml`)

Inspected directly from `https://raw.githubusercontent.com/ArduPilot/ardupilot/master/Tools/autotest/aircraft/Rascal/`:
- **Provenance & quality gaps:**
  - `<fileheader>` has placeholder strings: `<author> Author Name </author>`, `<filecreationdate> Creation Date </filecreationdate>`, `<version> Version </version>`.
  - `README.Rascal` explicitly warns: *"This information has not been updated for the Rascal, please ignore, we are still at pre-pre-pre-alpha with this model!"* followed by copied 1946 Piper J3 Cub handbook text.
  - `Engines/Zenoah_G-26A.xml` is named after a 26 cc gasoline engine, yet defines `<electric_engine name="electric_1mw"><power unit="WATTS"> 2207.27 </power></electric_engine>` while `Rascal.xml` still retains a 1.5 lb `<tank type="FUEL">`.
  - `Rascal.xml` line 531 includes `<input port="5505"/>`, causing JSBSim to attempt opening a Winsock TCP socket on every model load (`Creating input TCP socket on port 5505 / Could not bind to TCP input socket`).
  - `aerodynamics` includes a constant yaw bias `aero/coefficient/Cndi = 0.0007` (`Yaw_moment_due_to_tail_incidence`) and `18x8.xml` (`Aero-Matic v0.7`, `minpitch=30, maxpitch=30, ixx=0.00085`).
- **Observed `jsbsim==1.3.3` trim failure:**
  - Across `vc = 20, 25, 30, 35, 40, 45, 50, 60, 70 kts` at `h = 1000 ft, gamma = 0°` (and `h = 3000 ft, vc = 40 kts`), `fdm.do_trim(1)` (`tFull`) and `fdm.do_trim(0)` (`tLongitudinal`) **failed every attempt** (`_jsbsim.TrimFailureError: Trim Failed`).
  - At `vc = 40 kts`, debug output reported: `Angle of Attack: 0.15, wdot: 3.24e-01 (Failed); Throttle: 0.5, udot: -3.87 (Failed); Pitch Trim: -0.15, qdot: -1.10 (Failed); Rudder: -0.27, rdot: 1.92e-01 (Failed)`.
  - Dynamic stepping at `fcs/throttle-cmd-norm = 0.5` produced an extreme initial propulsion transient: `step 1: thrust=-0.000 lbs, rpm=76207.1` -> `step 2: thrust=1441.106 lbs, rpm=38351.0, udot=3193.8 ft/s^2` on a 14.5 lb airframe before settling to `thrust=2.492 lbs, rpm=5833.2` after 120 steps (1.0 s).

### 3.2 `ThunderFly-aerospace/FlightGear-Rascal` (`Rascal110-JSBSim.xml`)

- Replaces `Zenoah_G-26A.xml` with `Engines/Hacker-A60.xml` (`<brushless_dc_motor name="Hacker A60-5XS">`, `Kv=420, R=0.012, I0=2.40, Vmax=25.2`, JSBSim prints `Power Watts: 52980.5`), removes `<input port="5505"/>`, and adjusts landing gear spring constants (`20` / `10` lbs/ft).
- Retains the same aerodynamic model (`Author Name`, `Cndi = 0.0007`).
- `fdm.do_trim(1)` **failed at every tested airspeed (`25, 30, 35, 40, 45 kts`)** with `Sorry, udot doesn't appear to be trimmable` because JSBSim's `FGTrim` does not converge steady-state thrust for `<electric_engine>` / `<brushless_dc_motor>` starting from zero rotor angular velocity.

### 3.3 `AOS55/Fixedwing-Airsim` Skywalker X8 (`x8/x8.xml`)

- Cites Kristofer Gryte (2019) wind-tunnel aerodynamic identification (`2.10 m` span, `3.364 kg`).
- **Incompatible with project requirements:** (1) flying wing with **no rudder** (breaks the 4-channel `[aileron, elevator, rudder, throttle]` contract), (2) `<ground_reactions>` commented out (no takeoff capability), (3) `electric800W.xml` referenced in `x8.xml` is missing (HTTP 404) at the documented repo path, and (4) XML contains configuration defects (`<location mame="VRP">`, trailing `\`, and identical `+fcs/roll-sum` sign on left and right aileron channels).

---

## 4. Evidence on Bundled Reference Candidate: `c172p`

Reproduced by `scripts/audit_jsbsim_models.py` and `tests/unit/test_jsbsim_audit.py`:

- **File availability:** Bundled directly in `jsbsim==1.3.3` (`aircraft/c172p/c172p.xml`, `reset00.xml`, `reset01.xml`; `engine/eng_io320.xml`, `engine/prop_75in2f.xml`). Zero external downloads or XML edits required.
- **Configuration & provenance:** Cessna 172P 4-channel conventional high-wing aircraft (`wingarea = 174 ft^2`, `wingspan = 35.8 ft`, `chord = 4.9 ft`, `emptywt = 1500 lbs`, `Pilot = 180 lbs`, fuel = `200 lbs` across two wing tanks -> `1880 lbs` gross). Standard JSBSim public-domain model (`c172p.xml` v1.29, 2013-10-25).
- **Control-surface mappings and verified signs** (tested at `h=2000 ft, vc=85 kts, gamma=0°`):
  - `fcs/aileron-cmd-norm` $\in [-1, 1]$ -> left `[-20°, +15°]`, right opposite (`+0.2` cmd -> `p = +0.09536 rad/s` at `90 kts` / `+0.088 rad/s` family; positive roll right).
  - `fcs/elevator-cmd-norm` $\in [-1, 1]$ (summed with `fcs/pitch-trim-cmd-norm`) -> `[-28°, +23°]` (`+0.2` cmd -> `q = -0.14527 rad/s`; standard aerospace convention: positive trailing-edge down pitches nose down).
  - `fcs/rudder-cmd-norm` $\in [-1, 1]$ -> `[-16°, +16°]` (`+0.2` cmd -> `r = -0.01956 rad/s`; standard aerospace convention: positive trailing-edge left yaws nose left).
  - `fcs/throttle-cmd-norm` $\in [0, 1]$ (policy output `[-1, 1]` mapped monotonically to `[0, 1]`) -> piston engine `eng_io320` + `prop_75in2f` (`+0.2` cmd -> thrust rises `189.73 -> 191.21 lbs` in 0.1 s).
- **Trim verification (`do_trim(1)` full trim at `h=2000 ft, gamma=0°`):**
  - `vc = 75 kts`: `alpha = 3.35°`, `theta = 3.35°`, `ail = 0.0522`, `ptrim = 0.0043`, `rud = -0.0133`, `thr = 0.6006`, `thrust = 180.5 lbs`, 1s drift `|p,q,r| <= 1e-6 rad/s`.
  - `vc = 85 kts`: `alpha = 1.86°`, `theta = 1.86°`, `ail = 0.0419`, `ptrim = 0.0943`, `rud = -0.0078`, `thr = 0.6326`, `thrust = 189.7 lbs`, 1s drift `|p,q,r| <= 4e-6 rad/s`.
  - `vc = 90 kts`: `alpha = 1.28°`, `theta = 1.28°`, `ail = 0.0383`, `ptrim = 0.1302`, `rud = -0.0061`, `thr = 0.6545`, `thrust = 199.5 lbs`, 1s drift `|p,q,r| < 1e-6 rad/s`.
  - Ground trim (`do_trim(2)` at `reset00.xml`): `h_agl = 4.36 ft`, `vc = 0.00 kts`, `theta = 3.03°` — **passes** (supports future runway takeoff task).

---

## 5. Commands Run & Reproducible Test Evidence

```powershell
.\.venv\Scripts\python.exe scripts\audit_jsbsim_models.py
.\.venv\Scripts\python.exe -m pytest tests\unit\test_jsbsim_audit.py
```

All 3 tests in `tests/unit/test_jsbsim_audit.py` pass (`jsbsim==1.3.3`).

---

## 6. Limitations & Recommendation (Requires Human Sign-Off)

1. **`c172p` is a full-scale manned general-aviation aircraft, NOT a small UAV.** Per `PROJECT_PLAN.md` §4.3 (*"If a representative small electric fixed-wing UAV model is unavailable, use a documented reference aircraft for the research environment and explicitly limit claims to that model. Do not relabel a generic or manned aircraft model as a validated small-UAV model."*), all dynamics, airspeeds (`65–95 kts`), turning radii, and waypoint scales must be explicitly scoped to the `c172p` JSBSim reference model unless an alternative UAV model is selected.
2. **Note on `c172p` elevator trim convention:** `do_trim(1)` populates `fcs/pitch-trim-cmd-norm` (e.g., `0.0943` at `85 kts`) while leaving `fcs/elevator-cmd-norm = 0.0`. For direct policy control, either `pitch-trim-cmd-norm` is fixed at the trim value (or `0.0` so the policy learns trim directly) — this interface detail will be frozen in `A-005`.
3. **Human decision needed before `A-003` / architecture freeze:**
   - **Option A (Recommended):** Adopt **`c172p`** (bundled in `jsbsim==1.3.3`) as the fixed reference aircraft model and explicitly limit dynamics claims to `c172p` (per `PROJECT_PLAN.md` §4.3).
   - **Option B:** Adopt **`J3Cub`** (bundled, explicit Cranfield thesis + USA-35B airfoil provenance, lighter 765 lb taildragger, trims cleanly at `65 kts`).
   - **Option C:** Commit to **Rascal 110** by introducing a documented custom numerical trim/warm-start procedure (and replacing/fixing the propulsion model or accepting non-`FGTrim` initialization), which requires an explicit ADR because out-of-the-box `do_trim()` fails.
