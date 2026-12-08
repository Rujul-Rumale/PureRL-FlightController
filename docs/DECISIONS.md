# Architecture and Project Decisions (`docs/DECISIONS.md`)

All deviations, selections, and scope boundaries affecting simulator fidelity, aircraft model, RL stack, or embedded export are recorded here per `AGENTS.md`.

---

## ADR-001: Reference Aircraft Model Selection (`A-002`) — **APPROVED (Option A: `c172p`)**

- **Date:** 2026-12-03
- **Human Sign-Off:** Approved Option 1 (`c172p` bundled reference aircraft for the primary study, then retune on a custom aircraft model after the primary project completes).
- **Context:** `PROJECT_PLAN.md` §4.3 instructs auditing bundled JSBSim aircraft and the Rascal 110 candidate before selecting one fixed aircraft model.
- **Observed Evidence:**
  1. `jsbsim==1.3.3` bundles 60 aircraft directories, none of which is `Rascal 110`. The only bundled small RC aircraft (`minisgs`) is an unpowered glider (`<propulsion/>` empty) that fails `do_trim(1)`.
  2. External `Rascal 110` XMLs (`ArduPilot/ardupilot` and `ThunderFly-aerospace/FlightGear-Rascal`) both **fail `jsbsim.FGFDMExec.do_trim(1)`** (`TrimFailureError`) across tested cruise speeds (`20–70 kts`), contain placeholder `fileheader` metadata (`Author Name`), and exhibit propulsion initialization issues (`1,441 lb` step-2 thrust spike on `ArduPilot` `Zenoah_G-26A` electric engine; `udot` non-trimmable on `Hacker-A60` BLDC).
  3. External `Skywalker X8` (`AOS55/Fixedwing-Airsim`) lacks a rudder (incompatible with the 4-channel control contract), has commented-out landing gear, and is missing its referenced `electric800W.xml` engine file.
  4. Bundled **`c172p`** loads cleanly with zero external files, supports all 4 required control channels (`aileron`, `elevator`, `rudder`, `throttle`) plus landing gear for the later takeoff task, trims cleanly via `do_trim(1)` with `< 4e-6 rad/s` 1-second drift, and passes control-surface sign tests.
- **Decision:**
  - Lock **`c172p`** (bundled in `jsbsim==1.3.3`) as the fixed aircraft model for Phases 1–5 (`A-003` through `A-015`).
  - Keep all physical parameters of `c172p` (mass, CG, inertia, geometry, aerodynamics, propulsion) strictly fixed throughout the initial study.
  - Explicitly limit all dynamics, airspeed, and spatial-scale claims to the `c172p` JSBSim reference model (never relabel it as a small UAV). Retuning onto a custom UAV model is deferred to a separate follow-on phase after primary completion.

---

## ADR-002: Tiny MLP Architecture & ESP-DL Export Viability (`A-011` Spike)

- **Date:** 2026-12-03
- **Context:** Verify whether the intended compact actor MLP (`Gemm` + `ReLU`/`Tanh`, output `Tanh`) can be quantized and exported for `esp32s3` via `esp-ppq`.
- **Observed Evidence:** `esp-ppq==1.3.15` successfully quantized and exported a 2-hidden-layer `16 -> 64 -> 64 -> 4` MLP (`5,508` parameters) to `.espdl` (`9,456` bytes `ReLU` INT8, `19,296` bytes `ReLU` INT16, `10,912` bytes `Tanh` INT8, `28,672` bytes `Tanh` INT16) with host PPQ simulated max abs error `< 0.046` (`INT8`, mean `< 0.0031`) and `< 0.0007` (`INT16`).
- **Decision:** Keep the `2 × 64` MLP with `Tanh` or `ReLU` hidden layers and `Tanh` output head as the baseline candidate architecture. Defer ESP-IDF C++ target compilation (`A-014`) and full test-vector parity (`A-012`) to Phase 5 after installing ESP-IDF.
