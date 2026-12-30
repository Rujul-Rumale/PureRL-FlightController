# Claim-to-Artifact Traceability Matrix (`reports/claims.md`)

Every quantitative metric and comparative/causal claim appearing in `reports/paper_draft/paper_revised.tex` is mapped below to its exact version-controlled JSON/CSV artifact, config, seed range, and git commit. Any mechanism not directly verified by an ablation is explicitly labeled `[Hypothesis]` in the paper text and below.

---

## 1. Platform Geometry, Drag Provenance, Stall, & Trim (`Section III`, `Appendices A & D`)

| Claim in `paper_revised.tex` | Exact Value(s) | Artifact / Source Path & Key | Verification Note |
|---|---|---|---|
| REV8 mass, span, wing area, cruise speed, 1g stall @ 200m | `2.2 kg`, `2.286 m`, `0.4783 m^2`, `11.0 m/s IAS`, `Vs = 8.456 m/s TAS` (`8.375 m/s` SL) | `configs/aircraft/rev8_22.json`, `models/aircraft/rev8_22/rev8_22.xml`, `configs/evaluation/rev8_frozen_test_suite_v3.json` (`stall_speed_1g_200m_mps: 8.456`) | Checked directly in code & configs |
| Longitudinal CG / RP / SM, `CD0=0.041` drag (`2.091 N` vs VSPAERO `1.016 N` / `1.005 N`) | `X_rp=307.4 mm`, `X_cg=303.0 mm`, `SM=7.93%`, `CD0=0.041`, `D=2.0914 N` vs `1.016/1.0052 N` | `reports/stage1_diagnosis.md`, `experiments/runs/rev8_goal_v2/propulsion_reconciled.json` (`jsbsim_static_current_rev8_22[3]`) | Reconciled in App. A & Sec. V.F |
| Hard termination envelope | `min_tas=8.0`, `max_tas=16.0`, `max_roll=45°`, `max_pitch=25°`, `max_alt_dev=30 m`, `max_ct=100 m`, `min_agl=15 m`, `max_rate=2.0 rad/s` | `configs/aircraft/rev8_22.json` (`envelope_limits`, `tracking_limits`), verified vs `FixedWingEnv` | Checked directly |
| Viterna-Corrigan post-stall model & pre-trim wind | `AR=10.927`, `CD_90=1.307`, `alpha in [-6°, +8°]` invariant to 6 digits | `models/aircraft/rev8_22/rev8_22.xml`, `reports/audit.md` (`phase1_post_stall_rerun.json`), `tests/unit/` | Passed unit invariance checks |
| 84-pt OEI trim sweep & 11 m/s V-tail trim | `V >= 10.5 m/s` (`96-100%` thr, `22.0°-24.7°` tail); cruise trim `-16.11°` (`-0.6444`), `tau_e = 0.667 / 0.78` | `experiments/runs/rev8_goal_v2/phase1_audit.json` (`oei_trim_grid`), `tail_incidence_recomputed.json` | Derived from `reports/rev8/cg_tail.csv` (`elev/inc = 1.500`) |
| Propulsion reconciliation (`148.74 W / 19.0 min` vs `53.38 W / 53.0 min` vs `44.78 W / 63.2 min` vs `33.05 W / 85.7 min`) | `47.175 Wh` usable (`3S 5Ah`, `85% DoD`, `eta_m=0.78`) | `experiments/runs/rev8_goal_v2/propulsion_reconciled.json` | Exact BEMT balance on `propulsion_empirical.json` UIUC polars |

---

## 2. Classical Baseline Tuning (`Section IV.A`)

| Claim in `paper_revised.tex` | Exact Value(s) | Artifact / Source Path & Key | Config & Seed Metadata |
|---|---|---|---|
| `L1_TECS` training tuning (12-candidate grid, `cand_id=9`) | `T_L1=11.0 s`, `zeta=0.75`, `w_V=1.5`; training CT `3.109 m -> 1.432 m`, min margin `+0.194 -> +0.804 m/s` | `experiments/runs/rev8_goal_v2/phase2_baseline_tuning.json` (`pid_l1_ref`, `best_l1_tecs`) | `N=6` training scenarios only; `CurvFF_PID` kept repo default gains |

---

## 3. Stage 2 Single-Change Ablations, Combinations, & 5-Seed Finalists (`Section IV.B`, `Tables I–II`, `Fig. 3`)

Source Artifact: `experiments/runs/rev8_goal_v2/stage2_ablations.json` (Git commit `fec25c0d8805e67c14fc267c979321c0f759f86f`, scripts `scripts/goal/run_stage2_training.py`, validation seeds `8101..8123`).

| Claim in `paper_revised.tex` | Exact Value(s) | Artifact JSON Key / Field | Notes |
|---|---|---|---|
| Classical validation refs (`N=11`) | `L1_TECS`: `178.96` (`100%` surv/sf, `81.8%` comp, `1.98 m` CT); `CurvFF_PID`: `184.90` (`90.9%` comp, `3.65 m` CT) | `classical_val.L1_TECS`, `classical_val.PID_L1` | 0 training steps |
| Single-change runs (`S0..S8`, seed `101`) | `S0=148.31`; `S1_DR=157.88@258k` (`143.1@3.10M`); `S2=172.21@1.03M` (`155.8@3.10M`); `S3=151.36@774k` (`70.09@3.10M`); `S4=170.97@774k` (`152.6@3.10M`, `10.38 m` right OEI); `S5_MemAW=185.22@2.84M` (`3.37 m`, `90.9%` comp, `81.8%` SF, OEI `6.88(T)/9.09(T)`); `S6=164.06@2.58M`; `S7=178.99@774k` (`1.55M`, `plateau`); `S8=178.96@0` (`2.06M`) | `table_a_runs[name].best_checkpoint` and `learning_curve` | Identical `S1_DR` base, `3.10M` max steps / `252` updates |
| Table B cumulative runs (`C1`, `C2`, seed `101`) | `C1=174.16@2.06M` (`4.23 m`); `C2=183.70@3.10M` (`3.93 m`, `90.9%` comp) | `table_b_runs[name].best_checkpoint` | Separate table from single-change runs |
| 5-seed finalists (`seeds 101..505`) | `F1_MemAW_FT`: `163.8 ± 13.4` (`148.3..185.2`, s202@0, 1/5 > `L1_TECS`); `F2_MemAW_Scr`: `141.2 ± 20.2` (`120.3..173.1`); `F3_Residual`: `178.97 ± 0.02` (all 5 stop at `1.55M`, `3/5` passive step 0 `0.00013..0.00020`, `2/5` active `s101=0.01122`, `s303=0.00777`, `s303` score `179.01`) | `finalists.F1_Standalone_FT`, `finalists.F2_Standalone_Scratch`, `finalists.F3_Residual_5Seed` | Population SD verified across 5 seeds |

---

## 4. Stage 3 Unseen 200-Seed Paired Evaluation (`Section V`, `Tables III–IV`, `Fig. 4`)

Source Artifact: `experiments/runs/rev8_goal_v2/stage3_eval.json` (7,200 total episodes, seeds `60000..65199`, `configs/evaluation/rev8_frozen_test_suite_v3.json`; checkpoints: `F1` s101, `F2` s101, `F3` s303, `PPO_Base`, `L1_TECS`, `CurvFF_PID`).

| Claim in `paper_revised.tex` | Exact Value(s) | Artifact JSON Key | Statistical Test |
|---|---|---|---|
| Pooled `L1_TECS` vs `CurvFF_PID` | `L1_TECS`: `99.9%` [99.5,100.0] surv, `99.1%` [98.4,99.5] SF, `94.0%` [92.5,95.2] comp, `2.43±0.10 m` CT; diff vs `CurvFF_PID`: `+1.67±0.98 pp` SF, `-1.97±0.08 m` CT | `overall.L1_TECS`, `overall.CurvFF_PID`, `paired_overall.L1_TECS_vs_CurvFF_PID` | Exact McNemar `p=0.0012` (SF) |
| Pooled `F1_MemAW_FT` vs `L1_TECS` & `PPO_Base` | `F1`: `94.5%` surv, `92.2%` SF, `91.8%` comp, `3.64±0.30 m` CT, slew `0.0102`; vs `L1_TECS`: `-6.92±1.56 pp` SF (`n10=7, n01=90`), `-2.25±1.55 pp` comp, `+1.21±0.24 m` CT; vs `PPO_Base`: `+9.17±2.17 pp` comp (`n10=148, n01=38`), `-5.05±0.40 m` CT | `overall.F1_Standalone_FT`, `paired_overall.F1_Standalone_FT_vs_L1_TECS`, `paired_overall.F1_Standalone_FT_vs_PPO_Base` | Exact McNemar `p<10^{-4}` (SF vs L1), `p=0.0061` (comp vs L1), `p<10^{-4}` (comp vs Base) |
| Pooled `F2_MemAW_Scr` vs `F1_MemAW_FT` | `F2`: `94.7%` surv, `92.8%` SF, `91.3%` comp, `3.74±0.33 m` CT, slew `0.0070`; `F1-F2` SF diff `-0.58±1.30 pp` | `overall.F2_Standalone_Scratch`, `paired_overall.F1_Standalone_FT_vs_F2_Standalone_Scratch` | Exact McNemar `p=0.450` |
| Active residual `F3_Residual` (s303) vs `L1_TECS` | Mean `|\alpha\pi|=0.0073`, raw slew `0.0035`, exec slew `0.0192`; diff `-0.066±0.007 m` CT (`2.36` vs `2.43 m`), `+0.0054±0.0007 m/s` margin, `0/1200` discordant surv/SF/comp | `overall.F3_Residual_5Seed`, `paired_overall.F3_Residual_5Seed_vs_L1_TECS` | Exact McNemar `p=1.000` |
| Crosswind `87-88.5%` completion cause | `26/200` `L1_TECS` timeouts (`100%` surv/SF): `mean_route_len=2399.9 m`, `mean_wind=5.14 m/s`, `mean_gs=7.18 m/s`, `mean_prog=0.884` at `300 s` | `summary` (`steady_crosswind`) + `episodes` filtered (`steady_crosswind`) | Verified across `CD0=0.041` vs `0.0131` (`82% -> 82%`) |
| `gust_1cos` comparisons | `L1_TECS`: `100%` surv, `95.0%` SF, `99.5%` comp; vs `CurvFF_PID` `+10.5 pp` SF (`9` `min_tas`); vs `F1` `+12.0 pp` SF (`83.0%`, `6` `min_tas`); `F2` `78.5%` (`20` `min_tas`) | `summary` (`gust_1cos`), `paired_by_class.gust_1cos` | McNemar `p=5.1e-4` (L1 vs PID), `p=1.16e-4` (L1 vs F1) |
| `capture_vertical` (`43/200` `F1` roll trips) | `L1_TECS` & `CurvFF_PID` & `F3`: `100%` surv/comp; `F1`: `78.5%` surv (`-21.5 pp`), `43/200` `max_roll` (`1.66-59.06 s`, median `2.64 s`, all 8 families) | `summary` (`capture_vertical`), `episodes` (`F1_Standalone_FT` failures); cause hypotheses labeled **unverified hypothesis** vs aligned `S7_waypoints` OOD | McNemar `p<10^{-4}` |
| Sensor-blind `oei_fault` (`L: n=105`, `R: n=95`) | `CurvFF_PID`: `100%` SF, `84.5%` comp, `0.96 m` alt; `L1_TECS`: `99.5%` SF, `77.5%` comp (`44` TO, `1` `max_alt`), `2.84 m` alt (`+2.02` margin); `F1`: `91.5%` SF (`-8.0 pp`, `16` `max_roll`, `1` `min_tas`), `87.0%` comp (`+9.5 pp`, `89.5%` L / `84.2%` R); `PPO_Base`: `41.0%` L / `75.8%` R | `summary` (`oei_fault`), `paired_by_class.oei_fault`, `episodes` (`oei_side`), and `src/controllers/l1_tecs.py` (`w_V=1.50` balance law) | McNemar `p=0.0034` (comp), `p=3.1e-5` (SF); TECS mechanism confirmed by VSPAERO OEI rerun |

---

## 5. Physical Model Sensitivity & Appendices (`Section V.F`, `Table V`, `Appendices B–D`, `Tables VI–VII`)

| Claim in `paper_revised.tex` | Exact Value(s) | Artifact / Source Path & Key | Notes |
|---|---|---|---|
| `CLmax` sensitivity (`0.90..1.20`, `N=1200`) | `L1_TECS`/`F3`: `95.0%..99.9%`; `F1`: `87.1%..94.5%`; `CurvFF_PID`: `90.3%..99.3%` | `experiments/runs/rev8_goal_v2/stage3_sensitivity.json` (`clmax_sensitivity`) | Ranking strictly preserved |
| Paired `XML` (`CD0=0.041`) vs `VSPAERO` (`CD0=0.0131`, `N=250`) | `thr`: `0.847..0.865 -> 0.757..0.799`; `L1_TECS` OEI (`N=50`): `76.0% comp, 2.94 m alt -> 100.0% comp, 0.74 m alt`; `F1` OEI `84% -> 100%`; `steady_crosswind` (`N=50`): `82% -> 82%` | `experiments/runs/rev8_goal_v2/stage3_sensitivity.json` (`drag_sensitivity`, `vspaero_episodes`) | Confirms both OEI TECS sag & crosswind horizon causes |
| Pitot datasheet & `esp-ppq` quantization (`PPO_Base` only) | `CurvFF_PID` slew `0.01072` vs `0.01095` (`<=2.2%`); `INT16` `23.7 KB` parity, `INT8` `12.8 KB` `+17%` CT; untested on physical ESP32-S3 hardware | `phase1_audit.json` (`pitot_cmp`), `experiments/runs/rev8_paper_benchmarks/quant_and_sensors.json`, `embedded/common/protocol.h` | Legacy `44x5` policy scope explicitly disclosed |
| Standalone 3-DoF launch/landing & step climb (`180/200/220 m`) | Toss `v0 >= 8.5 m/s`, touchdown sink `0.408-0.441 m/s`, slide `24.55 m`; per-target `180/200/220 m` CT & alt RMS | `experiments/runs/rev8_paper_benchmarks/launch_land.json`, `experiments/runs/rev8_goal_v2/phase0_reproduction.json` (`vertical_step_per_target`) | Disconnected 3-DoF / historical references disclosed |
