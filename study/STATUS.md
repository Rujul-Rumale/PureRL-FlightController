# Neural controller compression results for 31 December 2026

[Paper](paper.pdf) · [Illustrated supplement](supplement.pdf) · [Reproduction instructions](README.md) · [Independent flights](results/final_episodes.csv)

The simulation campaign is complete. It includes 24 teacher flights, 684 development flights, 1,728 confirmation flights and 14,400 independent evaluation flights. The confirmation set expanded from transit to all eight mission families with the same shortlisted architectures.

PID completed 1,154 of 1,200 missions. Residual PPO and L1 + TECS each completed 1,150. The paired interval for the PID advantage over L1 + TECS includes zero. Residual PPO achieved the lowest lateral RMS error at 2.310 m.

None of the six compressed variants passed all flight margins. The 49-input, width-16 FP32 and INT16 students reduced 7,685 parameters to 1,157. Each lost 13 survivors against a limit of 12 and increased altitude RMS by 10.4% against a 10% limit.

The observer now uses sensor data. Six of eight historical replay checks matched exactly. Two PID replays differed, including a right-engine failure case that survived on replay. See the supplement for the audit and wind reconstruction.

All 108 software tests passed. Fourteen firmware images compiled, and eight INT8 designs passed RTL comparison. FPGA placement and routing, physical timing, memory, power and disconnected hardware-in-the-loop replay remain unmeasured. No configuration has qualified for deployment.

CAD revision numbers identify geometry iterations. Existing revision-based paths and software identifiers are retained for reproducibility. Controller rankings provide supporting validation in the supplement. The manuscript centers on teacher-to-student compression and embedded implementation costs. Author details remain unset pending accurate attribution.
