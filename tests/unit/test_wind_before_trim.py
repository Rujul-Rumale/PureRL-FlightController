"""Regression tests verifying wind-before-trim equilibrium in FixedWingEnv.reset()."""

from __future__ import annotations

import math
import numpy as np

from src.envs import FixedWingEnv


def test_crosswind_applied_before_trim_preserves_airspeed_at_step_zero() -> None:
    env = FixedWingEnv(
        aircraft_config_path="configs/aircraft/rev8_22.json",
        sensor_config_path="configs/sensors/cots_esp32s3_suite.json",
        stages_config_path="configs/environment/rev8_altitude.json",
        reward_config_path="configs/reward/rev8_altitude.json",
        stage_id="S7_waypoints",
    )
    try:
        # 6.0 m/s steady East wind + held-out orbit (starts heading East or curved):
        # if overwritten after reset, tailwind drops IAS immediately by 6.0 m/s (< 8.0 min_tas)!
        wf_spec = {"steady_mps": 6.0, "steady_az_deg": 90.0, "pulses": []}
        obs, info = env.reset(
            seed=18701,
            options={
                "stage_id": "S7_waypoints",
                "mission": {"families": ["orbit"], "held_out": True},
                "wind_field": wf_spec,
            },
        )
        st0 = info["sim_state"]
        assert abs(st0.ias_mps - 11.0) < 0.25, f"Expected ~11 m/s trimmed IAS at t=0, got {st0.ias_mps}"

        # Step once with trim action: must NOT instantaneously trigger min_tas at step 1
        _, _, terminated, _, step_info = env.step(
            np.array([0.0, info["trim_action"].elevator, 0.0, info["trim_action"].throttle, 0.0], dtype=np.float32)
        )
        assert not terminated, f"Unexpected step-1 termination: {step_info['envelope_violations']}"
        assert step_info["sim_state"].ias_mps > 9.5
        assert step_info["navigation"]["wind_ne_down_mps"][1] == 6.0
        assert math.isfinite(float(np.linalg.norm(obs)))
    finally:
        env.close()
