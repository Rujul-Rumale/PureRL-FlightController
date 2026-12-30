"""Unit tests for REV8 44x5 mirror symmetry, obs dimensions, and L1/TECS baseline interface."""

from __future__ import annotations

import math
import numpy as np

from src.controllers import ClassicalL1TECS
from src.envs import FixedWingEnv
from src.rl.mirror_aug import (
    ACT_MIRROR_FLIP_INDICES,
    OBS_MIRROR_FLIP_INDICES,
    mirror_actions,
    mirror_obs,
)
from src.sim.sensors import SensorMeasurement


def test_mirror_operators_are_exact_involutions_and_preserve_longitudinal_channels() -> None:
    rng = np.random.default_rng(42)
    obs = rng.uniform(-1.0, 1.0, size=(16, 44)).astype(np.float32)
    act = rng.uniform(-1.0, 1.0, size=(16, 5)).astype(np.float32)

    m_obs = mirror_obs(obs)
    m_act = mirror_actions(act)
    np.testing.assert_allclose(mirror_obs(m_obs), obs, atol=1e-7)
    np.testing.assert_allclose(mirror_actions(m_act), act, atol=1e-7)

    # Check flipped vs invariant channels
    for i in range(44):
        if i in OBS_MIRROR_FLIP_INDICES:
            np.testing.assert_allclose(m_obs[:, i], -obs[:, i])
        else:
            np.testing.assert_allclose(m_obs[:, i], obs[:, i])
    for j in range(5):
        if j in ACT_MIRROR_FLIP_INDICES:
            np.testing.assert_allclose(m_act[:, j], -act[:, j])
        else:
            np.testing.assert_allclose(m_act[:, j], act[:, j])


def test_classical_l1_tecs_is_mirror_equivariant_on_symmetric_measurements() -> None:
    c1 = ClassicalL1TECS()
    c2 = ClassicalL1TECS()

    meas = SensorMeasurement(
        roll_rad=0.15, pitch_rad=0.04, yaw_rad=0.3,
        p_rad_s=0.08, q_rad_s=-0.02, r_rad_s=0.05, ay_mps2=0.4,
        ias_mps=10.8, altitude_sl_m=201.0, climb_rate_mps=0.25,
        north_m=10.0, east_m=5.0, ground_speed_mps=11.2, ground_track_rad=0.28,
    )
    meas_mirror = SensorMeasurement(
        roll_rad=-meas.roll_rad, pitch_rad=meas.pitch_rad, yaw_rad=-meas.yaw_rad,
        p_rad_s=-meas.p_rad_s, q_rad_s=meas.q_rad_s, r_rad_s=-meas.r_rad_s, ay_mps2=-meas.ay_mps2,
        ias_mps=meas.ias_mps, altitude_sl_m=meas.altitude_sl_m, climb_rate_mps=meas.climb_rate_mps,
        north_m=meas.north_m, east_m=-meas.east_m, ground_speed_mps=meas.ground_speed_mps,
        ground_track_rad=-meas.ground_track_rad,
    )

    obs = np.zeros(44, dtype=np.float32)
    obs[26] = 1.0  # track_active
    obs[27] = 1.0  # alt_active
    obs[14] = math.sin(0.12)
    obs[15] = math.cos(0.12)
    obs[18] = 1.5  # +15 m cross-track
    obs[19] = 0.005 * 45.0
    obs[31] = 0.005 * 45.0
    obs[34] = 0.005 * 45.0
    obs[37] = 0.005 * 45.0
    obs[8] = -0.2
    obs[10] = -0.2
    obs[40] = 0.25

    u1 = np.array(c1.compute_action_from_obs(obs, meas), dtype=np.float32)
    u2 = np.array(c2.compute_action_from_obs(mirror_obs(obs), meas_mirror), dtype=np.float32)
    np.testing.assert_allclose(u2, mirror_actions(u1), atol=1e-6)


def test_rev8_observation_and_action_dimensions() -> None:
    env = FixedWingEnv(
        aircraft_config_path="configs/aircraft/rev8_22.json",
        sensor_config_path="configs/sensors/cots_esp32s3_suite.json",
        stages_config_path="configs/environment/rev8_altitude.json",
        reward_config_path="configs/reward/rev8_altitude.json",
        stage_id="S7_waypoints",
    )
    try:
        obs, _ = env.reset(seed=1001, options={"stage_id": "S7_waypoints"})
        assert obs.shape == (44,)
        assert env.action_space.shape == (5,)
    finally:
        env.close()


def test_jsbsim_plant_and_rev8_mixer_lateral_mirror_symmetry() -> None:
    """Prove JSBSim + FixedWingEnv aerodynamic & differential mixer signs obey exact L/R mirror symmetry."""
    from src.sim.jsbsim_adapter import JSBSimAdapter
    from src.sim.types import ActuatorCommand

    a_pos = JSBSimAdapter.from_config_file("configs/aircraft/rev8_22.json")
    a_neg = JSBSimAdapter.from_config_file("configs/aircraft/rev8_22.json")
    st_p, tr_p = a_pos.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445)
    st_n, tr_n = a_neg.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445)
    assert abs(st_p.ias_mps - st_n.ias_mps) < 1e-6

    base = tr_p.trim_action
    # Positive lateral perturbation: (+aileron, +rudder, +differential) vs exact negated command
    cmd_p = ActuatorCommand(
        aileron=0.25,
        elevator=base.elevator,
        rudder=0.20,
        throttle=base.throttle,
        differential=0.50,
    )
    cmd_n = ActuatorCommand(
        aileron=-0.25,
        elevator=base.elevator,
        rudder=-0.20,
        throttle=base.throttle,
        differential=-0.50,
    )
    for _ in range(25):  # 0.5s at 50 Hz control step
        sp = a_pos.step(cmd_p)
        sn = a_neg.step(cmd_n)

    # Lateral states (roll, yaw, p, r) must mirror in sign; longitudinal (pitch, q, ias, alt) must match identically
    assert abs(sp.roll_rad + sn.roll_rad) < 5e-4 and abs(sp.roll_rad) > 0.01
    assert abs(sp.p_rad_s + sn.p_rad_s) < 5e-4
    assert abs(sp.r_rad_s + sn.r_rad_s) < 5e-4 and abs(sp.r_rad_s) > 0.01
    assert abs(sp.pitch_rad - sn.pitch_rad) < 1e-4
    assert abs(sp.q_rad_s - sn.q_rad_s) < 1e-4
    assert abs(sp.ias_mps - sn.ias_mps) < 1e-4
    assert abs(sp.altitude_sl_m - sn.altitude_sl_m) < 1e-4

