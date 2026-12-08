"""Unit tests for wind/gust profiles and task/trajectory separation."""

import json
import math
from pathlib import Path
import numpy as np

from src.envs import GustPulse, RewardCalculator, TaskManager, WindField
from src.sim.types import ActuatorCommand, SimState, WindVector


def test_gust_pulse_is_bounded_and_returns_to_zero() -> None:
    g = GustPulse(onset_s=10.0, duration_s=4.0, north_mps=4.0, east_mps=-2.0, down_mps=1.5)
    assert g.evaluate(9.9) == WindVector(0.0, 0.0, 0.0)
    assert g.evaluate(14.1) == WindVector(0.0, 0.0, 0.0)
    peak = g.evaluate(12.0)
    assert math.isclose(peak.north_mps, 4.0, abs_tol=1e-9)
    assert math.isclose(peak.east_mps, -2.0, abs_tol=1e-9)
    assert math.isclose(peak.down_mps, 1.5, abs_tol=1e-9)


def test_straight_track_gust_gate_disables_gusts_in_s2a_and_s2b() -> None:
    stages = json.loads(Path("configs/environment/stages.json").read_text(encoding="utf-8"))
    for s_id in ("S1_attitude", "S2a_straight_calm", "S2b_straight_wind"):
        cfg = stages["stages"][s_id]
        assert cfg["allow_gusts"] is False
        wf = WindField.sample(
            rng=np.random.default_rng(7),
            wind_mode=cfg["wind_mode"],
            max_steady_mps=cfg["max_steady_wind_mps"],
            allow_gusts=cfg["allow_gusts"],
            episode_s=cfg["episode_s"],
            gust_bounds=stages["gust_bounds"],
        )
        assert len(wf.gusts) == 0


def test_task_manager_distinguishes_att_straight_and_level_flags() -> None:
    stages = json.loads(Path("configs/environment/stages.json").read_text(encoding="utf-8"))["stages"]
    tm = TaskManager(stages)
    dummy = SimState(
        sim_time_s=0.0, north_m=0.0, east_m=20.0, down_m=0.0,
        altitude_sl_m=609.6, altitude_agl_m=609.6,
        roll_rad=0.0, pitch_rad=0.0, yaw_rad=0.0,
        p_rad_s=0.0, q_rad_s=0.0, r_rad_s=0.0,
        tas_mps=44.0, ias_mps=43.7, alpha_rad=0.03, beta_rad=0.0,
        vn_mps=44.0, ve_mps=0.0, vd_mps=0.0,
        ground_speed_mps=44.0, ground_track_rad=0.0,
        thrust_n=850.0, ay_mps2=0.0,
        applied_cmd=ActuatorCommand(0.0, 0.0, 0.0, 0.25),
        is_finite=True, on_ground=False,
    )

    tm.sample_episode("S1_attitude", np.random.default_rng(1))
    m1 = tm.update(dummy, reset=True)
    assert m1.ref.att_active is True and m1.ref.track_active is False and m1.ref.alt_active is False

    tm.sample_episode("S2b_straight_wind", np.random.default_rng(1))
    m2 = tm.update(dummy, reset=True)
    assert m2.ref.att_active is False and m2.ref.track_active is True and m2.ref.alt_active is False

    tm.sample_episode("S3_level_flight", np.random.default_rng(1))
    m3 = tm.update(dummy, reset=True)
    assert m3.ref.att_active is False and m3.ref.track_active is True and m3.ref.alt_active is True


def test_s6_segment_advances_on_along_track_passage_beyond_accept_radius() -> None:
    stages = json.loads(Path("configs/environment/stages.json").read_text(encoding="utf-8"))["stages"]
    tm = TaskManager(stages)
    tm.sample_episode("S6_geometric_paths", np.random.default_rng(1))
    # Force an explicit 2-segment square/turn corner
    tm._waypoints = [(0.0, 0.0), (200.0, 0.0), (200.0, 200.0)]
    tm._wp_closed = True
    tm._wp_idx = 0
    tm._wp_accept_radius_m = 60.0

    # Place aircraft past waypoint 1 along segment (north=210) AND outside accept radius (east=80 > 60)
    past_wide = SimState(
        sim_time_s=5.0, north_m=210.0, east_m=80.0, down_m=0.0,
        altitude_sl_m=609.6, altitude_agl_m=609.6,
        roll_rad=0.0, pitch_rad=0.0, yaw_rad=0.0,
        p_rad_s=0.0, q_rad_s=0.0, r_rad_s=0.0,
        tas_mps=44.0, ias_mps=43.7, alpha_rad=0.03, beta_rad=0.0,
        vn_mps=44.0, ve_mps=0.0, vd_mps=0.0,
        ground_speed_mps=44.0, ground_track_rad=0.0,
        thrust_n=850.0, ay_mps2=0.0,
        applied_cmd=ActuatorCommand(0.0, 0.0, 0.0, 0.25),
        is_finite=True, on_ground=False,
    )
    tm.update(past_wide, reset=False)
    assert tm._wp_idx == 1


def test_s7_smooth_alt_steps_and_tecs_reward_trim_center() -> None:
    stages = json.loads(Path("configs/environment/stages.json").read_text(encoding="utf-8"))["stages"]
    tm = TaskManager(stages)
    tm.sample_episode("S7_waypoints", np.random.default_rng(2001))
    alts = tm._waypoints_alt_m
    assert len(alts) == 9
    assert all(150.0 <= a <= 500.0 for a in alts)
    assert max(abs(b - a) for a, b in zip(alts, alts[1:])) <= 38.0 + 1e-6

    rc = RewardCalculator.from_config_file("configs/reward/default_reward.json")
    trim_cmd = ActuatorCommand(0.042, 0.093, -0.008, 0.266)
    zero_cmd = ActuatorCommand(0.0, 0.0, 0.0, 0.266)
    state = SimState(
        sim_time_s=1.0, north_m=10.0, east_m=0.0, down_m=0.0,
        altitude_sl_m=300.0, altitude_agl_m=300.0,
        roll_rad=0.0, pitch_rad=0.02, yaw_rad=0.0,
        p_rad_s=0.0, q_rad_s=0.0, r_rad_s=0.0,
        tas_mps=43.7, ias_mps=43.7, alpha_rad=0.03, beta_rad=0.0,
        vn_mps=43.7, ve_mps=0.0, vd_mps=0.0,
        ground_speed_mps=43.7, ground_track_rad=0.0,
        thrust_n=850.0, ay_mps2=0.0,
        applied_cmd=trim_cmd, is_finite=True, on_ground=False,
    )
    m = tm.update(state, reset=True)
    _, comps_trim = rc.compute(state, m, trim_cmd, trim_cmd, [])
    _, comps_zero = rc.compute(state, m, zero_cmd, zero_cmd, [])
    assert abs(comps_trim["ctrl_effort"]) < 1e-12
    assert abs(comps_zero["ctrl_effort"]) > abs(comps_trim["ctrl_effort"])
    assert "tecs_energy" in comps_trim and "lat_accel_damping" in comps_trim

    from src.envs.tasks import S7_WP_PATTERNS
    assert len(S7_WP_PATTERNS) >= 15
    for pat in S7_WP_PATTERNS:
        tm.sample_episode("S7_waypoints", np.random.default_rng(2002), wp_pattern=pat)
        assert len(tm._waypoints) == 9 and len(tm._curve_pts) > 50
        assert all(150.0 <= a <= 500.0 for a in tm._waypoints_alt_m)
