"""Check UAV-specific scoring, normalization and termination boundaries."""
from dataclasses import replace
import numpy as np
import pytest
from src.envs.rewards import RewardCalculator

from src.envs.fixed_wing_env import FixedWingEnv
from src.sim.schema import build_observation


@pytest.fixture
def env():
    instance = FixedWingEnv(aircraft_config_path='configs/aircraft/uav_rev7_2kg_3s_v2.json',
        reward_config_path='configs/reward/uav_rev7_v2.json',
        stages_config_path='configs/environment/uav_rev7_training_v2.json')
    instance.reset(seed=7101, options={'stage_id':'S3_level_flight'})
    yield instance
    instance.close()


def test_altitude_penalty_keeps_increasing_and_rewards_recovery(env):
    state = env._last_state
    metrics = env._last_metrics
    action = state.applied_cmd
    target = metrics.ref.alt_sl_ref_m
    def score(height, climb):
        return env._rewards.compute(replace(state, altitude_sl_m=target+height, vd_mps=-climb),
            metrics, action, action, [])[1]
    assert score(29,0)['alt_tracking'] < score(20,0)['alt_tracking'] < score(10,0)['alt_tracking']
    assert score(3,-.2)['alt_recovery'] > score(3,.2)['alt_recovery']
    assert score(-3,.2)['alt_recovery'] > score(-3,-.2)['alt_recovery']


def test_uav_observations_use_meter_and_speed_scales(env):
    ref = env._last_metrics.ref
    meas = replace(env._last_meas, ias_mps=11., altitude_sl_m=ref.alt_sl_ref_m-5., climb_rate_mps=.5)
    action = env._last_state.applied_cmd
    legacy = build_observation(meas, ref, action)
    custom = build_observation(meas, ref, action, env._adapter._cfg['observation_scales'])
    assert custom[8] == pytest.approx(1.)
    assert custom[9] == pytest.approx(.5)
    assert custom[10] == pytest.approx(1.)
    assert custom[11] == pytest.approx(.5)
    assert legacy[10] == pytest.approx(.1)
    assert custom.shape == legacy.shape


def test_altitude_tracking_limit_is_configurable(env, monkeypatch):
    state = replace(env._last_state, altitude_sl_m=env._last_metrics.ref.alt_sl_ref_m+31.)
    monkeypatch.setattr(env._adapter, 'step', lambda action, **kwargs: state)
    _, _, terminated, _, info = env.step(np.array([0.,-.764,0.,.774], dtype=np.float32))
    assert terminated
    assert 'max_alt_deviation' in info['envelope_violations']


def test_bounded_quality_rewards_alignment_and_altitude_recovery(env):
    reward = RewardCalculator.from_config_file('configs/reward/uav_rev7_v2b.json')
    state = env._last_state
    metrics = env._last_metrics
    action = state.applied_cmd
    def score(ct, alt, climb=0):
        return reward.compute(replace(state, altitude_sl_m=metrics.ref.alt_sl_ref_m+alt,
            vd_mps=-climb, ias_mps=metrics.ref.ias_ref_mps),
            replace(metrics, cross_track_err_m=ct, track_err_rad=0), action, action, [])[1]
    for key in ['cross_track','alt_tracking']:
        assert score(0,0)[key] > score(10,10)[key] > score(25,25)[key] > 0
    assert score(0,3,-.2)['alt_recovery'] > score(0,3,.2)['alt_recovery']
    assert score(0,0)['ias_tracking'] == pytest.approx(reward.weights['ias_tracking'])
