"""Exercise the provisional UAV through the existing simulator and Gym entry points."""
import math
from dataclasses import replace

import numpy as np
import pytest

from src.sim import JSBSimAdapter
from src.sim.propulsion import EstimatedPropulsionMap, load_static_propulsion_map
from src.envs.fixed_wing_env import FixedWingEnv

PROP = 'configs/aircraft/uav_rev7_propulsion.json'


@pytest.mark.parametrize('battery', ['3S','4S'])
def test_complete_propulsion_range_and_uncertainty(battery):
    low = EstimatedPropulsionMap(PROP,battery,'lower')
    central = EstimatedPropulsionMap(PROP,battery,'central')
    for throttle in np.linspace(0,1,21):
        forces = [low.estimate(float(throttle),float(v)).thrust_n for v in np.linspace(0,30,61)]
        assert np.all(np.isfinite(forces))
        assert np.all(np.diff(forces) <= 1e-8)
        for speed in (0.,10.,20.):
            estimate = low.estimate(float(throttle),speed)
            assert estimate.thrust_n <= central.estimate(float(throttle),speed).thrust_n + 1e-9
            assert 0 <= estimate.current_a <= 10.00001
    assert low.estimate(0).thrust_n == 0
    assert low.estimate(0,20).thrust_n < 0
    with pytest.raises(ValueError):
        low.estimate(float('nan'))
    with pytest.raises(ValueError):
        low.estimate(1.1)


def test_measured_data_is_distinct_from_estimates():
    measured = load_static_propulsion_map(PROP)
    assert measured.estimate(.5).thrust_n == pytest.approx(2.059)
    with pytest.raises(ValueError):
        measured.estimate(.1)
    with pytest.raises(ValueError):
        load_static_propulsion_map(PROP,'4S')


@pytest.mark.parametrize('battery',['3s','4s'])
def test_trim_hold_and_control_conventions(battery):
    adapter=JSBSimAdapter.from_config_file(f'configs/aircraft/uav_rev7_{battery}.json')
    initial,trim=adapter.reset_cruise_trim()
    for _ in range(250):
        state=adapter.step(trim.trim_action)
    assert state.is_finite
    assert abs(state.ias_mps-initial.ias_mps) < .1
    assert abs(state.altitude_sl_m-initial.altitude_sl_m) < .2
    for channel,rate,sign in [('aileron','p_rad_s',1),('elevator','q_rad_s',-1),('rudder','r_rad_s',-1)]:
        _,trim=adapter.reset_cruise_trim()
        command=replace(trim.trim_action,**{channel:getattr(trim.trim_action,channel)+.15})
        for _ in range(10):
            state=adapter.step(command)
        assert getattr(state,rate)*sign > 0


def test_gym_uses_uav_speed_and_model():
    env=FixedWingEnv(aircraft_config_path='configs/aircraft/uav_rev7_3s.json',
                     stages_config_path='configs/environment/uav_rev7.json')
    observation,info=env.reset(seed=7)
    assert np.all(np.isfinite(observation))
    assert math.isclose(env._adapter.get_state().ias_mps,11.,abs_tol=.2)
    state=env._adapter.get_state()
    action=np.array(list(vars(state.applied_cmd).values()),dtype=np.float32)
    observation,*_=env.step(action)
    assert np.all(np.isfinite(observation))
    env.close()
