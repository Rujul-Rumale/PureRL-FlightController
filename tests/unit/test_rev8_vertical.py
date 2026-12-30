import json
from pathlib import Path

import numpy as np
import pytest

from scripts.rev8_live import compile_plan, feedback
from src.envs import FixedWingEnv
from src.envs.coordinates import Navigator, Route, sample_route


@pytest.fixture
def twin():
    cfg=json.loads(Path("configs/training/rev8_altitude.json").read_text())
    env=FixedWingEnv(**{k+"_path":cfg[k] for k in
        ("aircraft_config","sensor_config","stages_config","reward_config")})
    yield env
    env.close()


def route(target):
    return compile_plan(dict(origin=[10,76],items=[
        dict(kind="LINE",n=n,e=0,alt=target) for n in (440,660)]))


def test_schema_and_mixing(twin):
    for stage in [*twin._stages_cfg,"S1_attitude"]:
        obs,_=twin.reset(seed=100,options={"stage_id":stage})
        assert obs.shape==(44,) and twin.observation_space.contains(obs)
        obs,score,_,_,info=twin.step([0,-.644,0,.656,0])
        assert twin.observation_space.contains(obs) and np.isfinite(score)
        assert info["stage_id"]==stage
        assert score==pytest.approx(sum(info["reward_components"].values()))
        if not info["ref"].alt_active:
            assert not np.any(obs[-4:])


@pytest.mark.parametrize("target",[180,200,220])
def test_altitude_capture(twin,target):
    twin._stages_cfg["S7_waypoints"].update(wind_mode="calm",randomize_hardware=False)
    _,info=twin.reset(seed=801,options=dict(stage_id="S7_waypoints",
        mission=dict(plan=route(target).spec,heading_offset_deg=0,exact_start=True)))
    theta=info["sim_state"].pitch_rad
    assert info["sim_state"].altitude_sl_m==pytest.approx(200,abs=.01)
    trim=info["trim_action"]
    integrals=[0.,0.]
    errors=[]
    for _ in range(twin._max_steps):
        cmd=feedback(info["sim_state"],info["ref"],integrals,theta,trim)
        _,_,done,timeout,info=twin.step(cmd)
        errors.append(info["ref"].alt_sl_ref_m-info["sim_state"].altitude_sl_m)
        if done or timeout:break
    assert info["route_completed"] and not info["envelope_violations"]
    assert np.sqrt(np.mean(np.square(errors)))<.6
    assert abs(target-info["sim_state"].altitude_sl_m)<.2


def test_profile_and_tolerance(twin):
    spec=route(200).spec
    spec["vertical_profile"]=[[0,200],[.5,210],[1,200]]
    r=Route(spec,13,25,11)
    assert r.sample(r.length_m/2)[2]==pytest.approx(210)
    nav=Navigator(r)
    nav.alt_tolerance=3
    nav.s=r.length_m
    assert not nav.update(660,0,204,11,.02)[2]
    assert nav.update(660,0,202,11,.02)[2]
    with pytest.raises(ValueError,match="authority"):
        sample_route(np.random.default_rng(0),dict(twin._mission_cfg,plan=route(240).spec))


def test_seeded_routes(twin):
    rng=np.random.default_rng(123)
    for family in twin._mission_cfg["families"]:
        for _ in range(8):
            r,_=sample_route(rng,dict(twin._mission_cfg,families=[family]))
            assert all(-1.19<=leg.slope*13<=.60 for leg in r.legs)
            assert r.sample(r.length_m)[2]==pytest.approx(r.end[1])
