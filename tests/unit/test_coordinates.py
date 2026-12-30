import gzip
import json
import math
from dataclasses import astuple, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.envs import FixedWingEnv
from src.envs.coordinates import Frame, Route, Navigator, FAMILIES, sample_route
from src.rl.telemetry import FlightTelemetry

CFG="configs/environment/missions_v3.json"


def test_dateline_and_geodetic_projection():
    for lat,lon in [(0,179.99),(-48,-179.98),(65,80)]:
        frame=Frame(lat,lon)
        for p in [0j,50000+40000j,-68000j]:
            geo=frame.geo(p,340)
            assert -180<=geo[1]<=180
            assert abs(frame.point(geo)[0]-p)<1e-6
    f=Frame(0,179.999)
    assert f.point([0,-179.999,300])[0].imag == pytest.approx(222.639,abs=.002)


def test_corner_and_ordered_overflight():
    f=Frame(35,12)
    plan=dict(version=3,origin=[35,12],start=f.geo(0j,300),
              commands=[dict(type="WAYPOINT",to=f.geo(2000,300)),
                        dict(type="LINE",to=f.geo(2000+2000j,300))])
    m=Route(plan)
    assert m.sample(500)[0]==pytest.approx(500)
    assert m.sample(500)[1]==pytest.approx(0,abs=1e-7)
    assert m.legs[1].length==pytest.approx(m.min_r*1.02*math.pi/2)
    assert abs(m.end[0]-2000-2000j)<1e-6
    plan["commands"][0].update(fly_over=True,accept_m=25)
    m=Route(plan)
    nav=Navigator(m)
    nav.s=1999
    nav.update(2000,70,300,44,.02)
    assert nav.next_required==0
    nav.update(2000,0,300,44,.02)
    assert nav.next_required==1
    plan["commands"][0]=dict(type="WAYPOINT",to=f.geo(20,300))
    plan["commands"][1]["to"]=f.geo(20+2000j,300)
    with pytest.raises(ValueError):
        Route(plan)


def test_orbit_repeated_crossing():
    f=Frame(-12,90)
    m=Route(dict(version=3,origin=[-12,90],start=f.geo(0j,300),
        commands=[dict(type="FIGURE8",center=f.geo(600j,300),second_center=f.geo(-600j,300),
                       direction="CW",radius_m=600,laps=2)]))
    assert np.allclose(m.sample(300*math.pi)[:2],(600,600))
    nav=Navigator(m)
    for s in np.arange(0.,m.length_m,5):
        ct,_,done=nav.update(*m.sample(s)[:3],50,.1)
        assert nav.s==pytest.approx(s,abs=1e-5)
        assert abs(ct)<1e-5
        assert done == (s>=m.length_m-95)


def test_generator_envelope_and_measured_guidance():
    env=FixedWingEnv(stages_config_path=CFG,stage_id="S7_waypoints")
    try:
        for family in FAMILIES:
            for seed in range(24):
                route,_=sample_route(np.random.default_rng(seed),dict(env._mission_cfg,families=[family]))
                assert all(abs(l.k)<=1/route.min_r and abs(l.slope)*58<=1.50001 for l in route.legs)
        obs,_=env.reset(seed=1002)
        assert obs.shape==(39,)
        def refs(state):
            env._measured_nav=Navigator(env._mission)
            env._truth_nav=Navigator(env._mission)
            return env._mission_guidance(state,env._last_meas,env._last_metrics,True)
        truth,ref,pre=refs(env._last_state)
        other,ref2,pre2=refs(replace(env._last_state,north_m=300,east_m=200))
        assert truth.cross_track_err_m!=other.cross_track_err_m
        assert ref==ref2 and np.array_equal(pre,pre2)
    finally:
        env.close()


def test_terminal_samples_roundtrip(tmp_path):
    env=FixedWingEnv(stages_config_path=CFG,stage_id="S7_waypoints")
    cb=FlightTelemetry(tmp_path)
    cb.model=SimpleNamespace(_n_updates=0)
    cb._on_training_start()
    try:
        for case in ("completion","timeout","failure"):
            env.reset(seed=71,options={"mission":{"families":["transit"],"distance_km":[[.35,.35]],
                "distance_weights":[1],"cross_track_offset_m":0,"heading_offset_deg":0}})
            if case=="timeout":
                env._max_steps=1
            if case=="failure":
                env._adapter.envelope=SimpleNamespace(**{**vars(env._adapter.envelope),"min_agl_m":1000})
            for _ in range(600):
                _,_,done,truncated,info=env.step(np.array(astuple(env._prev_action)))
                if done or truncated:
                    break
            cb.locals=dict(infos=[info],dones=[done or truncated],actions=[np.zeros(4)])
            cb._on_step()
    finally:
        cb._on_training_end()
        env.close()
    rows=[json.loads(x) for x in (tmp_path/"episodes.jsonl").read_text().splitlines()]
    assert rows[0]["complete"] and rows[1]["timeout"] and rows[2]["violations"]
    with gzip.open(tmp_path/"flight_samples.jsonl.gz","rt") as stream:
        assert len(list(stream))==3


def test_example_plan_and_orbit_entry():
    spec=json.loads(Path("configs/missions/line_orbit.json").read_text())
    m=Route(spec)
    assert m.length_m==pytest.approx(3500+1200*math.pi,abs=1e-4)
    assert m.sample(2000+300*math.pi)[:3]==pytest.approx((2600,600,300),abs=1e-4)
    assert len(m.required)==1
    spec["commands"][1]["radius_m"]=700
    with pytest.raises(ValueError,match="entry"):
        Route(spec)


def test_experiment_split_and_decision():
    from scripts.campaign_finish import test_suites
    from scripts.mission_campaign import choose
    suites=test_suites({"val_seeds":[1001,1002,1003]})
    assert len({s for group in suites.values() for s in group})==128
    assert len({tuple(o["mission"]["composition"]) for o in suites["unseen_compositions"].values()})==4
    def trial(ias,completion=1.,ct=10.,plan="same"):
        return dict(trajectories=[dict(plan=plan)],metrics=dict(mean_ias_rms_mps=ias,
            route_completion_rate=completion,survival_rate=1.,mean_ct_rms_m=ct,mean_alt_rms_m=4.))
    a=trial(2.)
    assert choose(a,trial(1.8))["selected"]=="B"
    for b in [trial(1.81),trial(1.7,.9),trial(1.7,ct=10.51)]:
        assert choose(a,b)["selected"]=="A"
    with pytest.raises(ValueError,match="routes differ"):
        choose(a,trial(1.8,plan="different"))


def test_curriculum_coordinate_routes_and_mode_flags():
    env = FixedWingEnv(stages_config_path="configs/environment/coordinate_curriculum.json")
    try:
        for stage in env._stages_cfg:
            mission = {"origin": [55, 179.99]}
            if stage == "S7_waypoints":
                mission.update(families=["transit"], distance_km=[[2, 2]], distance_weights=[1])
            obs, reset_info = env.reset(seed=77, options={"stage_id": stage, "mission": mission})
            assert obs.shape == (39,)
            assert reset_info["navigation_origin"] == pytest.approx([55, 179.99])
            _, _, terminated, truncated, info = env.step(np.asarray(astuple(env._prev_action)))
            assert not terminated and not truncated
            assert bool(obs[25]) == (stage == "S1_attitude")
            assert bool(obs[26]) == (stage != "S1_attitude")
            assert bool(obs[27]) == (stage[1] not in "12")
            assert bool(obs[29]) == (stage == "S7_waypoints")
            assert not info["route_completed"]
            if stage == "S1_attitude":
                assert "plan" not in reset_info and "plan" not in info
            else:
                assert info["plan"] == reset_info["plan"]
                assert Route(info["plan"]).length_m == pytest.approx(info["route_length_m"])
                assert info["navigation"]["remaining_m"] > 0
                truth = env._last_state
                def guidance(state):
                    env._truth_nav = Navigator(env._mission)
                    env._measured_nav = Navigator(env._mission)
                    return env._mission_guidance(state, env._last_meas, env._score_reference(state, True), True)
                original, ref, preview = guidance(truth)
                shifted, shifted_ref, shifted_preview = guidance(
                    replace(truth, north_m=truth.north_m+110, east_m=truth.east_m-110))
                assert original.cross_track_err_m != pytest.approx(shifted.cross_track_err_m)
                assert ref == shifted_ref
                assert np.array_equal(preview, shifted_preview)
            if stage != "S7_waypoints":
                assert env._max_steps == round(env._stages_cfg[stage]["episode_s"] * 50)
    finally:
        env.close()


def test_route_grid_north_angle_matches_projected_true_north():
    frame = Frame(55, 179.8)
    position = 80000j
    lat, lon, _ = frame.geo(position, 300)
    n, e = frame.project(math.radians(lat + 1e-5), math.radians(lon))
    expected = math.atan2(e - position.imag, n - position.real)
    assert abs(expected) > .01
    assert frame.north_angle(position) == pytest.approx(expected, abs=1e-7)
