import json
from pathlib import Path
import numpy as np
import pytest

from src.envs import FixedWingEnv,agile
from src.envs.coordinates import sample_route
from scripts.rev8_live import compile_plan


@pytest.fixture
def sim():
    c=json.loads(Path("configs/training/rev8_agile.json").read_text())
    env=FixedWingEnv(**{k+"_path":c[k] for k in ("aircraft_config","sensor_config","stages_config","reward_config")})
    yield env,c
    env.close()


def test_agile_contract(sim):
    env,c=sim
    assert sum(p["max_steps"] for p in c["phases"]) == 18_000_000
    for phase in c['phases']:
        obs,_=env.reset(seed=8222,options={"stage_id":phase["stage_id"]})
        assert obs.shape==(44,) and env.observation_space.contains(obs)
        assert env._ah==0
        obs,r,_,_,info=env.step(c['policy_arch']['init_action_bias'])
        assert np.isfinite(obs).all()
        assert r==pytest.approx(sum(info['reward_components'].values()))
        assert info["navigation"]["estimated_wh"]>0
        assert 0<info["navigation"]["remaining_fraction"]<=1
        assert np.isfinite(info["navigation"]["load_g"])


def test_maneuver_screen():
    assert agile.limits(12,0)[0]>agile.limits(10,0)[0]
    assert agile.limits(11,.6)[0]<agile.limits(11,0)[0]
    assert agile.limits(11,0)[1]>agile.limits(14,0)[1]
    p=dict(origin=[10,76],items=[dict(kind='LINE',n=200,e=0,alt=200),
                               dict(kind='LINE',n=230,e=0,alt=203)])
    assert compile_plan(p,True).end[1]==203
    p["items"].append(dict(kind='LINE',n=260,e=0,alt=206))
    with pytest.raises(ValueError):compile_plan(p,True)


def test_reproducible_all_drills(sim):
    env,c=sim
    for phase in c['phases']:
        stage=phase['stage_id']
        for seed in (8211,8212):
            a,info=env.reset(seed=seed,options=dict(stage_id=stage))
            b,again=env.reset(seed=seed,options=dict(stage_id=stage))
            np.testing.assert_allclose(a,b)
            assert info['plan']==again['plan']
