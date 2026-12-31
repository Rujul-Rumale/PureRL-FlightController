import json
from types import SimpleNamespace
import numpy as np
import pytest
from study.run import controllers, specs, OUT
from study.analyze import paired, METRICS, qualify
from study.network import predict,layers
from study.export import image
from src.rl.goal_env_wrapper import REV8GoalWrapper


def test_frozen_settings_and_independence():
    assert [c[1] for c in controllers()] == ["pid_l1","l1_tecs","ppo","ppo_mem_aw","ppo_mem_aw","ppo_res"]
    seeds=[{t["ep_seed"] for t in specs(s,8)} for s in ("train","dev","confirm","final")]
    assert len(set.union(*seeds))==4*48


def test_observer_works_without_truth():
    w=object.__new__(REV8GoalWrapper)
    w._dt=.02
    w.anti_windup=True
    w._last_exec_u=np.ones(5)
    w._ct_int=w._ias_int=w._alt_int=1.
    meas=SimpleNamespace(ground_speed_mps=12,ground_track_rad=0,yaw_rad=0,ias_mps=11)
    out=w._compute_memory_vec(np.ones(44),meas)
    np.testing.assert_allclose(out,[np.exp(-.02/12)]*3+[1/6,0],atol=1e-6)


def test_small_sample_is_not_proof():
    rows={i:dict.fromkeys(METRICS,1.) for i in range(6)}
    r=paired(rows,rows)
    assert r["empirical_flight"] and not r["interval_flight"]
    with pytest.raises(ValueError):
        paired(rows,{})
    assert qualify({},[])=={}


def test_all_exports():
    rows=json.loads((OUT/"screen.json").read_text())
    assert len(rows)==138
    for r in rows:
        d=r["inputs"]
        y=predict(r["path"],r["fmt"])(np.array([[5.]*d,[-5.]*d],np.float32))
        assert y.shape==(2,5) and np.all(np.abs(y)<=1)
        if r["fmt"]=="int8":
            assert len(image(layers(r["path"],"int8")))+d+2*r["width"]==r["bram"]
            assert (r["width"]<=32)==(r["bram"]<=4096)


def test_acceptance_needs_verified_board_evidence():
    key = "d49_w16_s4_int8"
    results = {key: {"paired": {"empirical_flight": True}}}
    board = dict(model=key, mode="SPI", board="fixture", n=10000, max_us=10000,
                 flash_bytes=30000, flash_limit=40000, peak_ram_bytes=512, ram_limit=1024,
                 hil_pass="yes", routed="yes", logic_used=10, logic_total=15, bram_bits=12288,
                 fmax_mhz=4, placement="fixture", routing="fixture")
    assert qualify(results,[board]) == {"fixture/SPI": key}
    for field, value in [("max_us",10001),("n",9999),("peak_ram_bytes",""),("hil_pass","no"),
                         ("bram_bits",40960),("logic_used",16),("routed","no"),("mode","PID")]:
        assert not qualify(results,[{**board,field:value}])


def test_archive_roundtrip(tmp_path):
    import hashlib
    import tarfile
    from study.archive import verify

    source = tmp_path / "sensor.json"
    source.write_bytes(b"123")
    with tarfile.open(tmp_path/"test.tar.gz", "w:gz") as archive:
        archive.add(source, arcname=source.name)
    data = (tmp_path/"test.tar.gz").read_bytes()
    manifest = []
    for i,part in enumerate([data[:19],data[19:]],1):
        name = f"project.tar.gz.{i:03d}"
        (tmp_path/name).write_bytes(part)
        manifest.append(hashlib.sha256(part).hexdigest()+"  "+name)
    (tmp_path/"SHA256SUMS").write_text("\n".join(manifest))
    assert verify(tmp_path,compare=tmp_path) == dict(parts=2,files=1,bytes=3)
    dst = tmp_path/"restored"
    verify(tmp_path,restore=dst)
    assert (dst/source.name).read_bytes()==source.read_bytes()
    with pytest.raises(FileExistsError):
        verify(tmp_path,restore=dst)
    (tmp_path/name).write_bytes(b"altered")
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_legacy_and_rev8_ram_selectors():
    from scripts.check_fpga_actor import wrapper
    assert "read_addr[10:9]" in wrapper(8,[5,9,7],2)
    v=wrapper(32,[7,10,9],7,inputs=44)
    assert "read_addr[11:9]" in v and ".INPUTS_N(44)" in v
    with pytest.raises(ValueError):
        wrapper(64,[6,9,7],9,inputs=49)


def test_bench_reader_rejects_bad_counts_and_mixed_models():
    from study.hil import benchmark_rows
    head="board,model,mode,n,median_us,p95_us,p99_us,max_us,late10,late20"
    lines=[head]+[f"onboard,fixture,{mode},10000,1,2,3,4,0,0"
                  for mode in ["PID","L1_TECS","software","SPI"]]
    assert len(benchmark_rows(lines,"fixture","spi"))==4
    with pytest.raises(ValueError):
        benchmark_rows(lines[:-1],"fixture","spi")
    with pytest.raises(ValueError):
        benchmark_rows(lines,"other","spi")
    with pytest.raises(ValueError):
        benchmark_rows([s.replace("10000","9999") for s in lines],"fixture","spi")
