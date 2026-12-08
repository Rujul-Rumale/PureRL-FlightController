"""Integration tests for UDP protocol safety bounds and host-firmware SIL co-simulation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from embedded.common.protocol import (
    ActionPacket,
    ObservationPacket,
    ProtocolError,
    SAFE_TRIM_ACTION,
    SafetyMonitor,
)
from scripts.run_host_cosim import run_udp_cosim
from src.rl.trainer import build_ppo_model, build_vec_env


def test_protocol_rejects_corrupt_version_or_nan() -> None:
    obs = np.zeros(30, dtype=np.float32)
    raw = bytearray(ObservationPacket(seq=1, timestamp_ms=20, obs=obs).pack())
    raw[4] = 99  # corrupt version
    with pytest.raises(ProtocolError):
        ObservationPacket.unpack(bytes(raw))

    obs_nan = obs.copy()
    obs_nan[0] = np.nan
    with pytest.raises(ProtocolError):
        ObservationPacket(seq=2, timestamp_ms=40, obs=obs_nan).pack()

    mon = SafetyMonitor(timeout_ms=50)
    assert mon.validate_incoming_obs(ObservationPacket(seq=1, timestamp_ms=0, obs=obs))
    assert not mon.validate_incoming_obs(ObservationPacket(seq=1, timestamp_ms=20, obs=obs))
    fb, flags = mon.clamp_or_fallback(np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32))
    assert flags == 1
    assert np.allclose(fb, SAFE_TRIM_ACTION)

    apkt = ActionPacket.unpack(ActionPacket(seq=5, timestamp_ms=100, infer_us=250, actions=SAFE_TRIM_ACTION).pack())
    assert apkt.seq == 5 and apkt.infer_us == 250


def test_host_udp_cosim_end_to_end() -> None:
    cfg = json.loads(Path("configs/training/ppo_curriculum.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        vec = build_vec_env(cfg, stage_id="S1_attitude", stage_mix=None, seed=9, n_envs=1)
        try:
            model = build_ppo_model(cfg, vec, seed=9)
            zip_path = Path(tmp) / "smoke_model.zip"
            model.save(str(zip_path))
        finally:
            vec.close()

        res = run_udp_cosim(
            model_zip=zip_path,
            stages=["S1_attitude"],
            seed=2001,
            quantize_bits=8,
            out_path=Path(tmp) / "cosim.json",
        )
        assert res["total_packets"] > 100
        assert res["fallback_steps"] == 0
        assert (Path(tmp) / "cosim.json").exists()
