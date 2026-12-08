"""Unit tests for ESP-DL INT8/INT16 policy export and tensor parity."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch.nn as nn

from src.export.quantize import export_and_verify_actor, make_quantized_predictor
from src.rl.policies import ClippedActorMLP
from src.sim import ACTION_DIM, OBS_DIM


def test_clip_actor_exports_int8_and_int16_with_bounded_parity() -> None:
    actor = ClippedActorMLP(
        [
            nn.Linear(OBS_DIM, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, ACTION_DIM),
            nn.Hardtanh(-1.0, 1.0),
        ]
    )
    rng = np.random.default_rng(7)
    calib = rng.normal(0.0, 0.8, size=(64, OBS_DIM)).astype(np.float32)
    test_obs = rng.normal(0.0, 0.8, size=(32, OBS_DIM)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        report = export_and_verify_actor(
            actor=actor,
            calib_obs=calib,
            test_obs=test_obs,
            out_dir=tmp,
            model_stem="test_actor",
        )
        assert report["param_count"] == (30 * 64 + 64) + (64 * 64 + 64) + (64 * 4 + 4)
        for bit_key in ("int8", "int16"):
            v = report["variants"][bit_key]
            assert Path(v["espdl_file"]).exists()
            assert v["espdl_bytes"] > 5000
            assert v["rmse"] < 0.05

        pred8 = make_quantized_predictor(report["_executors"][8])
        y = pred8(test_obs[0])
        assert y.shape == (ACTION_DIM,)
        assert np.all((y >= -1.0) & (y <= 1.0))


def test_committed_policy_test_vectors_fixture_valid() -> None:
    fixture = Path("tests/fixtures/policy_test_vectors.npz")
    if not fixture.exists():
        return
    data = np.load(fixture)
    for key in ("test_obs", "float32_outputs", "int8_outputs", "int16_outputs"):
        assert key in data
        assert np.all(np.isfinite(data[key]))
    assert data["test_obs"].shape[1] == OBS_DIM
    assert data["int8_outputs"].shape[1] == ACTION_DIM
    diff8 = np.abs(data["float32_outputs"] - data["int8_outputs"])
    assert float(np.sqrt(np.mean(diff8**2))) < 0.05
