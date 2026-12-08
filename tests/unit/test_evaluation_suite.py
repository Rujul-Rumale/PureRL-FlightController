"""Unit tests for the frozen evaluation suite and multi-controller comparison."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from src.evaluation.suite import run_frozen_suite


def test_frozen_suite_evaluates_pid_and_custom_policy_identically() -> None:
    suite_cfg = json.loads(
        Path("configs/evaluation/frozen_test_suite.json").read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory() as tmp:
        out_p = Path(tmp) / "frozen_eval.json"
        res = run_frozen_suite(
            suite_cfg=suite_cfg,
            controllers=[
                {"name": "pid_c172p_v1", "kind": "pid", "path": "configs/evaluation/pid_c172p.json"},
                {
                    "name": "trim_const",
                    "kind": "callable",
                    "fn": lambda _obs: np.array([0.042, 0.093, -0.008, 0.266], dtype=np.float32),
                },
            ],
            out_path=out_p,
            seeds_override=[2001],
            stages_override=["S1_attitude", "S2a_straight_calm"],
        )
        assert out_p.exists()
        assert res["test_seeds"] == [2001]
        assert "pid_c172p_v1" in res["controllers"]
        assert "trim_const" in res["controllers"]
        pid_s2a = res["controllers"]["pid_c172p_v1"]["stages"]["S2a_straight_calm"]
        assert pid_s2a["survival_rate"] == 1.0
        assert len(pid_s2a["episodes"]) == 1
