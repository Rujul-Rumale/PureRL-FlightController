"""Unit tests for paper figure and Markdown table generation from saved manifests."""

from __future__ import annotations

from pathlib import Path
import tempfile

from src.reporting.paper_artefacts import (
    STAGES_ORDER,
    generate_curriculum_learning_figure,
    generate_frozen_comparison_figure,
    generate_markdown_tables,
    generate_quantization_figure,
)


def _mock_stage_entry(surv: float = 1.0, ct: float = 15.0) -> dict:
    return {
        "survival_rate": surv,
        "mean_return": 5000.0,
        "mean_ct_rms_m": ct,
        "mean_alt_rms_m": 10.0,
    }


def test_generate_figures_and_tables_from_manifests() -> None:
    curr_m = {
        "seed": 42,
        "history": [
            {"total_steps": 65536, "survival_rate": 1.0, "mean_ct_rms_m": 0.0},
            {"total_steps": 131072, "survival_rate": 0.9, "mean_ct_rms_m": 22.0},
        ],
    }
    direct_m = {
        "seed": 42,
        "history": [
            {"total_steps": 65536, "probes": {"S2b_straight_wind": {"survival_rate": 0.4, "mean_ct_rms_m": 95.0}}},
            {"total_steps": 131072, "probes": {"S2b_straight_wind": {"survival_rate": 0.6, "mean_ct_rms_m": 75.0}}},
        ],
    }
    stages_map = {st: _mock_stage_entry(1.0, 20.0) for st in STAGES_ORDER}
    frozen = {
        "stages": STAGES_ORDER,
        "controllers": {
            "pid_c172p_v1": {
                "kind": "pid",
                "stages": stages_map,
                "aggregate": {"mean_survival_rate": 1.0, "mean_return_across_stages": 8000.0, "mean_ct_rms_m_across_track_stages": 35.0},
            },
            "ppo_curriculum_s42": {
                "kind": "ppo_zip",
                "stages": stages_map,
                "aggregate": {"mean_survival_rate": 0.9, "mean_return_across_stages": 7500.0, "mean_ct_rms_m_across_track_stages": 25.0},
            },
            "ppo_direct_s42": {
                "kind": "ppo_zip",
                "stages": {st: _mock_stage_entry(0.5, 60.0) for st in STAGES_ORDER},
                "aggregate": {"mean_survival_rate": 0.5, "mean_return_across_stages": 3000.0, "mean_ct_rms_m_across_track_stages": 60.0},
            },
        },
    }
    exp_rep = {
        "variants": {
            "int8": {"target": "esp32s3", "param_count": 6404, "espdl_bytes": 12176, "num_test_vectors": 192, "max_abs_err": 0.02, "mean_abs_err": 0.005, "rmse": 0.006},
            "int16": {"target": "esp32s3", "param_count": 6404, "espdl_bytes": 22288, "num_test_vectors": 192, "max_abs_err": 0.002, "mean_abs_err": 0.0004, "rmse": 0.0005},
        }
    }
    qcl = {
        "stages": STAGES_ORDER,
        "controllers": {
            "pid_c172p_v1": {"stages": stages_map},
            "ppo_float32": {"stages": stages_map},
            "ppo_int16_espdl": {"stages": stages_map},
            "ppo_int8_espdl": {"stages": stages_map},
        },
    }
    cosim = {
        "total_packets": 1000,
        "fallback_steps": 0,
        "infer_us_p50": 3700.0,
        "infer_us_p95": 4200.0,
        "rtt_us_p50": 3900.0,
        "rtt_us_p95": 4500.0,
        "rtt_us_max": 7000.0,
    }

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        f1 = generate_curriculum_learning_figure([curr_m], direct_m, td / "f1.png")
        f2 = generate_frozen_comparison_figure(frozen, td / "f2.png")
        f3 = generate_quantization_figure(exp_rep, qcl, td / "f3.png")
        md = generate_markdown_tables(frozen, qcl, exp_rep, cosim, td / "tables.md")
        for p in (f1, f2, f3, md):
            assert p.exists() and p.stat().st_size > 200
        text = md.read_text(encoding="utf-8")
        assert "12176" in text and "1000" in text
