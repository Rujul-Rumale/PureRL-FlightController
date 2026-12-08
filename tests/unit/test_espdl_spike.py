"""Unit tests verifying Phase 0 ESP-DL MLP export feasibility for ESP32-S3."""

from scripts.spike_espdl_mlp import run_export_spike


def test_tiny_mlp_relu_int8_exports_for_esp32s3() -> None:
    res = run_export_spike(activation="relu", num_bits=8)
    assert res["params"] == 5508
    assert int(res["espdl_bytes"]) > 0
    assert float(res["max_abs_err"]) < 0.05


def test_tiny_mlp_tanh_int8_exports_for_esp32s3() -> None:
    res = run_export_spike(activation="tanh", num_bits=8)
    assert res["params"] == 5508
    assert int(res["espdl_bytes"]) > 0
    assert float(res["max_abs_err"]) < 0.05


def test_tiny_mlp_tanh_int16_exports_for_esp32s3() -> None:
    res = run_export_spike(activation="tanh", num_bits=16)
    assert res["params"] == 5508
    assert int(res["espdl_bytes"]) > 0
    assert float(res["max_abs_err"]) < 0.01
