# ESP-DL Export & Quantization Feasibility Spike (`A-011` Spike)

**Status:** Passed bounded Phase 0 feasibility check (host export & simulated quantization parity only)  
**Target MCU:** ESP32-S3  
**Verified Toolchain:** `torch==2.15.0+cpu`, `onnx==1.19.1`, `onnxruntime==1.32.0`, `esp-ppq==1.3.15`  
**Reproducible Script:** [scripts/spike_espdl_mlp.py](../scripts/spike_espdl_mlp.py)  
**Tests:** [tests/unit/test_espdl_spike.py](../tests/unit/test_espdl_spike.py)

---

## 1. Objective & Scope Boundary

Per `PROJECT_PLAN.md` (§7, §10 Phase 0) and `KICKOFF_PROMPT.md` Item 3, this spike verifies whether a tiny PyTorch MLP representative of a compact fixed-wing flight-control actor can be quantized and exported into Espressif's `.espdl` format for `target="esp32s3"` using `esp-ppq`, without building the full embedded ESP-IDF application yet.

---

## 2. Candidate Tiny MLP Architecture

- **Input:** `float32` tensor of shape `(1, 16)` (fixed batch size `1`, representing normalized flight state + reference errors).
- **Hidden Layers:** `Linear(16, 64) -> Act -> Linear(64, 64) -> Act`
- **Output Head:** `Linear(64, 4) -> Tanh()` (bounded continuous normalized actuator commands in `[-1, 1]`)
- **Total Parameters:** `5,508`
- **ONNX Operators Generated:** `6` operators total (`3 × Gemm` + `3 × ReLU` or `3 × Tanh`).
- **Activations Tested:** `ReLU` and `Tanh` (both in `INT8` and `INT16`).

---

## 3. Observed Export & Parity Results (`esp-ppq==1.3.15`, `target="esp32s3"`)

Calibration used 128 synthetic Gaussian samples (`torch.randn(1, 16) * 0.5`, per-run `torch.manual_seed(42)`), and parity was evaluated on the first 32 calibration samples comparing PyTorch float32 output against `esp_ppq.executor.TorchExecutor(qgraph)` quantized simulation output.

| Variant | Precision | Total Ops / Quantized Ops | `.espdl` File Size (Bytes) | Max Abs Error | Mean Abs Error | RMSE | Export Status |
|---|---|---|---|---|---|---|---|
| `mlp_relu_int8` | `num_of_bits=8` | 6 / 6 | 9,456 | 0.031328 | 0.002206 | 0.005634 | **Success** |
| `mlp_relu_int16` | `num_of_bits=16` | 6 / 6 | 19,296 | 0.000129 | 0.000064 | 0.000073 | **Success** |
| `mlp_tanh_int8` | `num_of_bits=8` | 6 / 6 | 10,912 | 0.045656 | 0.003045 | 0.006019 | **Success** |
| `mlp_tanh_int16` | `num_of_bits=16` | 6 / 6 | 28,672 | 0.000687 | 0.000195 | 0.000245 | **Success** |

### Key Technical Observations

1. **Operator compatibility:** `Gemm`, `Relu`, and `Tanh` all quantize and export cleanly for `target="esp32s3"`. `esp-ppq` automatically invokes `ESPDL LUT Fusion Pass` for `Tanh` in INT8 (8-bit look-up table), explaining the `10,912` vs `9,456` byte `.espdl` size difference.
2. **Batch size constraint:** ESP-DL targets static batch size `1` (`input_shape=[1, 16]`).
3. **Export path note:** `espdl_quantize_torch` internally invokes PyTorch's legacy TorchScript ONNX exporter (emitting a `DeprecationWarning` under PyTorch 2.15). Both `ReLU` and `Tanh` MLPs exported cleanly without operator fallbacks.

---

## 4. Commands & Verification

```powershell
.\.venv\Scripts\python.exe scripts\spike_espdl_mlp.py
.\.venv\Scripts\python.exe -m pytest tests\unit\test_espdl_spike.py
```

All 3 tests in `tests/unit/test_espdl_spike.py` pass.

---

## 5. Limitations & Open Risks

- **Simulated vs. on-target parity:** `TorchExecutor` in `esp-ppq` verifies *quantized graph simulation* on the host, **not** execution inside the C++ `esp-dl` runtime or on physical ESP32-S3 silicon.
- **ESP-IDF not yet verified locally:** `idf.py` is not installed on the current workstation (`where.exe idf.py` returned not found). Cross-compilation of the ESP32-S3 firmware (`A-014`) will require ESP-IDF + `esp-dl` component installation or Docker/CI setup.
- **Closed-loop sensitivity:** INT8 `Tanh` LUT error on an uncalibrated random weight init reached `max_abs=0.045656` (`mean_abs=0.003045`); therefore both `INT8` and `INT16` (or QAT / `ReLU` hidden layers) must be evaluated closed-loop in JSBSim (`A-012`), not judged solely by open-loop tensor error.
