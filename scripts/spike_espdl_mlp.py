"""Bounded ESP-DL export and quantization feasibility spike for a tiny MLP."""

from __future__ import annotations

import os
import tempfile
import numpy as np
import torch
import torch.nn as nn
from esp_ppq.api import espdl_quantize_torch
from esp_ppq.executor import TorchExecutor


class TinyPolicyMLP(nn.Module):
    """Minimal 2-hidden-layer MLP actor representative of an embedded flight policy."""

    def __init__(
        self,
        obs_dim: int = 16,
        hidden_dim: int = 64,
        act_dim: int = 4,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        act_cls = nn.Tanh if activation == "tanh" else nn.ReLU
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            act_cls(),
            nn.Linear(hidden_dim, hidden_dim),
            act_cls(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_export_spike(
    activation: str = "tanh",
    num_bits: int = 8,
    out_dir: str | None = None,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Quantize and export TinyPolicyMLP to .espdl for esp32s3 and measure parity."""
    torch.manual_seed(seed)
    model = TinyPolicyMLP(obs_dim=16, hidden_dim=64, act_dim=4, activation=activation)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())
    calib = [torch.randn(1, 16) * 0.5 for _ in range(128)]

    cleanup = False
    if out_dir is None:
        tmp = tempfile.TemporaryDirectory()
        out_dir = tmp.name
        cleanup = True

    try:
        espdl_path = os.path.join(out_dir, f"tiny_mlp_{activation}_int{num_bits}.espdl")
        qgraph = espdl_quantize_torch(
            model=model,
            espdl_export_file=espdl_path,
            calib_dataloader=calib,
            calib_steps=len(calib),
            input_shape=[1, 16],
            target="esp32s3",
            num_of_bits=num_bits,
            device="cpu",
            verbose=0,
        )
        file_bytes = os.path.getsize(espdl_path)
        executor = TorchExecutor(graph=qgraph, device="cpu")

        errs = []
        with torch.no_grad():
            for sample in calib[:32]:
                y_float = model(sample).numpy()
                y_quant = executor(sample)[0].detach().numpy()
                errs.append(np.abs(y_float - y_quant))
        err_arr = np.concatenate(errs, axis=0)
        return {
            "activation": activation,
            "num_bits": num_bits,
            "params": param_count,
            "espdl_bytes": file_bytes,
            "max_abs_err": float(err_arr.max()),
            "mean_abs_err": float(err_arr.mean()),
            "rmse": float(np.sqrt((err_arr**2).mean())),
        }
    finally:
        if cleanup:
            tmp.cleanup()


def main() -> None:
    print(f"torch={torch.__version__}")
    with tempfile.TemporaryDirectory() as tmpdir:
        for act in ("relu", "tanh"):
            for bits in (8, 16):
                res = run_export_spike(activation=act, num_bits=bits, out_dir=tmpdir)
                print(res)


if __name__ == "__main__":
    main()
