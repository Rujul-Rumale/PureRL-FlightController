"""Host-side firmware co-simulation runtime running quantized/float policy over UDP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import time
import sys
from typing import Callable

from esp_ppq.api import espdl_quantize_torch
from esp_ppq.executor import TorchExecutor
import numpy as np
import torch

from embedded.common.protocol import (
    OBS_PACKET_SIZE,
    ActionPacket,
    ObservationPacket,
    ProtocolError,
    SafetyMonitor,
)
from src.export.quantize import load_actor_from_zip, make_quantized_predictor


class HostAutopilotRuntime:
    """UDP process-boundary host runtime executing embedded-equivalent neural inference."""

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        host: str = "127.0.0.1",
        port: int = 0,
        timeout_ms: int = 100,
    ) -> None:
        self.predict_fn = predict_fn
        self.monitor = SafetyMonitor(timeout_ms=timeout_ms)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.settimeout(0.2)
        self.host, self.port = self.sock.getsockname()
        self.packets_served = 0
        self.errors = 0

    def handle_packet(self, payload: bytes) -> bytes:
        t0 = time.perf_counter()
        pkt = ObservationPacket.unpack(payload)
        self.monitor.validate_incoming_obs(pkt)
        raw_act = self.predict_fn(pkt.obs)
        safe_act, flags = self.monitor.clamp_or_fallback(raw_act)
        infer_us = int((time.perf_counter() - t0) * 1_000_000)
        self.packets_served += 1
        return ActionPacket(
            seq=pkt.seq,
            timestamp_ms=pkt.timestamp_ms,
            infer_us=infer_us,
            actions=safe_act,
            flags=flags,
        ).pack()

    def serve_forever(self, max_packets: int | None = None) -> None:
        try:
            while max_packets is None or self.packets_served < max_packets:
                try:
                    data, addr = self.sock.recvfrom(4096)
                except TimeoutError:
                    continue
                if data == b"STOP":
                    self.sock.sendto(b"BYE", addr)
                    break
                if data == b"PING":
                    self.sock.sendto(b"PONG", addr)
                    continue
                if data == b"RESET":
                    self.monitor = SafetyMonitor(timeout_ms=self.monitor.timeout_ms)
                    self.sock.sendto(b"OK", addr)
                    continue
                try:
                    reply = self.handle_packet(data)
                    self.sock.sendto(reply, addr)
                except ProtocolError:
                    self.errors += 1
        finally:
            self.sock.close()


def build_predictor_from_model_zip(
    model_zip: str | Path,
    quantize_bits: int | None = 8,
    calib_npz: str | Path | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    actor = load_actor_from_zip(model_zip)
    if quantize_bits is None:
        return actor.predict_action
    if calib_npz is not None and Path(calib_npz).exists():
        data = np.load(calib_npz)
        calib_arr = data["test_obs"] if "test_obs" in data else data["calib_obs"]
        calib = [torch.from_numpy(r).unsqueeze(0) for r in calib_arr]
    else:
        rng = np.random.default_rng(42)
        calib = [torch.from_numpy(rng.normal(0.0, 0.6, size=(1, actor.net[0].in_features)).astype(np.float32)) for _ in range(64)]

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        espdl_path = Path(tmp) / f"runtime_int{quantize_bits}.espdl"
        qgraph = espdl_quantize_torch(
            model=actor,
            espdl_export_file=str(espdl_path),
            calib_dataloader=calib,
            calib_steps=len(calib),
            input_shape=[1, actor.net[0].in_features],
            target="esp32s3",
            num_of_bits=int(quantize_bits),
            device="cpu",
            verbose=0,
        )
        executor = TorchExecutor(graph=qgraph, device="cpu")
        return make_quantized_predictor(executor)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Host UDP neural autopilot co-simulation runtime")
    parser.add_argument("--model-zip", required=True)
    parser.add_argument("--quantize-bits", type=int, default=8)
    parser.add_argument("--calib-npz", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19001)
    parser.add_argument("--port-file", default=None)
    args = parser.parse_args()

    bits = None if args.quantize_bits <= 0 else args.quantize_bits
    predict_fn = build_predictor_from_model_zip(args.model_zip, bits, args.calib_npz)
    rt = HostAutopilotRuntime(predict_fn=predict_fn, host=args.host, port=args.port)
    if args.port_file:
        Path(args.port_file).write_text(json.dumps({"host": rt.host, "port": rt.port}), encoding="utf-8")
    print(f"READY {rt.host}:{rt.port}", flush=True)
    rt.serve_forever()


if __name__ == "__main__":
    main()
