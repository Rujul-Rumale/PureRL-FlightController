"""Software-in-the-loop (SIL) runner connecting FixedWingEnv to HostAutopilotRuntime over UDP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from embedded.common.protocol import ACTION_PACKET_SIZE, ActionPacket, ObservationPacket
from src.envs import FixedWingEnv


def run_udp_cosim(
    model_zip: str | Path,
    stages: list[str],
    seed: int = 2001,
    quantize_bits: int = 8,
    calib_npz: str | Path | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Launch HostAutopilotRuntime subprocess and fly closed-loop episodes over UDP."""
    with tempfile.TemporaryDirectory() as tmp:
        port_file = Path(tmp) / "runtime_port.json"
        cmd = [
            sys.executable,
            "-m",
            "embedded.host_runtime.runtime",
            "--model-zip",
            str(model_zip),
            "--quantize-bits",
            str(quantize_bits),
            "--port",
            "0",
            "--port-file",
            str(port_file),
        ]
        if calib_npz is not None:
            cmd.extend(["--calib-npz", str(calib_npz)])

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        try:
            deadline = time.perf_counter() + 40.0
            while not port_file.exists():
                if time.perf_counter() > deadline:
                    raise TimeoutError("HostAutopilotRuntime did not become ready in time")
                if proc.poll() is not None:
                    raise RuntimeError(f"Runtime exited early: {proc.stderr.read() if proc.stderr else ''}")
                time.sleep(0.1)

            endpoint = json.loads(port_file.read_text(encoding="utf-8"))
            addr = (endpoint["host"], int(endpoint["port"]))

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(2.0)

            env = FixedWingEnv()
            stage_results: dict[str, Any] = {}
            rtt_us_all: list[float] = []
            infer_us_all: list[int] = []
            fallback_steps = 0
            seq = 1

            for st in stages:
                sock.sendto(b"RESET", addr)
                ack, _ = sock.recvfrom(64)
                if ack != b"OK":
                    raise RuntimeError(f"Unexpected RESET ack: {ack!r}")

                obs, _ = env.reset(seed=seed, options={"stage_id": st})
                done = False
                steps = 0
                ep_ret = 0.0
                ct_sq = []
                alt_sq = []
                violations = []
                t_sim_ms = 0

                while not done:
                    pkt = ObservationPacket(seq=seq, timestamp_ms=t_sim_ms, obs=obs).pack()
                    t0 = time.perf_counter()
                    sock.sendto(pkt, addr)
                    reply, _ = sock.recvfrom(ACTION_PACKET_SIZE)
                    rtt_us = (time.perf_counter() - t0) * 1_000_000.0
                    act_pkt = ActionPacket.unpack(reply)
                    if act_pkt.seq != seq:
                        raise RuntimeError(f"Seq mismatch sent {seq} got {act_pkt.seq}")

                    rtt_us_all.append(rtt_us)
                    infer_us_all.append(act_pkt.infer_us)
                    if act_pkt.flags != 0:
                        fallback_steps += 1

                    obs, reward, terminated, truncated, info = env.step(act_pkt.actions)
                    ep_ret += float(reward)
                    steps += 1
                    seq += 1
                    t_sim_ms += 20
                    st_obj = info["sim_state"]
                    ref = info["ref"]
                    ct_sq.append(float(info["cross_track_err_m"]) ** 2)
                    alt_sq.append((ref.alt_sl_ref_m - st_obj.altitude_sl_m) ** 2)
                    if info["envelope_violations"]:
                        violations.extend(info["envelope_violations"])
                    done = bool(terminated or truncated)

                stage_results[st] = {
                    "steps": steps,
                    "survived": len(violations) == 0,
                    "return": float(ep_ret),
                    "ct_rms_m": float(np.sqrt(np.mean(ct_sq))),
                    "alt_rms_m": float(np.sqrt(np.mean(alt_sq))),
                    "violations": sorted(set(violations)),
                }

            sock.sendto(b"STOP", addr)
            sock.recvfrom(64)
            sock.close()

            payload = {
                "model_zip": str(model_zip),
                "quantize_bits": quantize_bits,
                "seed": seed,
                "total_packets": len(rtt_us_all),
                "fallback_steps": fallback_steps,
                "rtt_us_p50": float(np.percentile(rtt_us_all, 50)),
                "rtt_us_p95": float(np.percentile(rtt_us_all, 95)),
                "rtt_us_max": float(np.max(rtt_us_all)),
                "infer_us_p50": float(np.percentile(infer_us_all, 50)),
                "infer_us_p95": float(np.percentile(infer_us_all, 95)),
                "stages": stage_results,
            }
            if out_path is not None:
                p = Path(out_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return payload
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UDP host SIL co-simulation")
    parser.add_argument("--model-zip", required=True)
    parser.add_argument("--quantize-bits", type=int, default=8)
    parser.add_argument("--calib-npz", default=None)
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--out", default="experiments/host_cosim_results.json")
    args = parser.parse_args()

    res = run_udp_cosim(
        model_zip=args.model_zip,
        stages=["S1_attitude", "S2a_straight_calm", "S2b_straight_wind", "S3_level_flight", "S6_geometric_paths", "S7_waypoints"],
        seed=args.seed,
        quantize_bits=args.quantize_bits,
        calib_npz=args.calib_npz,
        out_path=args.out,
    )
    print(
        f"Host UDP cosim done: packets={res['total_packets']} fallbacks={res['fallback_steps']} "
        f"rtt_p50={res['rtt_us_p50']:.0f}us infer_p50={res['infer_us_p50']:.0f}us"
    )


if __name__ == "__main__":
    main()
