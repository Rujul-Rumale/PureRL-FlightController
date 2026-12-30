"""Continuous lightweight host PC & per-core CPU clock telemetry logger.

Appends one JSON record every `--interval-s` seconds to `experiments/runs/rev8_goal_v2/pc_telemetry.jsonl`
capturing Windows per-core `% Processor Performance` (and estimated GHz = base_mhz * perf / 100000),
`% Processor Utility`, available RAM (MB), and ACPI thermal zone temperatures (deg C).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "experiments" / "runs" / "rev8_goal_v2" / "pc_telemetry.jsonl"

_PS_CMD = (
    "$c = Get-Counter -Counter "
    "'\\Processor Information(*)\\% Processor Performance',"
    "'\\Processor Information(*)\\Processor Frequency',"
    "'\\Processor Information(*)\\% Processor Utility',"
    "'\\Memory\\Available MBytes',"
    "'\\Thermal Zone Information(*)\\Temperature' "
    "-SampleInterval 1 -MaxSamples 1 -ErrorAction SilentlyContinue; "
    "$c.CounterSamples | ForEach-Object { "
    "[PSCustomObject]@{Path=$_.Path; Inst=$_.InstanceName; Val=$_.CookedValue} "
    "} | ConvertTo-Json -Compress"
)


def sample_once() -> dict:
    raw = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", _PS_CMD],
        text=True,
        timeout=20,
    )
    items = json.loads(raw) if raw.strip() else []
    if isinstance(items, dict):
        items = [items]

    base_mhz: dict[str, float] = {}
    perf_pct: dict[str, float] = {}
    util_pct: dict[str, float] = {}
    thermals_c: dict[str, float] = {}
    avail_mb = None

    for item in items:
        path = str(item.get("Path", "")).lower()
        inst = str(item.get("Inst", ""))
        val = float(item.get("Val", 0.0))
        if "\\processor frequency" in path:
            base_mhz[inst] = val
        elif "\\% processor performance" in path:
            perf_pct[inst] = val
        elif "\\% processor utility" in path:
            util_pct[inst] = val
        elif "available mbytes" in path:
            avail_mb = val
        elif "thermal zone information" in path and "temperature" in path:
            # Windows reports Thermal Zone Temperature in Kelvin (or tenths of Kelvin if > 1000)
            c_val = (val / 10.0 - 273.15) if val > 1000.0 else (val - 273.15)
            thermals_c[inst] = round(c_val, 2)

    cores: dict[str, dict] = {}
    for inst in sorted(perf_pct):
        if inst in ("_total", "0,_total"):
            continue
        # Intel hybrid CPPC reports % Processor Performance relative to 2000 MHz CPPC ref on P/E cores
        # Report raw nominal, raw perf_pct, and effective GHz on nominal base & 2000 MHz CPPC scale.
        nom = base_mhz.get(inst, 2000.0)
        p = perf_pct[inst]
        cores[inst] = {
            "nominal_mhz": nom,
            "perf_pct": round(p, 2),
            "utility_pct": round(util_pct.get(inst, 0.0), 2),
            "est_ghz_nominal": round(nom * p / 100000.0, 3),
            "est_ghz_cppc2000": round(2000.0 * p / 100000.0, 3),
        }

    return {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "total_perf_pct": round(perf_pct.get("_total", 0.0), 2),
        "total_utility_pct": round(util_pct.get("_total", 0.0), 2),
        "avail_ram_mb": round(avail_mb, 1) if avail_mb is not None else None,
        "thermals_c": thermals_c,
        "cores": cores,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--interval-s", type=float, default=30.0)
    ap.add_argument("--max-samples", type=int, default=0, help="0 = run continuously until stopped")
    ap.add_argument("--keep-awake", action="store_true", help="Assert ES_SYSTEM_REQUIRED while logging")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    try:
        while True:
            if args.keep_awake:
                try:
                    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
                except Exception:
                    pass
            try:
                rec = sample_once()
                with args.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                n += 1
                if n == 1 or n % 10 == 0:
                    p_vals = [v["est_ghz_cppc2000"] for k, v in rec["cores"].items() if k in {f"0,{i}" for i in range(8)}]
                    e_vals = [v["est_ghz_cppc2000"] for k, v in rec["cores"].items() if k not in {f"0,{i}" for i in range(8)}]
                    print(
                        f"[telemetry #{n}] {rec['ts_utc']} total_perf={rec['total_perf_pct']}% "
                        f"util={rec['total_utility_pct']}% P_max={max(p_vals, default=0):.2f}GHz "
                        f"E_max={max(e_vals, default=0):.2f}GHz ram_free={rec['avail_ram_mb']}MB "
                        f"thermals={rec['thermals_c']}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[telemetry error] {exc}", flush=True)
            if args.max_samples and n >= args.max_samples:
                break
            time.sleep(max(1.0, args.interval_s - 1.0))
    finally:
        if args.keep_awake:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
