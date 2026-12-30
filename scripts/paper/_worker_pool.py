"""Shared multiprocessing spawn pool and single-thread pinning utilities for paper scripts.

This module enforces single-threaded OpenMP/BLAS/MKL/PyTorch inside every spawned
worker BEFORE importing torch, numpy, jsbsim, or matplotlib, avoiding thread
oversubscription across CPU cores and automatically backing off if active REV8
training has a fresh heartbeat without a final manifest.json.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable, TypeVar

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_S81_RUN_DIR = REPO_ROOT / "experiments" / "runs" / "rev8_altitude_s81"
T = TypeVar("T")
R = TypeVar("R")

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def boost_windows_worker() -> None:
    """Opt Windows 11 process out of EcoQoS E-core throttling & keep system active."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        import ctypes.wintypes as wt

        class _PPT(ctypes.Structure):
            _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.SetProcessInformation.argtypes = [wt.HANDLE, wt.DWORD, ctypes.c_void_p, wt.DWORD]
        k32.SetProcessInformation.restype = wt.BOOL
        k32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
        k32.SetPriorityClass.restype = wt.BOOL
        h = k32.GetCurrentProcess()
        p = _PPT(1, 1, 0)
        k32.SetProcessInformation(h, 4, ctypes.byref(p), ctypes.sizeof(p))
        k32.SetPriorityClass(h, 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS
        k32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    except Exception:
        pass


def pin_single_thread_env(mpl_cache: Path | None = None) -> None:
    """Pin BLAS/OpenMP thread environment variables before native extension imports."""
    boost_windows_worker()
    for key in _THREAD_ENV_VARS:
        os.environ[key] = "1"
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("KMP_WARNINGS", "0")
    cache_dir = mpl_cache or (REPO_ROOT / ".mplcache")
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def worker_initializer(repo_root_str: str | None = None) -> None:
    """Initialize each spawned worker with 1-thread BLAS and PyTorch settings."""
    pin_single_thread_env()
    if repo_root_str and repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def detect_worker_budget(
    requested_workers: int | None = None,
    *,
    fresh_heartbeat_s: float = 900.0,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Choose ProcessPoolExecutor worker count safely based on host training state."""
    cpu_count = int(os.cpu_count() or 12)
    target_dir = run_dir or DEFAULT_S81_RUN_DIR
    manifest_exists = (target_dir / "manifest.json").exists()
    hb_path = target_dir / "heartbeat.json"
    hb_age_s: float | None = None
    hb_stage: str | None = None
    if hb_path.exists():
        try:
            stat = hb_path.stat()
            hb_age_s = max(0.0, time.time() - stat.st_mtime)
            hb_data = json.loads(hb_path.read_text(encoding="utf-8"))
            hb_stage = hb_data.get("stage")
        except Exception:
            pass

    training_active = (
        (not manifest_exists)
        and (hb_age_s is not None)
        and (hb_age_s < fresh_heartbeat_s)
    )
    auto_workers = max(4, cpu_count - 4) if training_active else cpu_count
    chosen = int(requested_workers) if requested_workers and requested_workers > 0 else auto_workers
    return {
        "cpu_count": cpu_count,
        "max_workers": chosen,
        "auto_workers": auto_workers,
        "training_active": training_active,
        "manifest_exists": manifest_exists,
        "heartbeat_age_s": round(hb_age_s, 1) if hb_age_s is not None else None,
        "heartbeat_stage": hb_stage,
    }


class PaperWorkerPool:
    """Reusable single-thread-pinned ProcessPoolExecutor (spawn) across multiple phases."""

    def __init__(self, max_workers: int | None = None) -> None:
        pin_single_thread_env()
        self.budget = detect_worker_budget(max_workers)
        self.n_workers = self.budget["max_workers"]
        self._executor: ProcessPoolExecutor | None = None

    def __enter__(self) -> PaperWorkerPool:
        if self.n_workers > 1:
            ctx = multiprocessing.get_context("spawn")
            self._executor = ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=ctx,
                initializer=worker_initializer,
                initargs=(str(REPO_ROOT),),
            )
        else:
            worker_initializer(str(REPO_ROOT))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._executor is not None:
            self._executor.__exit__(exc_type, exc, tb)
            self._executor = None

    def run(
        self,
        tasks: Iterable[T],
        worker_fn: Callable[[T], R],
        *,
        sort_key: Callable[[R], Any] | None = None,
        label: str = "tasks",
    ) -> list[R]:
        task_list = list(tasks)
        if not task_list:
            return []
        t0 = time.perf_counter()
        eff_workers = min(self.n_workers, len(task_list))
        print(
            f"[{label}] dispatching {len(task_list)} tasks across pool({eff_workers}/{self.n_workers} workers, "
            f"cpus={self.budget['cpu_count']}, training_active={self.budget['training_active']}, "
            f"manifest_exists={self.budget['manifest_exists']}, hb_age_s={self.budget['heartbeat_age_s']})",
            flush=True,
        )
        results: list[R] = []
        if self._executor is None or eff_workers <= 1:
            for idx, task in enumerate(task_list, 1):
                results.append(worker_fn(task))
                if idx == len(task_list) or idx % max(1, len(task_list) // 5) == 0:
                    print(f"[{label}] {idx}/{len(task_list)} complete ({time.perf_counter() - t0:.1f}s)", flush=True)
        else:
            futures = [self._executor.submit(worker_fn, task) for task in task_list]
            step_print = max(1, len(futures) // 10)
            for idx, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if idx == len(futures) or idx % step_print == 0:
                    print(f"[{label}] {idx}/{len(futures)} complete ({time.perf_counter() - t0:.1f}s)", flush=True)

        if sort_key is not None:
            results.sort(key=sort_key)
        return results


def run_parallel_tasks(
    tasks: Iterable[T],
    worker_fn: Callable[[T], R],
    *,
    max_workers: int | None = None,
    sort_key: Callable[[R], Any] | None = None,
    label: str = "tasks",
) -> list[R]:
    """One-shot wrapper around PaperWorkerPool."""
    task_list = list(tasks)
    if not task_list:
        return []
    eff = min(detect_worker_budget(max_workers)["max_workers"], len(task_list))
    with PaperWorkerPool(eff) as pool:
        return pool.run(task_list, worker_fn, sort_key=sort_key, label=label)
