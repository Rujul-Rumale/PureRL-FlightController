"""Distill compact flight actors and compare them in the original simulator."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO

from scripts.campaign_finish import BUCKETS, COMPOSITIONS, S7, test_suites
from src.envs import FixedWingEnv
from src.rl.curriculum import evaluate_policy_on_stage
from src.rl.fpga_actor import FixedActor, quantize_obs
from src.rl.policies import extract_deterministic_actor

TEACHER = Path("models/mission_v3/selected.zip")
CONFIG = Path("models/mission_v3/resume_config.json")
WIDTHS = (8, 16, 24)
RETENTION = ("S4_combined_refs", "S6_geometric_paths")


def mission_case(bucket, index):
    options = deepcopy(BUCKETS[bucket])
    mission = options["mission"]
    families = mission["families"]
    mission["families"] = [families[index % len(families)]]
    if bucket == "unseen_compositions":
        mission["composition"] = COMPOSITIONS[index % len(COMPOSITIONS)]
    if bucket == "acquisition":
        mission.update(min_cross_track_offset_m=100, min_heading_offset_deg=40)
    return options


def make_cases(split, cfg):
    if split == "heldout":
        return [(bucket, S7, int(seed), options)
                for bucket, suite in test_suites(cfg).items() for seed, options in suite.items()]
    base = dict(train=51000, student=54000, dev=57000)[split]
    count = dict(train=12, student=6, dev=16)[split]
    cases = []
    for j, bucket in enumerate(BUCKETS):
        for i in range(count):
            options = mission_case(bucket, i)
            if split != "dev":
                # Short independent flights increase the number of acquisitions in the dataset.
                options["mission"]["distance_km"] = [[12, 22]] if bucket == "long" else [[5, 10]]
            cases.append((bucket, S7, base + 100*j + i, options))
    stages = RETENTION if split == "dev" else [p["stage_id"] for p in cfg["phases"][:-1]]
    for j, stage in enumerate(stages):
        for i in range(4 if split != "student" else 2):
            cases.append((stage, stage, base + 500 + 10*j + i, None))
    return cases


def student_model(width):
    return nn.Sequential(nn.Linear(39, width), nn.Tanh(), nn.Linear(width, width),
                         nn.Tanh(), nn.Linear(width, 4), nn.Hardtanh(-1., 1.))


def load_student(path):
    with np.load(path) as data:
        weights = [data[f"w{i}"] for i in range(3)]
        biases = [data[f"b{i}"] for i in range(3)]
    return weights, biases


def float_student(path):
    weights, biases = load_student(path)

    def predict(obs):
        for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
            obs = w @ obs + b
            obs = np.tanh(obs) if i < 2 else np.clip(obs, -1, 1)
        return obs

    return predict


def init_worker():
    torch.set_num_threads(1)
    global _cfg, _teacher, _env
    _cfg = json.loads(CONFIG.read_text())
    _teacher = extract_deterministic_actor(PPO.load(TEACHER, device="cpu")).predict_action
    _env = FixedWingEnv(**{key + "_path": _cfg[key] for key in
                         ("aircraft_config", "sensor_config", "stages_config", "reward_config")})


def collect_job(job):
    case, policy_path, destination = job
    _, stage, seed, options = case
    if destination.exists():
        return destination
    policy = float_student(policy_path) if policy_path else _teacher
    obs, _ = _env.reset(seed=seed, options={**(options or {}), "stage_id": stage})
    xs, ys = [], []
    done, i = False, 0
    while not done:
        action = policy(obs)
        # Sample the first six seconds densely to capture difficult acquisitions.
        if i % (2 if i < 300 else 5) == 0:
            xs.append(obs.copy())
            ys.append(action if policy_path is None else _teacher(obs))
        obs, _, terminated, truncated, _ = _env.step(action)
        done = terminated or truncated
        i += 1
    tmp = destination.with_suffix(".tmp.npz")
    np.savez(tmp, obs=xs, actions=ys)
    tmp.replace(destination)
    return destination


def fit(width, dataset, target, epochs, initial=None):
    torch.manual_seed(42)
    model = student_model(width)
    linear = [m for m in model if isinstance(m, nn.Linear)]
    if initial:
        weights, biases = load_student(initial)
        with torch.no_grad():
            for layer, w, b in zip(linear, weights, biases, strict=True):
                layer.weight.copy_(torch.from_numpy(w))
                layer.bias.copy_(torch.from_numpy(b))
    x, y = [], []
    for path in dataset:
        with np.load(path) as data:
            x.append(data["obs"])
            y.append(data["actions"])
    x = torch.from_numpy(np.concatenate(x)).float()
    y = torch.from_numpy(np.concatenate(y)).float()
    optim = torch.optim.AdamW(model.parameters(), lr=0.002 if initial is None else 0.0008)
    unclipped = model[:-1]
    for epoch in range(epochs):
        for index in torch.randperm(len(x)).split(1024):
            # Match clamped teacher actions while retaining a gradient at saturation.
            raw = unclipped(x[index])
            loss = nn.functional.mse_loss(raw, y[index])
            optim.zero_grad()
            loss.backward()
            optim.step()
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"{width}x{width} epoch {epoch + 1}/{epochs} batch loss {loss.item():.6f}", flush=True)
    np.savez(target, **{key + str(i): tensor.detach().numpy()
                       for i, m in enumerate(linear) for key, tensor in (("w", m.weight), ("b", m.bias))})


def capture(pool, cases, folder, policy=None):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(case, policy, folder / f"{case[2]}.npz") for case in cases]
    paths = []
    for path in pool.map(collect_job, jobs):
        paths.append(path)
        if len(paths) % 12 == 0 or len(paths) == len(jobs):
            print(f"{folder.name} {len(paths)}/{len(jobs)} flights", flush=True)
    return paths


def evaluation_job(job):
    case, kind, path, result = job
    bucket, stage, seed, options = case
    if result.exists():
        return json.loads(result.read_text())
    predict = (_teacher if kind == "teacher" else float_student(path) if kind == "float"
               else FixedActor.load(path).predict)
    metrics, _ = evaluate_policy_on_stage(_env, predict, stage, [seed], reset_options=options)
    row = {"bucket": bucket, "stage": stage, **metrics.episodes[0]}
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(row), encoding="utf8")
    tmp.replace(result)
    return row


def evaluate(pool, cases, label, kind, model, out):
    folder = out / label
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = [(case, kind, model, folder / f"{case[2]}.json") for case in cases]
    for row in pool.map(evaluation_job, jobs):
        rows.append(row)
        if len(rows) % 8 == 0 or len(rows) == len(jobs):
            print(label, len(rows), "/", len(jobs), "flights", flush=True)
    groups = {}
    for bucket in dict.fromkeys(row["bucket"] for row in rows):
        group = [row for row in rows if row["bucket"] == bucket]
        groups[bucket] = dict(flights=len(group), **{
            name: mean(row[name] for row in group) for name in
            ("survived", "route_completed", "ct_rms_m", "alt_rms_m", "ias_rms_mps")})
    (folder / "summary.json").write_text(json.dumps(groups, indent=2), encoding="utf8")
    return groups


def compare(teacher, candidate):
    failures = []
    for bucket, baseline in teacher.items():
        student = candidate[bucket]
        if student["survived"] < baseline["survived"]:
            failures.append(f"{bucket}: survival")
        if bucket in BUCKETS:
            if student["route_completed"] < baseline["route_completed"]:
                failures.append(f"{bucket}: completion")
            for metric in ("ct_rms_m", "alt_rms_m", "ias_rms_mps"):
                if student[metric] > 1.10 * baseline[metric]:
                    failures.append(f"{bucket}: {metric}")
    return failures


def export(width, path, folder, dataset):
    weights, biases = load_student(path)
    actor = FixedActor.from_float(weights, biases)
    actor.export(folder)
    with np.load(dataset[0]) as data:
        inputs = quantize_obs(data["obs"][:128])
    rng = np.random.default_rng(42)
    inputs = np.vstack([inputs, np.full((1, 39), -128), np.full((1, 39), 127),
                        np.zeros((1, 39), dtype=np.int32),
                        rng.integers(-128, 128, size=(128, 39))])
    outputs = actor.integer(inputs)
    for name, values in (("inputs.hex", inputs), ("expected.hex", outputs)):
        (folder / name).write_text("".join(f"{int(v) & 255:02x}\n" for v in values.ravel()), encoding="ascii")
    shifts = [shift for _, _, shift in actor.layers]
    (folder / "manifest.json").write_text(json.dumps(dict(width=width, shifts=shifts,
        vectors=len(inputs), weights=sum(w.size for w, _, _ in actor.layers)), indent=2), encoding="utf8")
    return folder / "fixed_actor.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("experiments/runs/shrike_fpga"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--phase", choices=("collect", "train", "evaluate", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG.read_text())
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker) as pool:
        if args.phase in ("collect", "train", "all"):
            dataset = capture(pool, make_cases("train", cfg), out / "teacher_data")
            if args.phase == "collect":
                return
            for width in (16, 8, 24):
                folder = out / f"actor_{width}"
                folder.mkdir(exist_ok=True)
                initial, final = folder / "initial.npz", folder / "float_actor.npz"
                if not initial.exists():
                    fit(width, dataset, initial, epochs=45)
                student = capture(pool, make_cases("student", cfg), folder / "student_data", initial)
                if not final.exists():
                    fit(width, dataset + student, final, epochs=25, initial=initial)
                export(width, final, folder, dataset)
            if args.phase == "train":
                return
        development = make_cases("dev", cfg)
        teacher = evaluate(pool, development, "teacher", "teacher", None, out / "development")
        decisions = {}
        for width in WIDTHS:
            folder = out / f"actor_{width}"
            decisions[str(width)] = {}
            for kind in ("float", "fixed"):
                model = folder / ("float_actor.npz" if kind == "float" else "fixed_actor.npz")
                result = evaluate(pool, development, f"{kind}_{width}", kind, model, out / "development")
                decisions[str(width)][kind] = compare(teacher, result)
                (out / "decision.json").write_text(json.dumps(decisions, indent=2), encoding="utf8")
        winner = next((width for width in WIDTHS if not decisions[str(width)]["fixed"]), None)
        (out / "selection.json").write_text(json.dumps({"width": winner}, indent=2), encoding="utf8")
        if winner is not None:
            cases = make_cases("heldout", cfg)
            actor = out / f"actor_{winner}" / "fixed_actor.npz"
            baseline = evaluate(pool, cases, "teacher", "teacher", None, out / "heldout")
            result = evaluate(pool, cases, f"fixed_{winner}", "fixed", actor, out / "heldout")
            (out / "heldout" / "comparison.json").write_text(json.dumps(compare(baseline, result)), encoding="utf8")


if __name__ == "__main__":
    main()
