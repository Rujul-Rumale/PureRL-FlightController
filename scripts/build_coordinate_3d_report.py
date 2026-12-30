"""Build complete 3D chapter videos and a publication figure from saved flight logs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from src.reporting.flight_3d import FPS, join, render_clip, verify

EXPERIMENT = Path("experiments/mission_v3_20261212")
SMOKE = Path("experiments/runs/coordinate_curriculum_smoke")
SELECTED_STEPS = 8794124
FAMILIES = ("survey", "mixed", "spiral", "hold", "figure8", "orbit", "transit", "slalom")
NAMES = {"survey": "Search grid", "figure8": "Figure eight", "scurve": "S-turn",
         "mixed": "Mixed coordinate route", "racetrack": "Racetrack hold", "straight": "Straight line",
         "combined": "Coordinate turn and speed change"}


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def make_case(episode, trajectory, stage, run_name, steps, path):
    family = episode.get("mission_family") or "attitude"
    if trajectory["seed"] != episode["seed"] or "pitch_deg" not in trajectory["points"][0]:
        raise ValueError(f"Missing or mismatched recorded attitude in {path}")
    return dict(title=f"{stage}  {NAMES.get(family, family.title())}", family=family,
                episode=episode, track=trajectory, stage=stage, run=run_name, steps=steps, source=str(path))


def recording(path, run_name, steps):
    data = read(path)
    stage = data["metrics"]["stage_id"].split("_")[0]
    by_seed = {entry["seed"]: entry for entry in data["metrics"]["episodes"]}
    return [make_case(by_seed[t["seed"]], t, stage, run_name, steps, path) for t in data["trajectories"]]


def collect(section, out):
    if section == "legacy_waypoint_maps":
        from src.envs.tasks import S7_WP_PATTERNS
        with ZipFile("experiments/ppo_curriculum_s44_v3/final_model.zip") as archive:
            steps = json.loads(archive.read("data"))["num_timesteps"]
        cases = []
        for family in S7_WP_PATTERNS:
            for seed in (2001, 2002):
                path = out / "legacy_recordings" / f"{family}_{seed}.json.gz"
                data = read(path)
                case = make_case(data["episode"], data["trajectory"], "S7",
                                 "Archived 30-input policy", steps, path)
                case["title"] = "Legacy S7  " + family.replace("_", " ").title()
                cases.append(case)
        return cases
    if section == "curriculum":
        cases = []
        for path in sorted(SMOKE.glob("S*.json")):
            if path.name.startswith(("S6", "S7")):
                continue
            cases.extend(recording(path, "Coordinate curriculum smoke", SELECTED_STEPS))
        files = sorted((out / "s6").glob("s6_*.json.gz"))
        if len(files) != 8:
            raise ValueError("Expected two recorded flights for each S6 shape")
        for path in files:
            data = read(path)
            cases.append(make_case(data["episode"], data["trajectory"], "S6",
                                   "Coordinate curriculum", SELECTED_STEPS, path))
        cases.extend(recording(SMOKE / "S7_waypoints.json", "Coordinate curriculum smoke", SELECTED_STEPS))
        return cases
    if section == "paired_pilots":
        cases = []
        for branch, name in (("A", "Pilot A, original reward"), ("B", "Pilot B, capped progress")):
            path = next((EXPERIMENT / branch).glob("segment_*/validation_0007876620.json.gz"))
            cases.extend(recording(path, name, 7876620))
        return sorted(cases, key=lambda case: (FAMILIES.index(case["family"]), case["episode"]["seed"], case["run"]))
    paths = []
    candidates = {family: [] for family in FAMILIES}
    tests = EXPERIMENT / "test"
    for bucket in ("ordinary", "unseen_compositions", "long"):
        with (tests / f"{bucket}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                candidates[row["mission_family"]].append((
                    float(row["route_length_m"]), bucket, int(row["seed"])))
    for family, flights in candidates.items():
        ordered = sorted(flights, reverse=True)
        if family == "survey":
            paths.extend([("long", 23004), ("long", 23029)])
        else:
            paths.extend([(ordered[0][1], ordered[0][2]), (ordered[-1][1], ordered[-1][2])])
    paths.extend([("acquisition", 24005), ("acquisition", 24022)])
    cases = []
    for bucket, seed in paths:
        path = tests / f"{bucket}_{seed}.json.gz"
        data = read(path)
        cases.append(make_case(data["episode"], data["trajectory"], "S7",
                               f"Held-out {bucket.replace('_', ' ')}", data["checkpoint"], path))
    return cases


def chart(out, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from src.envs.coordinates import Route

    seeds = (23004, 23031, 23002, 24005)
    chosen = {case["episode"]["seed"]: case for case in cases}
    for seed in seeds:
        if seed not in chosen:
            path = EXPERIMENT / "test" / f"long_{seed}.json.gz"
            data = read(path)
            chosen[seed] = make_case(data["episode"], data["trajectory"], "S7",
                                     "Held-out long", data["checkpoint"], path)
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    for i, seed in enumerate(seeds):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        case = chosen[seed]
        trajectory = np.asarray([[p["e"]/1000, p["n"]/1000, p["alt_m"]] for p in case["track"]["points"]])
        route = Route(case["track"]["plan"]).points
        ax.plot(route[:, 1]/1000, route[:, 0]/1000, route[:, 2], "--", lw=1.5, color="#BD7916")
        ax.plot(*trajectory.T, lw=1.4, color="#116C87")
        if case["episode"]["violations"]:
            ax.scatter(*trajectory[-1], marker="x", color="#BF3131", s=100, linewidth=2, zorder=10)
        ax.set(xlabel="East (km)", ylabel="North (km)", zlabel="Altitude MSL (m)",
               title=f"{case['title'][4:]}  /  seed {seed}  /  {route[-1, 3]/1000:.1f} km planned")
        ax.view_init(elev=30, azim=-48)
        ax.set_box_aspect((1.1, 1, .48))
    fig.legend(handles=[Line2D([], [], color="#BD7916", linestyle="--", label="Planned route"),
                        Line2D([], [], color="#116C87", label="Recorded flight"),
                        Line2D([], [], color="#BF3131", marker="x", linestyle="None", label="Envelope termination")],
               loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Three-dimensional held-out flight trajectories", fontsize=19, fontweight="bold")
    fig.savefig(out, dpi=180)
    plt.close(fig)


def chapter_speed(duration, playback, adaptive):
    if not adaptive:
        return playback
    return round(playback + min(7.0, max(0.0, duration - 300.0) / 150.0), 1)


def render_section(out, section, cases, workers, playback, *, height=720, adaptive=False):
    folder = out / "clips" / section
    folder.mkdir(parents=True, exist_ok=True)
    print(section, len(cases), "flights", flush=True)
    from src.reporting import flight_3d
    renderer_source = Path(flight_3d.__file__).read_bytes()

    def build(item):
        i, case = item
        speed = chapter_speed(case["episode"]["duration_s"], playback, adaptive)
        # A resume reuses clips only when their inputs and renderer are identical.
        digest = hashlib.sha256(renderer_source
                                + json.dumps([case, speed, height]).encode()).hexdigest()[:12]
        path = folder / f"{i+1:02d}_{digest}.mp4"
        count_file = path.with_suffix(".frames")
        if path.exists() and count_file.exists():
            count = int(count_file.read_text())
        else:
            count = render_clip(path, case, playback=speed, height=height)
            count_file.write_text(str(count))
        print(section, i+1, case["episode"]["seed"], count, "frames", flush=True)
        return path, count, speed

    with ThreadPoolExecutor(max_workers=workers) as pool:
        encoded = list(pool.map(build, enumerate(cases)))
    rows = []
    frame_count = 0
    for (clip, count, speed), case in zip(encoded, cases, strict=True):
        e = case["episode"]
        rows.append(dict(video_start_s=round(frame_count/FPS, 3), frames=count, clip=str(clip.relative_to(out)),
                         stage=case["stage"], family=case["family"], run=case["run"], seed=e["seed"],
                         checkpoint_steps=case["steps"], route_m=e.get("route_length_m") or "",
                         simulated_s=round(e["duration_s"], 2), speed_x=speed, height=height,
                         survived=e["survived"],
                         completed=e["route_completed"], violation=",".join(e["violations"]), source=case["source"]))
        frame_count += count
    path = out / f"{section}_3d.mp4"
    # The chapter playlist lives next to the clips so all input names stay relative.
    joined = folder / path.name
    join([clip for clip, _, _ in encoded], joined, frame_count)
    joined.replace(path)
    verify(path.resolve(), frame_count)
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    print("VERIFIED", path, frame_count, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--speed", type=float, default=5)
    parser.add_argument("--height", type=int, choices=(720, 1080), default=720)
    parser.add_argument("--adaptive-speed", action="store_true")
    parser.add_argument("--recordings", type=Path, help="Read S6 and legacy recordings from this folder")
    parser.add_argument("--sections", nargs="+", default=["curriculum", "paired_pilots", "held_out"],
                        choices=["curriculum", "paired_pilots", "held_out", "legacy_waypoint_maps"])
    parser.add_argument("--figure-only", action="store_true")
    args = parser.parse_args()
    if args.speed <= 0 or args.workers < 1:
        parser.error("Speed and worker count must be positive")
    out = args.out.resolve()
    recordings = (args.recordings or out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    chart(out / "held_out_trajectories_3d.png", collect("held_out", recordings))
    if args.figure_only:
        return
    from scripts.build_replay_index import publish

    for section in args.sections:
        cases = collect(section, recordings)
        render_section(out, section, cases, args.workers, args.speed,
                       height=args.height, adaptive=args.adaptive_speed)
        publish(out)


if __name__ == "__main__":
    main()
