"""Run one bounded fine-tuning experiment after the main campaign report."""
import argparse
import gzip
import json
import time
import traceback
from concurrent.futures import as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from scripts.campaign_finish import BUCKETS, COMPOSITIONS, S7, table, test_suites
from scripts.mission_campaign import latest, prepare, read, run_phase, sidecar
from scripts.overnight_train import atomic_json, resource_status
from src.rl.parallel_eval import evaluate_seed, make_eval_pool


def record_status(folder, stage, **details):
    row = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **details)
    atomic_json(folder / "STATUS.json", row)
    with (folder / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def paired_cases(cfg):
    """Create fresh, balanced cases with seeds disjoint from the original campaign."""
    used = set(cfg["val_seeds"])
    used.update(int(seed) for bucket in test_suites(cfg).values() for seed in bucket)
    cases = {}
    for index, (bucket, options) in enumerate(BUCKETS.items()):
        families = options["mission"]["families"]
        for i in range(8):
            seed = 41001 + 10 * index + i
            mission = dict(options["mission"], families=[families[i % len(families)]])
            if bucket == "unseen_compositions":
                mission["composition"] = COMPOSITIONS[i % len(COMPOSITIONS)]
            if bucket == "acquisition":
                mission.update(min_cross_track_offset_m=100, min_heading_offset_deg=40)
            cases[str(seed)] = dict(bucket=bucket, stage=S7, options={"mission": mission})
    for i in range(6):
        cases[str(41101 + i)] = dict(bucket="retention",
            stage="S4_combined_refs" if i < 3 else "S6_geometric_paths", options=None)
    if used.intersection(map(int, cases)):
        raise ValueError("Follow-up seeds overlap main campaign seeds")
    return cases


def compare(folder, cfg, models, deadline):
    cases = paired_cases(cfg)
    atomic_json(folder / "cases.json", cases)
    cfg = dict(cfg, eval_options={seed: case["options"] for seed, case in cases.items()})
    directory = folder / "flights"
    directory.mkdir(exist_ok=True)
    rows = []
    jobs = {}
    with make_eval_pool(cfg["eval_workers"]) as pool:
        # Queue baseline and fine-tuned flights together for each matched case.
        for seed, case in cases.items():
            for label, model in models.items():
                path = directory / f"{seed}_{label}.json.gz"
                if path.exists():
                    with gzip.open(path, "rt", encoding="utf-8") as stream:
                        saved = json.load(stream)
                    if saved["checkpoint"] != str(model):
                        raise ValueError(f"Checkpoint mismatch in {path}")
                    rows.append(saved["row"])
                    continue
                future = pool.submit(evaluate_seed, str(model), cfg, case["stage"], int(seed),
                                     deadline, case["stage"] == S7)
                jobs[future] = (seed, label, model, case, path)
        for future in as_completed(jobs):
            seed, label, model, case, path = jobs[future]
            try:
                metrics, trajectories = future.result()
            except TimeoutError:
                continue
            row = dict(model=label, bucket=case["bucket"], stage=case["stage"],
                       **metrics.episodes[0])
            temporary = path.with_suffix(".tmp")
            with gzip.open(temporary, "wt", encoding="utf-8") as stream:
                json.dump(dict(checkpoint=str(model), row=row, trajectories=trajectories), stream)
            temporary.replace(path)
            rows.append(row)
            record_status(folder, "evaluation", completed=len(rows), total=2 * len(cases))
            if (folder / "STOP").exists() or resource_status()["disk_free_bytes"] < 3 * 1024**3:
                for job in jobs:
                    job.cancel()
                break
    if rows:
        fields = dict.fromkeys(key for row in rows for key in row)
        table(folder / "flights.csv", [{key: row.get(key) for key in fields} for row in rows])
    metrics = {}
    for label in models:
        metrics[label] = {}
        for bucket in (*BUCKETS, "retention"):
            flights = [row for row in rows if row["model"] == label and row["bucket"] == bucket]
            if not flights:
                continue
            metrics[label][bucket] = dict(flights=len(flights), survival=mean(r["survived"] for r in flights))
            if bucket != "retention":
                metrics[label][bucket].update(completion=mean(r["route_completed"] for r in flights),
                    **{key: mean(r[key] for r in flights)
                       for key in ("ias_rms_mps", "ct_rms_m", "alt_rms_m")})
    checks = {}
    complete = len(rows) == 2 * len(cases)
    if complete:
        baseline, tuned = metrics["baseline"], metrics["fine_tuned"]
        checks["retention"] = tuned["retention"]["survival"] >= baseline["retention"]["survival"]
        for bucket in BUCKETS:
            a, b = baseline[bucket], tuned[bucket]
            checks[bucket] = (b["survival"] >= a["survival"] and b["completion"] >= a["completion"]
                              and b["ias_rms_mps"] < 2 and b["alt_rms_m"] <= 1.05 * a["alt_rms_m"]
                              and b["ct_rms_m"] <= 1.05 * a["ct_rms_m"])
        checks["mean_cross_track_improvement"] = (
            mean(tuned[b]["ct_rms_m"] for b in BUCKETS)
            <= .95 * mean(baseline[b]["ct_rms_m"] for b in BUCKETS))
    recommended = "fine_tuned" if complete and all(checks.values()) else "baseline"
    atomic_json(folder / "comparison.json", dict(complete=complete, checks=checks, metrics=metrics,
        recommended=recommended, checkpoint=str(models[recommended])))
    lines = ["# Fine-tuning comparison", "",
             f"Finished {len(rows)} of {2 * len(cases)} scheduled flights.",
             f"Recommended checkpoint is the {recommended.replace('_', ' ')} model.", "",
             "| Model | Cases | Flights | Survival | Completion | IAS RMS (m/s) | Cross-track RMS (m) | Altitude RMS (m) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, buckets in metrics.items():
        for bucket, scores in buckets.items():
            cells = [label.replace("_", " "), bucket.replace("_", " "), str(scores["flights"]),
                     f"{scores['survival']:.1%}"]
            cells.append(f"{scores['completion']:.1%}" if "completion" in scores else "—")
            for key in ("ias_rms_mps", "ct_rms_m", "alt_rms_m"):
                cells.append(f"{scores[key]:.2f}" if key in scores else "—")
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Decision checks", ""]
    lines += [f"- {key.replace('_', ' ').capitalize()} {'passed' if ok else 'failed'}."
              for key, ok in checks.items()]
    if not complete:
        lines.append("The deadline or stop condition left flights incomplete. The comparison requires all pairs to recommend a change.")
    (folder / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    record_status(folder, "complete" if complete else "partial_evaluation", recommendation=recommended)


def experiment(root, folder, deadline):
    remaining = deadline - time.time()
    if remaining < 45 * 60:
        record_status(folder, "skipped", reason="Less than 45 minutes remain after the main report")
        return
    selected = read(root / "selection.json")
    baseline = Path(selected["checkpoint"])
    branch = read(root / "pilot_comparison.json")["selected"]
    original = read(root / "overnight/config.json")
    steps = 393216
    training = folder / "fine_tune"
    if not (training / "config.json").exists():
        training_deadline = min(time.time() + 30 * 60, deadline - 30 * 60)
        cfg = prepare(training, baseline, branch, steps, training_deadline)
        cfg["resume_learning_rate"] = original["ppo_params"]["learning_rate"] * .25
        cfg["ppo_params"]["learning_rate"] = cfg["resume_learning_rate"]
        cfg["eval_interval_steps"] = 131072
        atomic_json(training / "config.json", cfg)
    record_status(folder, "training", baseline=str(baseline), transitions=steps,
                  learning_rate=read(training / "config.json")["resume_learning_rate"])
    run_phase(folder, training)
    # Freeze the last fully validated fine-tuned checkpoint before the paired flights.
    for path in sorted(training.glob("segment_*/validation_*.json.gz"), key=lambda p: p.name, reverse=True):
        count = int(path.name.split("_")[1].split(".")[0])
        model = path.parent / "checkpoints" / f"rollout_{count:010d}.zip"
        if model.exists() and sidecar(model)["actual_steps"] > selected["steps"]:
            break
    else:
        record_status(folder, "training_incomplete", latest_checkpoint=str(latest(training)))
        return
    models = dict(baseline=baseline, fine_tuned=model)
    atomic_json(folder / "frozen_pair.json", {label: str(path) for label, path in models.items()})
    record_status(folder, "evaluation", completed=0, models={label: str(path) for label, path in models.items()})
    compare(folder, original, models, deadline - 45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    folder = root / "before_8am"
    folder.mkdir(exist_ok=True)
    try:
        experiment(root, folder, args.deadline)
    except InterruptedError as error:
        record_status(folder, "stopped", reason=str(error))
    except Exception:
        record_status(folder, "failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
