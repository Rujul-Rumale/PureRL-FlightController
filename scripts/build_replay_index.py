"""Create a local video and chapter viewer from the rendered chapter tables."""
import argparse
import csv
import json
from pathlib import Path
import time


PLAYLISTS = {
    "curriculum_3d": "Coordinate curriculum",
    "paired_pilots_3d": "Matched pilots A and B",
    "held_out_3d": "Held-out coordinate missions",
    "legacy_waypoint_maps_3d": "Archived waypoint maps",
}
EXPECTED = dict(curriculum_3d=22, paired_pilots_3d=24, held_out_3d=18,
                legacy_waypoint_maps_3d=32)

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D coordinate flight replays</title>
<style>
  :root {color-scheme: dark; font: 16px/1.45 system-ui,sans-serif; background:#081421; color:#edf5fc}
  body {margin:0 auto;padding:24px;max-width:1400px}
  h1 {font-size:clamp(1.5rem,3vw,2.4rem);margin:.15em 0 .42em}
  a {color:#75dfdb}
  label,select {display:block}
  select,input {background:#122839;color:#edf5fc;border:1px solid #466476;padding:.6em;border-radius:6px;font:inherit}
  .controls {display:flex;flex-wrap:wrap;gap:18px}
  main {display:grid;grid-template-columns:minmax(0,3fr) minmax(260px,1fr);gap:24px;margin-top:16px}
  video {display:block;width:100%;background:#03090e;aspect-ratio:16/9}
  #chapters {overflow:auto;max-height:60vh;padding:.3em 0 1em}
  #chapters a {display:block;padding:.48em .65em;margin:2px 0;background:#102334;border-radius:5px;text-decoration:none}
  #chapters a:hover,#chapters a:focus {outline:2px solid #75dfdb}
  small {color:#b2c7d7}
  @media (max-width:820px) {main{grid-template-columns:1fr} #chapters{max-height:42vh}}
</style>
<h1>3D coordinate flight replays</h1>
<p><a href="held_out_trajectories_3d.png">3D flight plot</a> ·
<a href="coordinate_route_atlas_3d.png">Coordinate route atlas</a> ·
<a href="legacy_route_atlas_3d.png">Legacy map atlas</a> ·
<a href="README.md">Recording notes</a> · <a href="../../../reports/paper_draft/PAPER_DRAFT.md">Paper draft</a></p>
<div class="controls">
  <label>Video <select id="playlist"></select></label>
  <label>Video playback speed
    <select id="speed">
      <option value="1">Normal</option>
      <option value="0.5">Half speed</option>
      <option value="0.25">Quarter speed</option>
    </select>
  </label>
</div>
<main>
  <section>
    <video controls preload="metadata" id="movie"></video>
    <p id="details" aria-live="polite"></p>
  </section>
  <section>
    <label for="filter">Find a route or seed</label>
    <input id="filter" type="search">
    <nav id="chapters" aria-label="Flight chapters"></nav>
  </section>
</main>
<script id="flight-data" type="application/json">DATA_MARKER</script>
<script>
const files = JSON.parse(document.querySelector("#flight-data").textContent);
const playlist = document.querySelector("#playlist");
const movie = document.querySelector("#movie");
const chapters = document.querySelector("#chapters");
const details = document.querySelector("#details");
const filter = document.querySelector("#filter");
const speed = document.querySelector("#speed");
const time = seconds => String(Math.floor(seconds/60)).padStart(2,"0") + ":" + String(Math.floor(seconds%60)).padStart(2,"0");
function draw() {
  chapters.replaceChildren();
  const file = files[playlist.value];
  if (!file?.rows.length) {
    chapters.textContent = "The chapter index is pending.";
    return;
  }
  for (const row of file.rows) {
    const name = row.family.replaceAll("_"," ");
    const title = row.stage + " " + name + " · seed " + row.seed;
    if (!(title + " " + row.run).toLowerCase().includes(filter.value.toLowerCase())) continue;
    const stamp = Number(row.video_start_s);
    const chapter = document.createElement("a");
    chapter.href = file.name + ".mp4#t=" + stamp;
    chapter.textContent = time(stamp) + "  " + title;
    chapter.append(document.createElement("br"));
    const sub = document.createElement("small");
    sub.textContent = row.run + " · " + (row.speed_x || "5") + "× simulated time"
      + (row.violation ? " · " + row.violation : "");
    chapter.append(sub);
    chapter.addEventListener("click", event => {
      event.preventDefault();
      const seek = () => { movie.currentTime = stamp; movie.play().catch(() => {}); };
      if (movie.readyState) seek();
      else movie.addEventListener("loadedmetadata", seek, {once:true});
      details.textContent = title + " · " + row.run + " · " + row.simulated_s + " s simulated";
    });
    chapters.append(chapter);
  }
}
function load() {
  const file = files[playlist.value];
  if (!file) return;
  movie.src = file.name + ".mp4";
  movie.playbackRate = Number(speed.value);
  details.textContent = file.title + " · " + file.rows.length + " flights";
  draw();
}
files.forEach((file, i) => playlist.add(new Option(file.title, i)));
playlist.addEventListener("change", load);
filter.addEventListener("input", draw);
speed.addEventListener("change", () => { movie.playbackRate = Number(speed.value); });
load();
</script>
"""


def publish(out):
    entries = []
    results = {}
    for name, title in PLAYLISTS.items():
        path = out / f"{name}.csv"
        video = path.with_suffix(".mp4")
        if path.exists() and video.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) == EXPECTED[name]:
                frames = sum(int(row["frames"]) for row in rows)
                entries.append(dict(name=name, title=title, rows=rows))
                results[name] = dict(chapters=len(rows), frames=frames, duration_s=frames / 24,
                                     bytes=video.stat().st_size)
    data = json.dumps(entries, ensure_ascii=False).replace("<", "\\u003c")
    (out / "watch_3d_replays.html").write_text(PAGE.replace("DATA_MARKER", data), encoding="utf-8")
    pending = sorted(PLAYLISTS.keys() - results.keys())
    status = dict(complete=not pending, verified=results, pending=pending)
    (out / "delivery_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--watch-hours", type=float, default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.watch_hours * 3600
    while True:
        status = publish(args.out)
        if status["complete"] or time.monotonic() >= deadline:
            print(json.dumps(status), flush=True)
            return
        time.sleep(25)


if __name__ == "__main__":
    main()
