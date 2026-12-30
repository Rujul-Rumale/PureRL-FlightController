"""Build a self-contained local report index after UAV videos finish rendering."""
import argparse
import html
import hashlib
import json
from pathlib import Path
import shutil
import imageio_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    root = parser.parse_args().run_dir
    chapters = json.loads((root/'videos/chapters.json').read_text())
    results = json.loads((root/'heldout_results.json').read_text())
    cursor = 0
    rows = []
    for chapter in chapters:
        seconds = cursor / 24
        stamp = f'{int(seconds)//3600:02}:{int(seconds)//60%60:02}:{seconds%60:06.3f}'
        chapter['start_seconds'] = seconds
        chapter['start_timestamp'] = stamp
        rows.append(f"| {stamp} | {chapter['group']} | {chapter['seed']} | {chapter['steps']:,} | {chapter['playback']}x |")
        cursor += chapter['frames']
    (root/'videos/chapters.json').write_text(json.dumps(chapters, indent=2))
    (root/'videos/CHAPTERS.md').write_text(
        '# Complete UAV training video chapters\n\n1920 x 1080, 24 fps. All recorded flights included.\n\n'
        '| Start | Group | Seed | PPO transitions | Playback |\n|---|---|---:|---:|---:|\n' + '\n'.join(rows)+'\n')
    shutil.copyfile(Path(__file__).resolve().parents[1]/'docs/UAV_REV7_TRAINING_REVIEW.md', root/'REVIEW.md')
    shutil.copyfile(Path(__file__).resolve().parents[1]/'docs/UAV_REV7_SIMULATION.md', root/'UAV_REV7_SIMULATION.md')
    metrics = ''.join('<tr><td>'+html.escape(name)+'</td>'+''.join(f'<td>{value}</td>' for value in (
        f"{r['survival_rate']:.0%}", f"{r['mean_ct_rms_m']:.2f}", f"{r['mean_alt_rms_m']:.2f}",
        f"{r['mean_ias_rms_mps']:.3f}"))+'</tr>' for name, r in results.items())
    plots = ''.join(f'<figure><figcaption>{title}</figcaption><a href="{file}"><img loading="lazy" src="{file}" alt="{title}"></a></figure>'
        for file,title in [('learning_progress.png','Validation progress'), ('optimizer_progress.png','Every logged PPO update'),
            ('heldout_comparison.png','Initial, final and selected policies'), ('long_flight_drift.png','Two-minute flight drift'),
            ('selected_flights_3d.png','Three-dimensional trajectories')])
    links = ''.join(f'<li><a href="videos/{name}.mp4">{title}</a></li>' for name,title in [
        ('learning_progression','Nine checkpoint replays'), ('initial','Initial policy: eight seeds'),
        ('final','Final policy: eight seeds'), ('best_validation','Selected policy: eight seeds'),
        ('selected_120s','Selected policy: three two-minute flights')])
    document = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>REV 7 training review</title><style>body{background:#101c2b;color:#e6edf5;font:18px system-ui;max-width:1150px;margin:auto;padding:30px}a{color:#70d8ff}video,img{width:100%;border-radius:8px}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #496077;text-align:left}figure{margin:32px 0}figcaption{font-weight:600;margin-bottom:12px}</style>
<h1>REV 7 — first PPO training run</h1><p>2.0 kg · conservative 3S · calm straight flight · 264,192 training transitions</p>
<p>The selected checkpoint improved course control. Longer flights still climb and drift sideways. These are surrogate-model simulations; complex routes and real-aircraft flight have not been demonstrated.</p>
<p><a href="REVIEW.md">Full review and recommendations</a> · <a href="videos/CHAPTERS.md">Chapter timestamps</a> · <a href="heldout_results.json">Raw evaluation metrics</a></p>
<h2>Complete video</h2><video controls preload="metadata" src="videos/complete_uav_training.mp4"></video>
<p>1080p, 24 fps. Short flights at 1x; two-minute flights at 2x. No recorded flight was shortened.</p><ul>'''+links+'''</ul>
<h2>Held-out results</h2><table><tr><th>Policy / evaluation</th><th>Survival</th><th>Cross-track RMS (m)</th><th>Altitude RMS (m)</th><th>IAS RMS (m/s)</th></tr>'''+metrics+'''</table>
<p>Errors are means of episode RMS values. Survival means reaching the time limit, not completing a waypoint mission. Initial failures hit the cross-track boundary.</p>'''+plots+'</html>'
    (root/'index.html').write_text(document, encoding='utf-8')
    verification = {'clip_count':len(chapters), 'expected_complete_frames':cursor,
        'duration_seconds':cursor/24,
        'render_validation':'Renderer completed full FFmpeg decoding and exact frame-count checks for clips and compilations',
        'compilations':[]}
    for name in ['complete_uav_training', 'learning_progression', 'initial', 'final', 'best_validation', 'selected_120s']:
        path = root/'videos'/f'{name}.mp4'
        reader = imageio_ffmpeg.read_frames(str(path))
        metadata = next(reader)
        reader.close()
        if tuple(metadata['size']) != (1920,1080) or abs(metadata['fps']-24)>0.001:
            raise ValueError(f'Unexpected output format: {path}: {metadata}')
        verification['compilations'].append({'file':path.name,'bytes':path.stat().st_size,
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'metadata':metadata})
    (root/'videos/verification.json').write_text(json.dumps(verification,indent=2))
    print(json.dumps({'clips':len(chapters),'frames':cursor,'duration_seconds':cursor/24,'index':str(root/'index.html')}))


if __name__ == '__main__':
    main()
