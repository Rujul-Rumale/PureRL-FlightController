"""Render the full recorded UAV training and held-out flight set at 1080p."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path

import numpy as np

from src.envs.fixed_wing_env import FixedWingEnv
from src.reporting.flight_3d import FPS, join, render_clip
from src.reporting.flight_video import verify


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path,'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--resume',action='store_true',help='Reuse verified clips from this unchanged run and renderer')
    args = parser.parse_args()
    out = args.run_dir/'videos'
    out.mkdir(exist_ok=True)
    manifest = read(args.run_dir/'manifest.json')
    cfg = manifest['config']
    env = FixedWingEnv(**{key+'_path':cfg[key] for key in
        ('aircraft_config','sensor_config','stages_config','reward_config')})
    selected = read(args.run_dir/'selected_checkpoint.json')['validation']['actual_steps']
    results = read(args.run_dir/'heldout_results.json')
    tracks = read(args.run_dir/'heldout_flights.json.gz')
    groups = {}

    def case(track,episode,title,steps):
        _,info = env.reset(seed=track['seed'],options={'stage_id':'S3_level_flight'})
        ref = info['ref']
        origin = np.asarray(env._tasks._line_origin)
        direction = np.array([math.cos(ref.track_ref_rad),math.sin(ref.track_ref_rad)])
        ne = np.array([[p['n'],p['e']] for p in track['points']])
        along = (ne-origin)@direction
        line = origin+np.outer(np.linspace(min(0,along.min()),max(10,along.max())+30,150),direction)
        track = dict(track,reference_ne_alt=np.column_stack([line,np.full(len(line),ref.alt_sl_ref_m)]).tolist())
        return dict(title=title,run='REV 7 | 2 kg | lower 3S',stage='S3',
                    aircraft='uav_rev7',steps=steps,track=track,episode=episode)

    learning=[]
    for path in sorted((args.run_dir/'snapshots').glob('*.json')):
        snap = read(path)
        track = snap['trajectory']
        # Snapshots omit terminal reasons; label the cross-track inference explicitly.
        violations=[]
        if not track['survived']:
            violations=['likely cross-track limit' if abs(track['points'][-1]['ct_m'])>=299 else 'recorded termination']
        ep=dict(seed=track['seed'],route_completed=False,violations=violations)
        learning.append(case(track,ep,'Learning progression',snap['total_steps']))
    groups['learning_progression']=learning
    for label,title in [('initial','Initial policy'),('final','Final policy'),
                         ('best_validation','Selected policy'),('selected_120s','Selected policy | two-minute flight')]:
        episodes={e['seed']:e for e in results[label]['episodes']}
        steps=0 if label=='initial' else manifest['total_steps_trained'] if label=='final' else selected
        groups[label]=[case(t,episodes[t['seed']],title,steps) for t in tracks[label]]
    env.close()
    jobs={}
    chapters=[]
    frames={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group,cases in groups.items():
            for index,item in enumerate(cases):
                path=out/f'{group}_{index:02d}.mp4'
                speed=2 if item['track']['points'][-1]['t']>60 else 1
                count=max(2,math.ceil(item['track']['points'][-1]['t']/speed*FPS)+FPS)
                chapters.append(dict(group=group,index=index,file=path.name,seed=item['episode']['seed'],
                    steps=item['steps'],simulated_seconds=item['track']['points'][-1]['t'],playback=speed,frames=count))
                if args.resume and path.exists():
                    verify(path,count)
                    frames[(group,index)]=count
                    print('Verified existing',path.name,flush=True)
                    continue
                jobs[pool.submit(render_clip,path,item,speed,1080)]=(group,index,path)
        for future in as_completed(jobs):
            group,index,path=jobs[future]
            frames[(group,index)]=future.result()
            print('Rendered',path.name,flush=True)
    for group,cases in groups.items():
        clips=[out/f'{group}_{i:02d}.mp4' for i in range(len(cases))]
        join(clips,out/f'{group}.mp4',sum(frames[(group,i)] for i in range(len(cases))))
    # A single continuous version includes every checkpoint and every held-out episode.
    all_clips=[out/chapter['file'] for chapter in chapters]
    join(all_clips,out/'complete_uav_training.mp4',sum(c['frames'] for c in chapters))
    (out/'chapters.json').write_text(json.dumps(chapters,indent=2))
    print('Complete',out/'complete_uav_training.mp4',flush=True)


if __name__=='__main__':
    main()
