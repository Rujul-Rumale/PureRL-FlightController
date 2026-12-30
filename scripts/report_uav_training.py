"""Evaluate a completed UAV PPO run on fresh seeds and plot its learning history."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from stable_baselines3 import PPO

from src.envs.fixed_wing_env import FixedWingEnv
from src.rl.curriculum import evaluate_policy_on_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads((args.run_dir/'manifest.json').read_text())
    cfg = manifest['config']
    env = FixedWingEnv(**{key+'_path': cfg[key] for key in
        ('aircraft_config','sensor_config','stages_config','reward_config')})
    stage = cfg['phases'][-1]['stage_id']
    best_row = max(manifest['history'],key=lambda row:(row['survival_rate'],row['mean_return']))
    best_path = args.run_dir/f"checkpoints/step_{best_row['actual_steps']:07d}_{stage}.zip"
    (args.run_dir/'selected_checkpoint.json').write_text(json.dumps(dict(
        path=str(best_path),selection='Highest validation survival, then mean return',
        validation=best_row),indent=2))
    results, traces = {}, {}
    for label, checkpoint in [('initial',args.run_dir/'checkpoints/step_000000_init.zip'),
                              ('final',args.run_dir/'final_model.zip'),('best_validation',best_path)]:
        model = PPO.load(checkpoint,device='cpu')
        metrics, trajectories = evaluate_policy_on_stage(
            env,lambda o:model.predict(o,deterministic=True)[0],stage,list(range(5101,5109)),
            record_trajectory=True,trajectory_stride=25)
        results[label] = metrics.to_dict()
        traces[label] = trajectories
    env._stages_cfg[stage]['episode_s'] = 120.
    metrics, trajectories = evaluate_policy_on_stage(
        env,lambda o:model.predict(o,deterministic=True)[0],stage,[6101,6102,6103],
        record_trajectory=True,trajectory_stride=25)
    results['selected_120s'] = metrics.to_dict()
    traces['selected_120s'] = trajectories
    env.close()
    (args.run_dir/'heldout_results.json').write_text(json.dumps(results,indent=2))
    with gzip.open(args.run_dir/'heldout_flights.json.gz','wt') as stream:
        json.dump(traces,stream)
    history = manifest['history']
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    for axis,key,label in zip(axes.flat,
        ('mean_return','survival_rate','mean_alt_rms_m','mean_ct_rms_m'),
        ('Evaluation return','Survival fraction','Altitude RMS error (m)','Cross-track RMS error (m)')):
        axis.plot([r['actual_steps'] for r in history],[r[key] for r in history],'-o')
        axis.set(xlabel='Training transitions',ylabel=label)
        axis.grid(alpha=.2)
    fig.suptitle('REV 7, 2.0 kg, conservative 3S — PPO level-flight training')
    fig.tight_layout();fig.savefig(args.run_dir/'learning_progress.png',dpi=180)
    fig, axes = plt.subplots(3,1,figsize=(11,9),sharex=True)
    for label in ('initial','final','best_validation'):
        points = traces[label][0]['points']
        for axis,key in zip(axes,('ct_m','alt_m','ias_mps')):
            axis.plot([p['t'] for p in points],[p[key] for p in points],label=label.replace('_',' '))
    for axis,target,title in zip(axes,(0,200,10),('Cross-track error (m)','Altitude (m)','Airspeed (m/s)')):
        axis.axhline(target,color='black',linestyle='--',linewidth=.8)
        axis.set_ylabel(title);axis.grid(alpha=.2);axis.legend()
    axes[-1].set_xlabel('Flight time (s)')
    fig.suptitle('Held-out seed 5101, initial and trained policies')
    fig.tight_layout();fig.savefig(args.run_dir/'heldout_comparison.png',dpi=180)
    for key,metric in results.items():
        print(key,{name:metric[name] for name in ('survival_rate','mean_alt_rms_m','mean_ct_rms_m','mean_ias_rms_mps')},flush=True)


if __name__=='__main__':
    main()
