"""Compare the REV 7 V2 candidate with V1 using identical test conditions and limits."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import torch

from src.envs.fixed_wing_env import FixedWingEnv
from src.rl.curriculum import evaluate_policy_on_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--baseline', type=Path, default=Path('experiments/runs/uav_rev7/ppo_2kg_3s_s42/checkpoints/step_0202752_S3_level_flight.zip'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.run_dir
    manifest = json.loads((root/'manifest.json').read_text())
    cfg = manifest['config']
    def rank(row):
        errors = [row['mean_alt_rms_m']/3, row['mean_ct_rms_m']/8, row['mean_ias_rms_mps']/.5]
        return (-row['survival_rate'], max(errors), sum(errors))
    best = min(manifest['history'], key=rank)
    selected = root/f"checkpoints/step_{best['actual_steps']:07d}_S3_level_flight.zip"
    (root/'selected_checkpoint.json').write_text(json.dumps({'path':str(selected),
        'selection':'Maximize survival, then minimize worst normalized altitude/course/IAS validation error, then sum',
        'validation':best}, indent=2))
    results, traces = {}, {}
    for label, checkpoint in [('previous_selected',args.baseline), ('v2_selected',selected)]:
        env = FixedWingEnv(**{key+'_path':cfg[key] for key in
            ('aircraft_config','sensor_config','stages_config','reward_config')})
        if label == 'previous_selected':
            # Preserve the old policy input contract; all physical/task/termination settings match V2.
            env._adapter._cfg.pop('observation_scales', None)
        model = PPO.load(checkpoint, device='cpu')
        results[label], traces[label] = {}, {}
        for duration, seeds in [(45,list(range(8101,8107))), (120,list(range(8201,8207))), (300,[8301,8302,8303])]:
            env._stages_cfg['S3_level_flight']['episode_s'] = float(duration)
            metrics, flights = evaluate_policy_on_stage(env,
                lambda o:model.predict(o,deterministic=True)[0], 'S3_level_flight', seeds,
                record_trajectory=True, trajectory_stride=25)
            values = metrics.to_dict()
            values['terminal_altitude_error_m'] = [f['points'][-1]['alt_m']-200 for f in flights]
            values['terminal_cross_track_m'] = [f['points'][-1]['ct_m'] for f in flights]
            results[label][str(duration)] = values
            traces[label][str(duration)] = flights
            (root/'comparison.json').write_text(json.dumps(results,indent=2))
            print(label,duration,{k:values[k] for k in ['survival_rate','mean_ct_rms_m','mean_alt_rms_m','mean_ias_rms_mps']},flush=True)
        env.close()
    with gzip.open(root/'comparison_flights.json.gz','wt') as stream:
        json.dump(traces,stream)
    fig, axes = plt.subplots(3,3,figsize=(15,11))
    for col, duration in enumerate(['45','120','300']):
        for label in traces:
            for i, flight in enumerate(traces[label][duration]):
                for row, key in enumerate(['ct_m','alt_m','ias_mps']):
                    axes[row,col].plot([p['t'] for p in flight['points']], [p[key] for p in flight['points']],
                        color='tab:orange' if label=='previous_selected' else 'tab:blue', alpha=.65,
                        label=label if i==0 else None)
        for row, (target, ylabel) in enumerate([(0,'Cross-track (m)'),(200,'Altitude MSL (m)'),(10,'IAS (m/s)')]):
            axis=axes[row,col]
            axis.axhline(target,color='black',linestyle='--',linewidth=.7)
            axis.set(xlabel='Flight time (s)',ylabel=ylabel)
            axis.grid(alpha=.2)
        axes[0,col].set_title(f'{duration} s tests, all seeds')
        axes[0,col].legend()
    fig.suptitle('REV 7 matched evaluation: prior selected policy vs fresh V2 policy')
    fig.tight_layout()
    fig.savefig(root/'matched_comparison.png',dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    for axis,key,title in zip(axes.flat,['survival_rate','mean_ct_rms_m','mean_alt_rms_m','mean_ias_rms_mps'],
        ['Survival','Cross-track RMS (m)','Altitude RMS (m)','IAS RMS (m/s)']):
        axis.plot([r['actual_steps'] for r in manifest['history']], [r[key] for r in manifest['history']],'-o')
        axis.axvline(best['actual_steps'],color='gray',linestyle='--')
        axis.set(xlabel='Training transitions',ylabel=title)
        axis.grid(alpha=.2)
    fig.suptitle('Fresh REV 7 V2 run: 120-second validation flights')
    fig.tight_layout()
    fig.savefig(root/'learning_progress.png',dpi=180)
    plt.close(fig)
    table=[]
    for label, cases in results.items():
        for duration, value in cases.items():
            table.append(f"| {label} | {duration} | {value['survival_rate']:.0%} | {value['mean_ct_rms_m']:.2f} | {value['mean_alt_rms_m']:.2f} | {value['mean_ias_rms_mps']:.3f} |")
    (root/'RESULTS.md').write_text(
        '# REV 7 V2 matched evaluation\n\n'
        f"Selected checkpoint: `{selected.name}`. Training transitions: {manifest['total_steps_trained']:,}.\n\n"
        'Selection used validation physical errors only, before fresh-seed evaluation. Both policies use identical V2 task conditions and termination limits; each retains its own observation normalization.\n\n'
        '| Policy | Duration (s) | Survival | Cross-track RMS (m) | Altitude RMS (m) | IAS RMS (m/s) |\n'
        '|---|---:|---:|---:|---:|---:|\n'+'\n'.join(table)+'\n\n'
        'RMS values are means of episode RMS errors. Terminated episodes are shorter: read errors with survival and the raw episode durations/reasons in comparison.json.\n\n'
        'This is one fresh training seed and calm straight flight in an estimated airframe model. Multiple reward, observation, horizon and limit changes were made together; this comparison does not isolate their individual causal effects.\n\n'
        '[All matched trajectories](matched_comparison.png) · [Validation progress](learning_progress.png) · [Raw metrics](comparison.json)\n',encoding='utf-8')


if __name__ == '__main__':
    main()
