"""Plot saved UAV training diagnostics without rerunning evaluations."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    root = parser.parse_args().run_dir
    with (root/'optimizer/progress.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    keys = ['rollout/ep_rew_mean', 'rollout/ep_len_mean', 'train/approx_kl',
            'train/clip_fraction', 'train/value_loss', 'train/explained_variance',
            'train/std', 'train/policy_gradient_loss']
    fig, axes = plt.subplots(4, 2, figsize=(13, 13))
    for axis, key in zip(axes.flat, keys):
        samples = [(float(r['time/total_timesteps']), float(r[key])) for r in rows if r.get(key)]
        if samples:
            axis.plot(*zip(*samples), linewidth=1.2)
        axis.set(xlabel='Training transitions', ylabel=key)
        axis.grid(alpha=.25)
    fig.suptitle('REV 7 PPO optimizer and training episodes (one training seed)')
    fig.tight_layout()
    fig.savefig(root/'optimizer_progress.png', dpi=160)
    plt.close(fig)

    with gzip.open(root/'heldout_flights.json.gz', 'rt') as stream:
        tracks = json.load(stream)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for track in tracks['selected_120s']:
        for axis, key in zip(axes, ['ct_m', 'alt_m', 'ias_mps']):
            axis.plot([p['t'] for p in track['points']], [p[key] for p in track['points']],
                      label=f"Seed {track['seed']}")
    for axis, target, label in zip(axes, [0, 200, 10], ['Cross-track (m)', 'Altitude MSL (m)', 'IAS (m/s)']):
        axis.axhline(target, color='black', linestyle='--', linewidth=.8)
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
        axis.legend()
    axes[-1].set_xlabel('Simulated time (s)')
    fig.suptitle('Selected checkpoint: all three 120-second held-out flights')
    fig.tight_layout()
    fig.savefig(root/'long_flight_drift.png', dpi=180)
    plt.close(fig)

    # The recorded initial heading defines each straight reference direction.
    # Use the exact environment reference instead of inferring it from aircraft yaw.
    from src.envs.fixed_wing_env import FixedWingEnv
    cfg = json.loads((root/'manifest.json').read_text())['config']
    env = FixedWingEnv(**{key+'_path': cfg[key] for key in
        ('aircraft_config', 'sensor_config', 'stages_config', 'reward_config')})
    fig = plt.figure(figsize=(16, 6))
    for index, track in enumerate(tracks['selected_120s']):
        _, info = env.reset(seed=track['seed'], options={'stage_id': 'S3_level_flight'})
        ref = info['ref']
        origin = np.asarray(env._tasks._line_origin)
        direction = np.array([np.cos(ref.track_ref_rad), np.sin(ref.track_ref_rad)])
        position = np.array([[p['n'], p['e'], p['alt_m']] for p in track['points']])
        along = (position[:, :2]-origin)@direction
        line = origin+np.outer([min(0, along.min()), along.max()], direction)
        axis = fig.add_subplot(1, 3, index+1, projection='3d')
        axis.plot(position[:, 1], position[:, 0], position[:, 2], label='Recorded flight')
        axis.plot(line[:, 1], line[:, 0], [ref.alt_sl_ref_m]*2, '--', label='Reference')
        axis.set(xlabel='East (m)', ylabel='North (m)', zlabel='Altitude MSL (m)',
                 title=f"Seed {track['seed']}")
        axis.legend()
    env.close()
    fig.suptitle('REV 7 selected policy: full 120-second trajectories (axis scales differ)')
    fig.tight_layout()
    fig.savefig(root/'selected_flights_3d.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
