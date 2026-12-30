"""Run conservative REV 7 flight checks and export propulsion curves and telemetry."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.sim import ActuatorCommand, JSBSimAdapter
from src.sim.propulsion import EstimatedPropulsionMap

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=120.)
    parser.add_argument('--out', type=Path, default=ROOT/'experiments/runs/uav_rev7/simulation')
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error('--duration must be positive and finite')
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    flights, trims, curves = {}, [], []
    trajectory_fig, trajectory_axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for column, battery in enumerate(('3S','4S')):
        config_path = ROOT/f'configs/aircraft/uav_rev7_{battery.lower()}.json'
        model = EstimatedPropulsionMap(ROOT/'configs/aircraft/uav_rev7_propulsion.json', battery)
        for throttle in np.linspace(0,1,21):
            estimates = [model.estimate(throttle, float(v)) for v in np.linspace(0,25,101)]
            for speed, estimate in zip(np.linspace(0,25,101), estimates):
                curves.append(dict(battery=battery, throttle=throttle, airspeed_mps=speed, **asdict(estimate)))
            if any(abs(throttle-t)<1e-8 for t in (.25,.5,.75,1.)):
                axes[0,column].plot(np.linspace(0,25,101),[e.thrust_n for e in estimates],label=f'{100*throttle:g}% throttle')
        axes[0,column].set(title=f'{battery} lower thrust estimate',xlabel='Airspeed (m/s)',ylabel='Net axial force (N)')
        axes[0,column].legend();axes[0,column].grid(alpha=.2)
        for scenario in ('central','lower'):
            m=EstimatedPropulsionMap(ROOT/'configs/aircraft/uav_rev7_propulsion.json',battery,scenario)
            axes[1,column].plot(np.linspace(0,1,101),[m.estimate(float(t)).thrust_n for t in np.linspace(0,1,101)],label=scenario)
        axes[1,column].set(xlabel='Throttle fraction',ylabel='Static thrust (N)');axes[1,column].legend();axes[1,column].grid(alpha=.2)
        axes[2,column].plot(np.linspace(0,1,101),[model.estimate(float(t)).electrical_power_w for t in np.linspace(0,1,101)])
        axes[2,column].set(xlabel='Throttle fraction',ylabel='Estimated electrical power (W)',title='Static load estimate with assumed 10 A cap')
        axes[2,column].grid(alpha=.2)
        for speed in (9.,10.,11.,12.,13.,14.):
            adapter=JSBSimAdapter.from_config_file(config_path)
            try:
                state,trim=adapter.reset_cruise_trim(vc_kts=speed/.5144444444)
                trims.append(dict(battery=battery,speed_mps=speed,converged=True,throttle=(trim.trim_action.throttle+1)/2,
                                  elevator_deg=trim.trim_action.elevator*25,alpha_deg=math.degrees(trim.alpha_rad)))
            except RuntimeError as exc:
                trims.append(dict(battery=battery,speed_mps=speed,converged=False,error=str(exc)))
        adapter=JSBSimAdapter.from_config_file(config_path)
        state,trim=adapter.reset_cruise_trim(roll_offset_deg=5.,pitch_offset_deg=2.)
        telemetry=[]
        for _ in range(round(args.duration*adapter.control_hz)):
            theta_target=trim.theta_rad+np.clip(.012*(100-state.altitude_sl_m),-.06,.06)
            command=ActuatorCommand(
                float(np.clip(-1.5*state.roll_rad-.25*state.p_rad_s,-1,1)),
                float(np.clip(trim.trim_action.elevator+2.*(state.pitch_rad-theta_target)+.4*state.q_rad_s,-1,1)),
                float(np.clip(.3*state.r_rad_s,-1,1)),
                float(np.clip(trim.trim_action.throttle+.25*(11-state.ias_mps),-1,1)),
            )
            state=adapter.step(command)
            telemetry.append(dict(time_s=state.sim_time_s,north_m=state.north_m,east_m=state.east_m,
                altitude_m=state.altitude_sl_m,ias_mps=state.ias_mps,roll_deg=math.degrees(state.roll_rad),
                pitch_deg=math.degrees(state.pitch_rad),thrust_n=state.thrust_n,
                throttle=(state.applied_cmd.throttle+1)/2,elevator=state.applied_cmd.elevator))
            violations=adapter.check_airborne_envelope(state)
            if violations:
                break
        flights[battery]=dict(trim=asdict(trim),duration_s=state.sim_time_s,violations=violations,
            final_altitude_m=state.altitude_sl_m,final_ias_mps=state.ias_mps,
            min_altitude_m=min(row['altitude_m'] for row in telemetry))
        write_csv(args.out/f'{battery}_flight.csv',telemetry)
        for axis,key in zip(trajectory_axes,('altitude_m','ias_mps','throttle')):
            axis.plot([row['time_s'] for row in telemetry],[row[key] for row in telemetry],label=battery)
            axis.set_ylabel(key);axis.grid(alpha=.2);axis.legend()
    write_csv(args.out/'thrust_curves.csv',curves)
    (args.out/'summary.json').write_text(json.dumps(dict(flights=flights,trim_sweep=trims),indent=2))
    trajectory_axes[-1].set_xlabel('Time (s)')
    trajectory_fig.suptitle('Provisional REV 7 dynamics with simple feedback control')
    trajectory_fig.tight_layout();trajectory_fig.savefig(args.out/'flight_checks.png',dpi=180)
    fig.tight_layout();fig.savefig(args.out/'thrust_curves.png',dpi=180)
    print(json.dumps(flights,indent=2))


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    main()
