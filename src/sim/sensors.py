"""Datasheet-grounded COTS sensor noise, quantization, and rate-decimation model."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.sim.types import SimState

_G_MPS2 = 9.80665
_DEG_TO_RAD = math.pi / 180.0


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _quantize(val: float, full_scale: float, bits: int) -> float:
    """Symmetric uniform ADC quantization over [-full_scale, +full_scale]."""
    clipped = max(-full_scale, min(full_scale, val))
    lsb = (2.0 * full_scale) / float(2**bits)
    return round(clipped / lsb) * lsb


@dataclass(frozen=True)
class SensorMeasurement:
    """Corrupted, quantized, and rate-decimated sensor/observer output in SI units."""

    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    p_rad_s: float
    q_rad_s: float
    r_rad_s: float
    ay_mps2: float
    ias_mps: float
    altitude_sl_m: float
    climb_rate_mps: float
    north_m: float
    east_m: float
    ground_speed_mps: float
    ground_track_rad: float


class SensorSuite:
    """Applies reproducible datasheet-bounded noise, bias, quantization, and update rates."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._cfg = config
        self.enabled: bool = bool(config.get("enabled", True))
        self.control_hz: int = int(config.get("control_hz", 50))
        gnss_hz = int(config["gnss_max_m10s"]["update_hz"])
        self._gnss_period_steps = max(1, self.control_hz // gnss_hz)

        # Episode-level bounded biases/scales (sampled within datasheet tolerances on reset)
        self._gyro_bias = np.zeros(3, dtype=np.float64)
        self._gyro_scale = np.ones(3, dtype=np.float64)
        self._ay_bias_mps2 = 0.0
        self._ay_scale = 1.0
        self._baro_offset_m = 0.0
        self._pitot_scale = 1.0
        self._pitot_offset_pa = 0.0
        self._att_bias_rad = np.zeros(3, dtype=np.float64)

        self._step_idx = 0
        self._prev_baro_alt_m: float | None = None
        self._filtered_baro_vspeed = 0.0
        self._gnss_north_m = 0.0
        self._gnss_east_m = 0.0
        self._gnss_vn_mps = 0.0
        self._gnss_ve_mps = 0.0
        self._gnss_vd_mps = 0.0

    @classmethod
    def from_config_file(cls, path: str | Path) -> SensorSuite:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def reset(self, state: SimState, rng: np.random.Generator) -> SensorMeasurement:
        """Sample per-episode bounded tolerances and initialize GNSS/baro state."""
        self._step_idx = 0
        self._prev_baro_alt_m = None
        self._filtered_baro_vspeed = -state.vd_mps

        if self.enabled:
            imu = self._cfg["imu_icm42688p"]
            zro_rad = float(imu["gyro_zro_tol_dps"]) * _DEG_TO_RAD
            g_scale_tol = float(imu["gyro_scale_tol_frac"])
            self._gyro_bias = rng.uniform(-zro_rad, zro_rad, size=3)
            self._gyro_scale = rng.uniform(1.0 - g_scale_tol, 1.0 + g_scale_tol, size=3)

            ay_tol = float(imu["accel_zero_g_tol_g"]) * _G_MPS2
            a_scale_tol = float(imu["accel_scale_tol_frac"])
            self._ay_bias_mps2 = float(rng.uniform(-ay_tol, ay_tol))
            self._ay_scale = float(rng.uniform(1.0 - a_scale_tol, 1.0 + a_scale_tol))

            baro = self._cfg["baro_bmp390"]
            baro_tol_m = float(baro["relative_accuracy_tol_pa"]) / float(baro["isa_pa_per_m"])
            self._baro_offset_m = float(rng.uniform(-baro_tol_m, baro_tol_m))

            pitot = self._cfg["pitot_sdp33"]
            p_tol = float(pitot["span_error_tol_frac"])
            p_zero_tol = float(pitot.get("zero_point_tol_pa", 0.0))
            self._pitot_scale = float(rng.uniform(1.0 - p_tol, 1.0 + p_tol))
            self._pitot_offset_pa = float(rng.uniform(-p_zero_tol, p_zero_tol)) if p_zero_tol > 0.0 else 0.0

            ahrs = self._cfg["ahrs_effective"]
            att_tol = float(ahrs["static_att_tol_deg"]) * _DEG_TO_RAD
            hdg_tol = float(ahrs["static_hdg_tol_deg"]) * _DEG_TO_RAD
            self._att_bias_rad = np.array([
                rng.uniform(-att_tol, att_tol),
                rng.uniform(-att_tol, att_tol),
                rng.uniform(-hdg_tol, hdg_tol),
            ])
        else:
            self._gyro_bias[:] = 0.0
            self._gyro_scale[:] = 1.0
            self._ay_bias_mps2 = 0.0
            self._ay_scale = 1.0
            self._baro_offset_m = 0.0
            self._pitot_scale = 1.0
            self._pitot_offset_pa = 0.0
            self._att_bias_rad[:] = 0.0

        return self.measure(state, rng)

    def measure(self, state: SimState, rng: np.random.Generator) -> SensorMeasurement:
        """Produce sensor measurements for the current control step."""
        if not self.enabled:
            return SensorMeasurement(
                roll_rad=state.roll_rad,
                pitch_rad=state.pitch_rad,
                yaw_rad=state.yaw_rad,
                p_rad_s=state.p_rad_s,
                q_rad_s=state.q_rad_s,
                r_rad_s=state.r_rad_s,
                ay_mps2=state.ay_mps2,
                ias_mps=state.ias_mps,
                altitude_sl_m=state.altitude_sl_m,
                climb_rate_mps=-state.vd_mps,
                north_m=state.north_m,
                east_m=state.east_m,
                ground_speed_mps=state.ground_speed_mps,
                ground_track_rad=state.ground_track_rad,
            )

        imu = self._cfg["imu_icm42688p"]
        bits = int(imu["adc_bits"])
        gyro_fsr = float(imu["gyro_fsr_dps"]) * _DEG_TO_RAD
        gyro_sigma = (
            float(imu["gyro_noise_density_dps_sqrt_hz"])
            * _DEG_TO_RAD
            * math.sqrt(float(imu["gyro_bw_hz"]))
        )
        raw_rates = np.array([state.p_rad_s, state.q_rad_s, state.r_rad_s])
        noisy_rates = raw_rates * self._gyro_scale + self._gyro_bias + rng.normal(0.0, gyro_sigma, size=3)
        p_meas = _quantize(float(noisy_rates[0]), gyro_fsr, bits)
        q_meas = _quantize(float(noisy_rates[1]), gyro_fsr, bits)
        r_meas = _quantize(float(noisy_rates[2]), gyro_fsr, bits)

        acc_fsr = float(imu["accel_fsr_g"]) * _G_MPS2
        acc_sigma = (
            float(imu["accel_noise_density_ug_sqrt_hz"])
            * 1e-6
            * _G_MPS2
            * math.sqrt(float(imu["accel_bw_hz"]))
        )
        ay_meas = _quantize(
            state.ay_mps2 * self._ay_scale + self._ay_bias_mps2 + float(rng.normal(0.0, acc_sigma)),
            acc_fsr,
            bits,
        )

        # Barometer (50 Hz)
        baro = self._cfg["baro_bmp390"]
        baro_sigma_m = float(baro["pressure_rms_pa"]) / float(baro["isa_pa_per_m"])
        alt_meas = state.altitude_sl_m + self._baro_offset_m + float(rng.normal(0.0, baro_sigma_m))
        dt_ctrl = 1.0 / float(self.control_hz)
        if self._prev_baro_alt_m is not None:
            raw_vspeed = (alt_meas - self._prev_baro_alt_m) / dt_ctrl
            self._filtered_baro_vspeed = 0.75 * self._filtered_baro_vspeed + 0.25 * raw_vspeed
        self._prev_baro_alt_m = alt_meas

        # Pitot dynamic pressure -> IAS (50 Hz)
        pitot = self._cfg["pitot_sdp33"]
        rho = float(pitot["air_density_kg_m3"])
        qbar_true = 0.5 * rho * (state.ias_mps ** 2)
        qbar_max = float(pitot["range_pa"])
        qbar_meas = min(
            qbar_max,
            max(0.0, qbar_true * self._pitot_scale + self._pitot_offset_pa + float(rng.normal(0.0, float(pitot["noise_floor_pa"])))),
        )
        ias_meas = math.sqrt((2.0 * qbar_meas) / rho)

        # GNSS (10 Hz zero-order hold)
        if self._step_idx % self._gnss_period_steps == 0:
            gnss = self._cfg["gnss_max_m10s"]
            # Rayleigh CEP = 1.17741 * sigma_axis
            pos_sigma = float(gnss["horiz_cep_m"]) / 1.17741
            # 50th percentile of |N(0, sigma)| is 0.67449 * sigma
            vel_sigma = float(gnss["vel_median_mps"]) / 0.67449
            self._gnss_north_m = state.north_m + float(rng.normal(0.0, pos_sigma))
            self._gnss_east_m = state.east_m + float(rng.normal(0.0, pos_sigma))
            self._gnss_vn_mps = state.vn_mps + float(rng.normal(0.0, vel_sigma))
            self._gnss_ve_mps = state.ve_mps + float(rng.normal(0.0, vel_sigma))
            self._gnss_vd_mps = state.vd_mps + float(rng.normal(0.0, vel_sigma))

        self._step_idx += 1
        gs_meas = math.hypot(self._gnss_vn_mps, self._gnss_ve_mps)

        # Effective AHRS attitude & heading
        ahrs = self._cfg["ahrs_effective"]
        att_sigma = float(ahrs["att_rms_deg"]) * _DEG_TO_RAD
        hdg_sigma = float(ahrs["hdg_rms_deg"]) * _DEG_TO_RAD
        roll_meas = _wrap_pi(state.roll_rad + float(self._att_bias_rad[0]) + float(rng.normal(0.0, att_sigma)))
        pitch_meas = _wrap_pi(state.pitch_rad + float(self._att_bias_rad[1]) + float(rng.normal(0.0, att_sigma)))
        yaw_meas = _wrap_pi(state.yaw_rad + float(self._att_bias_rad[2]) + float(rng.normal(0.0, hdg_sigma)))
        track_meas = _wrap_pi(math.atan2(self._gnss_ve_mps, self._gnss_vn_mps)) if gs_meas > 0.5 else yaw_meas

        climb_rate_meas = 0.7 * self._filtered_baro_vspeed + 0.3 * (-self._gnss_vd_mps)

        return SensorMeasurement(
            roll_rad=roll_meas,
            pitch_rad=pitch_meas,
            yaw_rad=yaw_meas,
            p_rad_s=p_meas,
            q_rad_s=q_meas,
            r_rad_s=r_meas,
            ay_mps2=ay_meas,
            ias_mps=ias_meas,
            altitude_sl_m=alt_meas,
            climb_rate_mps=climb_rate_meas,
            north_m=self._gnss_north_m,
            east_m=self._gnss_east_m,
            ground_speed_mps=gs_meas,
            ground_track_rad=track_meas,
        )
