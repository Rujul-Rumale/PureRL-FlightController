"""Lookup and interpolate measured static electric propulsion test points."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PropulsionEstimate:
    thrust_n: float
    current_a: float
    electrical_power_w: float


class StaticPropulsionMap:
    """Piecewise-linear throttle map backed only by configured measured points."""

    def __init__(self, points: list[dict[str, float]]) -> None:
        if len(points) < 2:
            raise ValueError("At least two measured propulsion points are required")
        ordered = sorted(points, key=lambda point: point["throttle"])
        self._throttle = np.asarray([point["throttle"] for point in ordered], dtype=float)
        self._values = np.asarray(
            [[point["thrust_n"], point["current_a"], point["electrical_power_w"]] for point in ordered],
            dtype=float,
        )
        if not np.all(np.isfinite(self._throttle)) or not np.all(np.isfinite(self._values)) or np.any(self._values < 0):
            raise ValueError("Propulsion points must contain finite, nonnegative values")
        if np.any(np.diff(self._throttle) <= 0) or self._throttle[0] < 0 or self._throttle[-1] > 1:
            raise ValueError("Measured throttle points must be strictly increasing within [0, 1]")

    def estimate(self, throttle: float) -> PropulsionEstimate:
        """Interpolate within the measured range. Refuse to extrapolate outside it."""
        if not self._throttle[0] <= throttle <= self._throttle[-1]:
            raise ValueError(
                f"Throttle {throttle} is outside the measured interval "
                f"[{self._throttle[0]}, {self._throttle[-1]}]"
            )
        thrust, current, power = (
            np.interp(throttle, self._throttle, self._values[:, column])
            for column in range(self._values.shape[1])
        )
        return PropulsionEstimate(thrust, current, power)


def load_static_propulsion_map(
    config_path: str | Path, battery: str = "3S"
) -> StaticPropulsionMap:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    battery_config = config["motor"]["battery_configurations"][battery]
    points = battery_config.get("points")
    if not points:
        raise ValueError(f"No measured propulsion points are configured for {battery}")
    return StaticPropulsionMap(points)


class EstimatedPropulsionMap:
    """Full-throttle-range engineering estimate using a similar propeller's advance-ratio curve.

    Positive thrust uses constant loaded RPM at each throttle (no unloading benefit).
    Current and input power are conservative static-load estimates. Windmilling is
    represented by an assumed disk drag after positive thrust disappears.
    """

    def __init__(self, config_path: str | Path, battery: str = "3S", scenario: str = "lower"):
        root = Path(__file__).resolve().parents[2]
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.settings = self.config["estimation"]
        self.reference = json.loads((root / self.settings["propeller_reference"]).read_text())
        self.battery = battery
        self.scenario = self.settings["scenarios"][scenario]
        self.voltage = self.config["motor"]["battery_configurations"][battery]["nominal_voltage_v"]
        self.measured = load_static_propulsion_map(config_path, "3S")

    def estimate(self, throttle: float, airspeed_mps: float = 0, density_kg_m3: float = 1.225,
                 voltage_v: float | None = None) -> PropulsionEstimate:
        voltage = self.voltage if voltage_v is None else voltage_v
        if not all(math.isfinite(x) for x in (throttle, airspeed_mps, density_kg_m3, voltage)):
            raise ValueError("Propulsion inputs must be finite")
        if not 0 <= throttle <= 1 or airspeed_mps < 0 or density_kg_m3 <= 0 or voltage <= 0:
            raise ValueError("Expected throttle in [0,1], forward airspeed >= 0, positive density/voltage")
        d = self.config["propeller"]["diameter_m"]
        disk_drag = .5 * density_kg_m3 * airspeed_mps**2 * math.pi * d*d/4 * self.settings["windmilling_disk_cd"]
        if throttle == 0:
            return PropulsionEstimate(-disk_drag, 0., 0.)
        # Quadratic continuation from the first measured point down to zero.
        anchor = self.measured.estimate(max(.5, throttle))
        low_scale = min(1., (throttle / .5)**2)
        static_thrust = anchor.thrust_n * low_scale
        power = anchor.electrical_power_w * low_scale * (voltage / 11.1)**3
        power = min(power, voltage * self.settings["assumed_current_cap_a"])
        ct0 = self.reference["ct"][0]
        cp0 = self.reference["cp"][0]
        rpm_hz = math.sqrt(static_thrust / (1.225 * ct0 * d**4)) * voltage / 11.1
        power_rpm_hz = (power * self.settings["assumed_motor_efficiency"] / (density_kg_m3 * cp0 * d**5))**(1/3)
        rpm_hz = min(rpm_hz, power_rpm_hz, self.config["motor"]["kv_rpm_per_volt"] * voltage / 60)
        j = airspeed_mps / max(1e-12, rpm_hz * d)
        ct = float(np.interp(j, self.reference["advance_ratio"], self.reference["ct"], right=0.))
        factor = self.scenario["thrust_factor"]
        if self.battery == "4S":
            factor *= self.scenario["additional_4s_factor"]
        thrust = max(0., ct) * density_kg_m3 * rpm_hz**2 * d**4 * factor
        # Gradually introduce disk drag as the propeller passes its zero-thrust advance ratio.
        drag_fraction = min(1., max(0., (j-self.reference["advance_ratio"][-1])/.15))
        return PropulsionEstimate(thrust-disk_drag*drag_fraction, power/voltage, power)
