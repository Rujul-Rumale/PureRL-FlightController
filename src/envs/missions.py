"""Versioned, curvature-bounded mission generation and ordered navigation.

Routes are sampled in arc length; curvature is geometric, never filtered to
make an infeasible route pass validation. Navigation instances own their cursor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


FAMILIES = ("transit", "survey", "slalom", "hold", "spiral", "mixed")


@dataclass(frozen=True)
class Mission:
    # Columns: north, east, altitude, arc length, heading, curvature.
    points: np.ndarray
    family: str
    duration_s: float
    design_speed_mps: float

    @property
    def length_m(self):
        return float(self.points[-1, 3])


def generate_mission(rng, cfg, heading=0.0):
    families = cfg.get("families", FAMILIES)
    family_weights = np.array([cfg.get("family_weights", {}).get(f, 1.0) for f in families], dtype=float)
    if not len(families) or np.any(family_weights <= 0) or not np.isfinite(family_weights).all():
        raise ValueError("Invalid mission family weights")
    family = str(rng.choice(families, p=family_weights / family_weights.sum()))
    if family not in FAMILIES:
        raise ValueError(f"Unknown mission family: {family}")
    buckets = cfg.get("duration_buckets_s", [[60, 180], [180, 600], [600, 1800]])
    weights = np.asarray(cfg.get("duration_weights", [.5, .3, .2]), dtype=float)
    if len(weights) != len(buckets) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid mission duration weights")
    lo, hi = buckets[int(rng.choice(len(buckets), p=weights / weights.sum()))]
    duration = float(rng.uniform(lo, hi))
    speed = float(cfg.get("cruise_mps", 43.7278))
    design_speed = float(cfg.get("design_speed_mps", 58.0))
    bank = float(cfg.get("design_bank_deg", 35.0))
    if not (0 < duration <= 1800 and 0 < bank <= 40 and design_speed >= speed > 0):
        raise ValueError("Mission duration, bank or speed outside supported bounds")
    section_length = duration * speed
    length = max(section_length, 1800 * speed) if cfg.get("sample_sections", False) and duration < 600 else section_length
    count = int(math.ceil(length / 10.0)) + 1
    s = np.linspace(0, length, count)
    ds = s[1] - s[0]
    max_k = 9.80665 * math.tan(math.radians(bank)) / design_speed**2
    # Smooth half-cosine curvature transitions (zero slope at both ends).
    k = np.zeros(count)
    cursor = 0
    sign = float(rng.choice([-1, 1]))
    while cursor < count - 1:
        kind = family if family != "mixed" else str(rng.choice(FAMILIES[:-1]))
        straight = int(rng.uniform(300, 1800) / ds)
        if kind == "transit":
            straight *= 2
        cursor = min(count - 1, cursor + straight)
        amplitude = max_k * float(rng.uniform(.45, 1.0))
        angle = {"survey": math.pi, "hold": 2 * math.pi,
                 "spiral": 3 * math.pi}.get(kind, float(rng.uniform(.3, 1.6)))
        ramp = 180.0
        plateau = max(0, angle / amplitude - ramp)
        turn_length = 2 * ramp + plateau
        end = min(count, cursor + int(turn_length / ds) + 1)
        x = s[cursor:end] - s[cursor]
        envelope = np.ones(len(x))
        entry = x < ramp
        exit_mask = x > ramp + plateau
        envelope[entry] = .5 - .5 * np.cos(math.pi * x[entry] / ramp)
        envelope[exit_mask] = .5 + .5 * np.cos(math.pi * (x[exit_mask] - ramp - plateau) / ramp)
        k[cursor:end] = sign * amplitude * envelope
        cursor = end
        if kind in ("survey", "slalom"):
            sign *= -1
        elif kind not in ("hold", "spiral"):
            sign = float(rng.choice([-1, 1]))
    # Fade curvature before the final arrival, including truncated primitives.
    k *= np.minimum(1.0, (length - s) / 180.0)
    chi = heading + np.concatenate(([0.0], np.cumsum(.5 * (k[:-1] + k[1:]) * ds)))
    mid = .5 * (chi[:-1] + chi[1:])
    n = np.concatenate(([0.0], np.cumsum(np.cos(mid) * ds)))
    e = np.concatenate(([0.0], np.cumsum(np.sin(mid) * ds)))
    # Smooth altitude wave; maximum climb/descent <= 1.5 m/s at design speed.
    base = float(rng.uniform(240, 410))
    amplitude = float(rng.uniform(20, 65))
    wavelength = max(float(rng.uniform(4000, 12000)), 2 * math.pi * amplitude * design_speed / 1.5)
    alt = base + amplitude * np.sin(2 * math.pi * s / wavelength + rng.uniform(-math.pi, math.pi))
    points = np.column_stack((n, e, alt, s, chi, k))
    if length > section_length:
        start = int(rng.integers(0, max(1, count - int(section_length / ds) - 1)))
        points = points[start:start + int(section_length / ds) + 1].copy()
        points[:, :2] -= points[0, :2].copy()
        rotation = heading - points[0, 4]
        n0, e0 = points[:, 0].copy(), points[:, 1].copy()
        points[:, 0] = n0 * math.cos(rotation) - e0 * math.sin(rotation)
        points[:, 1] = n0 * math.sin(rotation) + e0 * math.cos(rotation)
        points[:, 3] -= points[0, 3]
        points[:, 4] += rotation
    validate_mission(points, design_speed)
    return Mission(points, family, duration * 1.25, design_speed)


def validate_mission(points, speed):
    if not np.isfinite(points).all() or len(points) < 2 or np.any(np.diff(points[:, 3]) <= 0):
        raise ValueError("Invalid mission geometry")
    bank = np.degrees(np.arctan(speed**2 * np.abs(points[:, 5]) / 9.80665))
    climb = np.abs(np.diff(points[:, 2]) / np.diff(points[:, 3])) * speed
    if bank.max() > 40 or climb.max() > 1.5 + 1e-6:
        raise ValueError("Mission exceeds bank or climb design envelope")


class MissionNavigator:
    def __init__(self, mission):
        self.mission = mission
        self.s = 0.0
        self.high_water = 0.0

    def sample(self, distance):
        p = self.mission.points
        if distance <= 0:
            return p[0].copy()
        if distance >= p[-1, 3]:
            return p[-1].copy()
        i = int(np.searchsorted(p[:, 3], distance, side="right")) - 1
        fraction = (distance-p[i, 3]) / (p[i+1, 3]-p[i, 3])
        return p[i] + fraction * (p[i+1]-p[i])

    def update(self, north, east, altitude, speed, dt, reset=False):
        p = self.mission.points
        # A physically bounded arc-length window prevents jumping across loops.
        reach = 100.0 if reset else max(2.0, speed * dt * 2 + 1.0)
        lower, upper = max(0, self.s - reach), min(self.mission.length_m, self.s + reach)
        first = max(0, int(np.searchsorted(p[:, 3], lower)) - 1)
        last = min(len(p) - 1, int(np.searchsorted(p[:, 3], upper)) + 1)
        a, b = p[first:last], p[first + 1:last + 1]
        v = b[:, :2] - a[:, :2]
        fraction = np.clip(np.sum((np.array([north, east]) - a[:, :2]) * v, axis=1) / np.sum(v*v, axis=1), 0, 1)
        projected_s = np.clip(a[:, 3] + fraction * (b[:, 3] - a[:, 3]), lower, upper)
        positions = np.column_stack([np.interp(projected_s, p[:, 3], p[:, j]) for j in (0, 1)])
        best = int(np.argmin(np.sum((positions - [north, east])**2, axis=1)))
        previous = self.s
        self.s = float(projected_s[best])
        new_progress = max(0.0, self.s - self.high_water)
        self.high_water = max(self.high_water, self.s)
        local = self.sample(self.s)
        ct = -(north - local[0]) * math.sin(local[4]) + (east - local[1]) * math.cos(local[4])
        end = p[-1]
        completed = (self.s >= self.mission.length_m - 95 and
                     math.hypot(north-end[0], east-end[1]) <= 95 and abs(altitude-end[2]) <= 20)
        return ct, (0 if reset else new_progress + min(0, self.s - previous)), completed
