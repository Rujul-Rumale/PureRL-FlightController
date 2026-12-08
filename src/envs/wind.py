"""Explicit steady-wind and 1-cosine discrete gust models."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from src.sim.types import WindVector


@dataclass(frozen=True)
class GustPulse:
    """Smooth 1-cosine isolated gust pulse."""

    onset_s: float
    duration_s: float
    north_mps: float
    east_mps: float
    down_mps: float

    def evaluate(self, sim_time_s: float) -> WindVector:
        if sim_time_s < self.onset_s or sim_time_s > self.onset_s + self.duration_s:
            return WindVector(0.0, 0.0, 0.0)
        phase = (sim_time_s - self.onset_s) / self.duration_s
        scale = 0.5 * (1.0 - math.cos(2.0 * math.pi * phase))
        return WindVector(
            north_mps=self.north_mps * scale,
            east_mps=self.east_mps * scale,
            down_mps=self.down_mps * scale,
        )


class WindField:
    """Episode wind profile combining steady wind and optional gated discrete gusts."""

    def __init__(
        self,
        steady: WindVector | None = None,
        gusts: tuple[GustPulse, ...] = (),
    ) -> None:
        self.steady = steady or WindVector(0.0, 0.0, 0.0)
        self.gusts = gusts

    @classmethod
    def sample(
        cls,
        rng: np.random.Generator,
        wind_mode: str,
        max_steady_mps: float,
        allow_gusts: bool,
        episode_s: float,
        gust_bounds: dict[str, float],
    ) -> WindField:
        if wind_mode == "calm" or max_steady_mps <= 0.0:
            return cls(WindVector(0.0, 0.0, 0.0), ())

        speed = float(rng.uniform(0.0, max_steady_mps))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        steady = WindVector(
            north_mps=speed * math.cos(az),
            east_mps=speed * math.sin(az),
            down_mps=0.0,
        )

        gusts: list[GustPulse] = []
        if wind_mode == "gust" and allow_gusts:
            dur = float(
                rng.uniform(
                    float(gust_bounds["duration_min_s"]),
                    float(gust_bounds["duration_max_s"]),
                )
            )
            onset_min = float(gust_bounds["onset_min_s"])
            onset_max = max(onset_min + 0.5, episode_s - dur - 5.0)
            onset = float(rng.uniform(onset_min, onset_max))
            amp_h = float(
                rng.uniform(
                    float(gust_bounds["horiz_amp_min_mps"]),
                    float(gust_bounds["horiz_amp_max_mps"]),
                )
            )
            g_az = float(rng.uniform(0.0, 2.0 * math.pi))
            amp_v = float(
                rng.uniform(
                    -float(gust_bounds["vert_amp_max_mps"]),
                    float(gust_bounds["vert_amp_max_mps"]),
                )
            )
            gusts.append(
                GustPulse(
                    onset_s=onset,
                    duration_s=dur,
                    north_mps=amp_h * math.cos(g_az),
                    east_mps=amp_h * math.sin(g_az),
                    down_mps=amp_v,
                )
            )
        return cls(steady=steady, gusts=tuple(gusts))

    def at_time(self, sim_time_s: float) -> WindVector:
        wn = self.steady.north_mps
        we = self.steady.east_mps
        wd = self.steady.down_mps
        for g in self.gusts:
            dv = g.evaluate(sim_time_s)
            wn += dv.north_mps
            we += dv.east_mps
            wd += dv.down_mps
        return WindVector(north_mps=wn, east_mps=we, down_mps=wd)
