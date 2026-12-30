"""Explicit, configurable actuator dynamics (clipping, delay, first-order lag, rate limit)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from src.sim.types import ActuatorCommand


@dataclass(frozen=True)
class ActuatorChannelConfig:
    """Per-channel dynamics parameters operating in normalized [-1, 1] space."""

    rate_limit_per_s: float = 4.0
    tau_s: float = 0.04
    delay_steps: int = 1

    def __post_init__(self) -> None:
        if self.rate_limit_per_s <= 0.0:
            raise ValueError("rate_limit_per_s must be positive")
        if self.tau_s < 0.0:
            raise ValueError("tau_s must be non-negative")
        if self.delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")


@dataclass(frozen=True)
class ActuatorConfig:
    """Configuration for the 4-channel fixed-wing actuator bank."""

    aileron: ActuatorChannelConfig = ActuatorChannelConfig(4.0, 0.04, 1)
    elevator: ActuatorChannelConfig = ActuatorChannelConfig(4.0, 0.04, 1)
    rudder: ActuatorChannelConfig = ActuatorChannelConfig(4.0, 0.04, 1)
    throttle: ActuatorChannelConfig = ActuatorChannelConfig(2.0, 0.10, 1)


class _SingleChannelActuator:
    """Single-channel actuator state machine: clip -> delay -> lag -> rate limit -> clip."""

    def __init__(self, cfg: ActuatorChannelConfig) -> None:
        self._cfg = cfg
        self._queue: deque[float] = deque()
        self._pos: float = 0.0

    def reset(self, initial_pos: float = 0.0) -> float:
        pos = max(-1.0, min(1.0, float(initial_pos)))
        self._pos = pos
        self._queue.clear()
        for _ in range(self._cfg.delay_steps):
            self._queue.append(pos)
        return self._pos

    def step(self, target_cmd: float, dt_s: float) -> float:
        if not math.isfinite(target_cmd):
            raise ValueError(f"Non-finite actuator command: {target_cmd}")
        if dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s}")

        clipped_cmd = max(-1.0, min(1.0, float(target_cmd)))
        if self._cfg.delay_steps > 0:
            self._queue.append(clipped_cmd)
            delayed = self._queue.popleft()
        else:
            delayed = clipped_cmd

        if self._cfg.tau_s > 0.0:
            alpha = 1.0 - math.exp(-dt_s / self._cfg.tau_s)
            desired = self._pos + alpha * (delayed - self._pos)
        else:
            desired = delayed

        max_delta = self._cfg.rate_limit_per_s * dt_s
        delta = max(-max_delta, min(max_delta, desired - self._pos))
        self._pos = max(-1.0, min(1.0, self._pos + delta))
        return self._pos

    @property
    def position(self) -> float:
        return self._pos


class ActuatorBank:
    """Four-channel fixed-wing actuator model enforced between policy and FDM."""

    def __init__(self, config: ActuatorConfig | None = None) -> None:
        self._config = config or ActuatorConfig()
        self._channels = {
            "aileron": _SingleChannelActuator(self._config.aileron),
            "elevator": _SingleChannelActuator(self._config.elevator),
            "rudder": _SingleChannelActuator(self._config.rudder),
            "throttle": _SingleChannelActuator(self._config.throttle),
            "differential": _SingleChannelActuator(self._config.throttle),
        }

    def reset(self, initial_cmd: ActuatorCommand | None = None) -> ActuatorCommand:
        cmd = initial_cmd or ActuatorCommand(0.0, 0.0, 0.0, -1.0)
        return ActuatorCommand(
            aileron=self._channels["aileron"].reset(cmd.aileron),
            elevator=self._channels["elevator"].reset(cmd.elevator),
            rudder=self._channels["rudder"].reset(cmd.rudder),
            throttle=self._channels["throttle"].reset(cmd.throttle),
            differential=self._channels["differential"].reset(cmd.differential),
        )

    def step(self, command: ActuatorCommand, dt_s: float) -> ActuatorCommand:
        return ActuatorCommand(
            aileron=self._channels["aileron"].step(command.aileron, dt_s),
            elevator=self._channels["elevator"].step(command.elevator, dt_s),
            rudder=self._channels["rudder"].step(command.rudder, dt_s),
            throttle=self._channels["throttle"].step(command.throttle, dt_s),
            differential=self._channels["differential"].step(command.differential, dt_s),
        )

    @property
    def current(self) -> ActuatorCommand:
        return ActuatorCommand(
            aileron=self._channels["aileron"].position,
            elevator=self._channels["elevator"].position,
            rudder=self._channels["rudder"].position,
            throttle=self._channels["throttle"].position,
            differential=self._channels["differential"].position,
        )
