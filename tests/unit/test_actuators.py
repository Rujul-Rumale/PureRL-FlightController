"""Unit tests for explicit actuator clipping, delay, lag, and rate limits."""

import math
import pytest

from src.sim import ActuatorBank, ActuatorChannelConfig, ActuatorCommand, ActuatorConfig


def test_actuator_clips_out_of_range_commands() -> None:
    bank = ActuatorBank(
        ActuatorConfig(
            aileron=ActuatorChannelConfig(rate_limit_per_s=1000.0, tau_s=0.0, delay_steps=0),
            elevator=ActuatorChannelConfig(rate_limit_per_s=1000.0, tau_s=0.0, delay_steps=0),
            rudder=ActuatorChannelConfig(rate_limit_per_s=1000.0, tau_s=0.0, delay_steps=0),
            throttle=ActuatorChannelConfig(rate_limit_per_s=1000.0, tau_s=0.0, delay_steps=0),
        )
    )
    bank.reset(ActuatorCommand(0.0, 0.0, 0.0, 0.0))
    out = bank.step(ActuatorCommand(5.0, -3.5, 2.0, -9.0), dt_s=0.02)
    assert out == ActuatorCommand(1.0, -1.0, 1.0, -1.0)


def test_actuator_enforces_delay_queue() -> None:
    bank = ActuatorBank(
        ActuatorConfig(
            aileron=ActuatorChannelConfig(rate_limit_per_s=100.0, tau_s=0.0, delay_steps=2),
            elevator=ActuatorChannelConfig(rate_limit_per_s=100.0, tau_s=0.0, delay_steps=0),
            rudder=ActuatorChannelConfig(rate_limit_per_s=100.0, tau_s=0.0, delay_steps=0),
            throttle=ActuatorChannelConfig(rate_limit_per_s=100.0, tau_s=0.0, delay_steps=0),
        )
    )
    bank.reset(ActuatorCommand(0.0, 0.0, 0.0, 0.0))
    s1 = bank.step(ActuatorCommand(0.8, 0.0, 0.0, 0.0), dt_s=0.02)
    s2 = bank.step(ActuatorCommand(0.8, 0.0, 0.0, 0.0), dt_s=0.02)
    s3 = bank.step(ActuatorCommand(0.8, 0.0, 0.0, 0.0), dt_s=0.02)
    assert s1.aileron == 0.0
    assert s2.aileron == 0.0
    assert math.isclose(s3.aileron, 0.8, abs_tol=1e-9)


def test_actuator_enforces_rate_limit_and_lag() -> None:
    bank = ActuatorBank(
        ActuatorConfig(
            aileron=ActuatorChannelConfig(rate_limit_per_s=4.0, tau_s=0.04, delay_steps=0),
            elevator=ActuatorChannelConfig(rate_limit_per_s=4.0, tau_s=0.04, delay_steps=0),
            rudder=ActuatorChannelConfig(rate_limit_per_s=4.0, tau_s=0.04, delay_steps=0),
            throttle=ActuatorChannelConfig(rate_limit_per_s=2.0, tau_s=0.10, delay_steps=0),
        )
    )
    bank.reset(ActuatorCommand(0.0, 0.0, 0.0, 0.0))
    dt = 0.02
    s1 = bank.step(ActuatorCommand(1.0, 0.0, 0.0, 1.0), dt_s=dt)
    # Rate limit bounds delta <= rate_limit * dt
    assert s1.aileron <= 4.0 * dt + 1e-12
    assert s1.throttle <= 2.0 * dt + 1e-12
    assert s1.aileron > 0.0
    assert s1.throttle > 0.0


def test_actuator_rejects_non_finite_command() -> None:
    bank = ActuatorBank()
    bank.reset()
    with pytest.raises(ValueError, match="Non-finite"):
        bank.step(ActuatorCommand(float("nan"), 0.0, 0.0, 0.0), dt_s=0.02)
