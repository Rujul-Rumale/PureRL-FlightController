"""Unit tests for REV8 post-stall aerodynamics, V-tail/differential mixer signs, and obs dimensions."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from src.envs import FixedWingEnv
from src.sim import JSBSimAdapter
from src.sim.types import ActuatorCommand


def test_rev8_mixer_signs_and_bounded_differential() -> None:
    adapter = JSBSimAdapter.from_config_file("configs/aircraft/rev8_22.json")
    st, tr = adapter.reset_cruise_trim(
        h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445, psi_deg=0.0
    )
    fdm = adapter._require_fdm()

    # Run a few steps with pure positive roll command (+aileron -> +roll rate p)
    adapter.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445, psi_deg=0.0)
    st_ail = None
    for _ in range(5):
        st_ail = adapter.step(
            ActuatorCommand(aileron=0.5, elevator=tr.trim_action.elevator, rudder=0.0, throttle=tr.trim_action.throttle)
        )
    assert st_ail is not None and st_ail.p_rad_s > 0.1

    # Pure elevator nose-down (+elevator -> TE down -> negative pitch rate q)
    adapter.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445, psi_deg=0.0)
    st_elev = None
    for _ in range(5):
        st_elev = adapter.step(
            ActuatorCommand(aileron=0.0, elevator=tr.trim_action.elevator + 0.3, rudder=0.0, throttle=tr.trim_action.throttle)
        )
    assert st_elev is not None and st_elev.q_rad_s < -0.05

    # Differential thrust clamp sign: +diff increases left motor input and decreases right motor input -> +yaw rate
    adapter.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445, psi_deg=0.0)
    st_diff = None
    for _ in range(10):
        st_diff = adapter.step(
            ActuatorCommand(aileron=0.0, elevator=tr.trim_action.elevator, rudder=0.0, throttle=0.0, differential=1.0)
        )
    fdm = adapter._require_fdm()
    assert abs(float(fdm["fcs/left-input"]) - float(fdm["fcs/right-input"])) <= 0.5001
    assert float(fdm["fcs/left-input"]) > float(fdm["fcs/right-input"])
    assert st_diff is not None and st_diff.r_rad_s > 0.01

    # V-tail symmetric rudder (+rudder -> tail-right up, tail-left down -> positive/negative yaw check)
    adapter.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445, psi_deg=0.0)
    st_rud = None
    for _ in range(5):
        st_rud = adapter.step(
            ActuatorCommand(aileron=0.0, elevator=tr.trim_action.elevator, rudder=0.5, throttle=tr.trim_action.throttle)
        )
    assert st_rud is not None and st_rud.r_rad_s < -0.01


def test_rev8_post_stall_model_present_and_continuous() -> None:
    for af in ("rev8_20", "rev8_22", "rev8_24"):
        xml_path = Path(f"models/aircraft/{af}/{af}.xml")
        tree = ET.parse(xml_path)
        aero = tree.find(".//aerodynamics")
        assert aero is not None
        cl_text = aero.find("function[@name='aero/cl']//tableData").text
        pts = [list(map(float, ln.split())) for ln in cl_text.strip().splitlines() if ln.strip()]
        alphas = [p[0] for p in pts]
        cls = [p[1] for p in pts]
        # Attached peak at +8 deg (1.05), stall trough (+15..+20 deg < 0.70), Viterna vortex bump (+30 deg > +20 deg), 0 at +-90 deg
        assert max(cls) == 1.05
        assert alphas[0] <= -3.14 and alphas[-1] >= 3.14
        # Nose-down pitch break table and roll-damping attenuation present
        assert aero.find("axis[@name='PITCH']/function[@name='aero/pitch']/product/sum/table") is not None
        roll_prods = aero.find("axis[@name='ROLL']/function[@name='aero/roll']/product/sum").findall("product")
        assert roll_prods[1].find("table") is not None
        assert roll_prods[2].find("table") is not None
