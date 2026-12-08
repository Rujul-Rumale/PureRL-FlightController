"""Reproducible audit of bundled JSBSim fixed-wing candidate aircraft models."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
import jsbsim


def inventory_bundled_aircraft() -> list[str]:
    """Return sorted directory names bundled under JSBSim's aircraft folder."""
    ac_dir = os.path.join(jsbsim.get_default_root_dir(), "aircraft")
    return sorted(
        d for d in os.listdir(ac_dir) if os.path.isdir(os.path.join(ac_dir, d))
    )


def summarize_aircraft_xml(ac_name: str) -> dict[str, str]:
    """Extract basic metrics, mass, and description from a bundled aircraft XML."""
    xml_path = os.path.join(
        jsbsim.get_default_root_dir(), "aircraft", ac_name, f"{ac_name}.xml"
    )
    if not os.path.isfile(xml_path):
        return {"name": ac_name, "status": "no_main_xml"}

    tree = ET.parse(xml_path)
    root = tree.getroot()
    fh = root.find("fileheader")
    metrics = root.find("metrics")
    mass_bal = root.find("mass_balance")
    prop = root.find("propulsion")
    has_engine = prop is not None and prop.find("engine") is not None
    return {
        "name": ac_name,
        "author": (fh.findtext("author", "") if fh is not None else "").strip(),
        "wingspan_ft": (
            metrics.findtext("wingspan", "") if metrics is not None else ""
        ).strip(),
        "emptywt_lbs": (
            mass_bal.findtext("emptywt", "") if mass_bal is not None else ""
        ).strip(),
        "has_engine": str(has_engine),
        "description": (
            fh.findtext("description", "") if fh is not None else ""
        ).strip(),
    }


def trim_and_check_signs(
    ac_name: str,
    h_sl_ft: float,
    vc_kts: float,
    gamma_deg: float = 0.0,
) -> dict[str, float | bool | str]:
    """Load, run_ic, full-trim, check 1s free-run drift, and verify control signs."""
    fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(0)
    if not fdm.load_model(ac_name):
        return {"aircraft": ac_name, "trimmed": False, "error": "load_model failed"}

    fdm["ic/h-sl-ft"] = h_sl_ft
    fdm["ic/vc-kts"] = vc_kts
    fdm["ic/gamma-deg"] = gamma_deg
    fdm["propulsion/set-running"] = -1
    if not fdm.run_ic():
        return {"aircraft": ac_name, "trimmed": False, "error": "run_ic failed"}

    try:
        fdm.do_trim(1)
    except Exception as exc:  # noqa: BLE001
        return {"aircraft": ac_name, "trimmed": False, "error": str(exc)}

    ail_trim = float(fdm["fcs/aileron-cmd-norm"])
    elev_trim = float(fdm["fcs/elevator-cmd-norm"])
    ptrim = float(fdm["fcs/pitch-trim-cmd-norm"])
    rud_trim = float(fdm["fcs/rudder-cmd-norm"])
    thr_trim = float(fdm["fcs/throttle-cmd-norm"])
    alpha_deg = float(fdm["aero/alpha-deg"])
    theta_deg = float(fdm["attitude/theta-deg"])
    thrust_0 = float(fdm["propulsion/engine/thrust-lbs"])

    for _ in range(120):
        fdm.run()

    drift_p = float(fdm["velocities/p-rad_sec"])
    drift_q = float(fdm["velocities/q-rad_sec"])
    drift_r = float(fdm["velocities/r-rad_sec"])
    vc_after = float(fdm["velocities/vc-kts"])

    # Control-surface sign checks (+0.2 delta for 0.1s = 12 steps at 120 Hz)
    sign_results: dict[str, float] = {}
    for ctrl, rate_prop in [
        ("fcs/aileron-cmd-norm", "velocities/p-rad_sec"),
        ("fcs/elevator-cmd-norm", "velocities/q-rad_sec"),
        ("fcs/rudder-cmd-norm", "velocities/r-rad_sec"),
    ]:
        f_sign = jsbsim.FGFDMExec(None)
        f_sign.set_debug_level(0)
        f_sign.load_model(ac_name)
        f_sign["ic/h-sl-ft"] = h_sl_ft
        f_sign["ic/vc-kts"] = vc_kts
        f_sign["ic/gamma-deg"] = gamma_deg
        f_sign["propulsion/set-running"] = -1
        f_sign.run_ic()
        f_sign.do_trim(1)
        f_sign[ctrl] = f_sign[ctrl] + 0.2
        for _ in range(12):
            f_sign.run()
        sign_results[ctrl] = float(f_sign[rate_prop])

    return {
        "aircraft": ac_name,
        "trimmed": True,
        "alpha_deg": alpha_deg,
        "theta_deg": theta_deg,
        "ail_trim": ail_trim,
        "elev_trim": elev_trim,
        "ptrim": ptrim,
        "rud_trim": rud_trim,
        "thr_trim": thr_trim,
        "thrust_lbs": thrust_0,
        "drift_p": drift_p,
        "drift_q": drift_q,
        "drift_r": drift_r,
        "vc_after_1s": vc_after,
        "sign_ail_p": sign_results["fcs/aileron-cmd-norm"],
        "sign_elev_q": sign_results["fcs/elevator-cmd-norm"],
        "sign_rud_r": sign_results["fcs/rudder-cmd-norm"],
    }


def main() -> None:
    models = inventory_bundled_aircraft()
    print(f"JSBSim version: {jsbsim.__version__}")
    print(f"Bundled aircraft count: {len(models)}")
    for ac, h_ft, vc in [
        ("c172p", 2000.0, 85.0),
        ("c172x", 4000.0, 94.28),
        ("c172r", 2000.0, 90.0),
        ("J3Cub", 2000.0, 65.0),
        ("minisgs", 1000.0, 20.0),
    ]:
        info = summarize_aircraft_xml(ac)
        res = trim_and_check_signs(ac, h_ft, vc, 0.0)
        print(f"\n[{ac}] meta={info}")
        print(f"  trim={res}")


if __name__ == "__main__":
    main()
