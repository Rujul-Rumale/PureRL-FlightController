"""Unit/smoke tests verifying Phase 0 JSBSim model audit findings."""

from scripts.audit_jsbsim_models import inventory_bundled_aircraft, trim_and_check_signs


def test_jsbsim_bundled_inventory_contains_candidates() -> None:
    models = inventory_bundled_aircraft()
    assert len(models) == 60
    assert "c172p" in models
    assert "c172x" in models
    assert "J3Cub" in models
    assert "minisgs" in models
    # Rascal 110 is confirmed NOT bundled in upstream jsbsim-1.3.3
    assert "Rascal" not in models
    assert "Rascal110" not in models


def test_c172p_trims_and_control_signs_match_aerospace_convention() -> None:
    res = trim_and_check_signs("c172p", h_sl_ft=2000.0, vc_kts=85.0, gamma_deg=0.0)
    assert res["trimmed"] is True
    assert abs(float(res["drift_p"])) < 1e-4
    assert abs(float(res["drift_q"])) < 1e-4
    assert abs(float(res["drift_r"])) < 1e-4
    # +aileron -> +roll rate, +elevator (TE down) -> -pitch rate, +rudder (TE left) -> -yaw rate
    assert float(res["sign_ail_p"]) > 0.0
    assert float(res["sign_elev_q"]) < 0.0
    assert float(res["sign_rud_r"]) < 0.0


def test_j3cub_trims_and_control_signs_match_aerospace_convention() -> None:
    res = trim_and_check_signs("J3Cub", h_sl_ft=2000.0, vc_kts=65.0, gamma_deg=0.0)
    assert res["trimmed"] is True
    assert abs(float(res["drift_p"])) < 1e-4
    assert abs(float(res["drift_q"])) < 1e-4
    assert abs(float(res["drift_r"])) < 1e-4
    assert float(res["sign_ail_p"]) > 0.0
    assert float(res["sign_elev_q"]) < 0.0
    assert float(res["sign_rud_r"]) < 0.0
