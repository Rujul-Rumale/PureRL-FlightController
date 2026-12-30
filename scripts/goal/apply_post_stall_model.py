"""Apply documented Viterna-Corrigan + Hoerner post-stall aerodynamic model to rev8_{20,22,24}.xml.

Strictly preserves attached-flow tables over alpha in [-6 deg, +8 deg] so cruise
trims (1.8-3.1 deg) remain 100% invariant, while adding:
1. Post-stall lift trough & Viterna flat-plate vortex curve (|alpha| > 8 deg, AR=10.927, CD90=1.307)
2. Separated-flow stall drag increment (0 inside [-8, +8] deg)
3. Center-of-pressure shift / nose-down stall pitch-break (0 inside [-8, +8] deg)
4. Post-stall roll-damping and aileron-effectiveness attenuation (1.0 inside [-8, +8] deg)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CL_POST_STALL_TABLE = """-3.141592653589793 0
-2.356194490192345 0.45
-1.5707963267948966 0
-1.0471975511965976 -0.44
-0.7853981633974483 -0.653
-0.5235987755982988 -0.70
-0.3490658503988659 -0.54
-0.2792526803190927 -0.48
-0.20943951023931956 -0.58
-0.17453292519943295 -0.52
-0.13962634015954636 -0.26
-0.10471975511965978 -0.077
0.0 0.439766
0.06981317007977318 0.804431
0.13962634015954636 1.05
0.17453292519943295 0.96
0.20943951023931956 0.78
0.2617993877991494 0.64
0.3490658503988659 0.62
0.5235987755982988 0.74
0.7853981633974483 0.653
1.0471975511965976 0.44
1.3089969389957472 0.20
1.5707963267948966 0
2.356194490192345 -0.45
3.141592653589793 0"""

CD_STALL_DELTA_TABLE = """-1.5707963267948966 0.107
-0.3490658503988659 0.14
-0.2792526803190927 0.11
-0.20943951023931956 0.05
-0.13962634015954636 0.0
0.13962634015954636 0.0
0.20943951023931956 0.05
0.2617993877991494 0.11
0.3490658503988659 0.14
1.5707963267948966 0.107"""

CM_STALL_BREAK_TABLE = """-3.141592653589793 0.0
-1.5707963267948966 0.40
-0.7853981633974483 0.30
-0.3839724354387525 0.22
-0.2792526803190927 0.14
-0.20943951023931956 0.06
-0.13962634015954636 0.0
0.13962634015954636 0.0
0.20943951023931956 -0.06
0.2792526803190927 -0.14
0.3839724354387525 -0.22
0.7853981633974483 -0.30
1.5707963267948966 -0.40
3.141592653589793 0.0"""

ATTACH_FACTOR_TABLE = """-1.5707963267948966 0.15
-0.3839724354387525 0.20
-0.2792526803190927 0.35
-0.20943951023931956 0.65
-0.13962634015954636 1.0
0.13962634015954636 1.0
0.20943951023931956 0.65
0.2792526803190927 0.35
0.3839724354387525 0.20
1.5707963267948966 0.15"""


def _make_table_el(table_data: str) -> ET.Element:
    tbl = ET.Element("table")
    iv = ET.SubElement(tbl, "independentVar", {"lookup": "row"})
    iv.text = "aero/alpha-rad"
    td = ET.SubElement(tbl, "tableData")
    td.text = table_data
    return tbl


def patch_rev8_xml(xml_path: Path) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    aero = root.find("aerodynamics")
    assert aero is not None

    # 1. Update aero/cl table
    cl_func = aero.find("function[@name='aero/cl']")
    assert cl_func is not None
    cl_td = cl_func.find(".//tableData")
    assert cl_td is not None
    cl_td.text = CL_POST_STALL_TABLE

    # 2. Add stall separation drag increment inside aero/drag sum (idempotent check)
    drag_sum = aero.find("axis[@name='DRAG']/function[@name='aero/drag']/product/sum")
    assert drag_sum is not None
    if drag_sum.find("table") is None:
        drag_sum.append(_make_table_el(CD_STALL_DELTA_TABLE))

    # 3. Add nose-down stall pitch break inside aero/pitch sum
    pitch_sum = aero.find("axis[@name='PITCH']/function[@name='aero/pitch']/product/sum")
    assert pitch_sum is not None
    if pitch_sum.find("table") is None:
        pitch_sum.append(_make_table_el(CM_STALL_BREAK_TABLE))

    # 4. Attenuate roll damping & aileron power above stall inside aero/roll sum
    roll_sum = aero.find("axis[@name='ROLL']/function[@name='aero/roll']/product/sum")
    assert roll_sum is not None
    products = roll_sum.findall("product")
    # products[1] is Clp*bi2vel*p, products[2] is Clda*aileron-total
    if products[1].find("table") is None:
        products[1].append(_make_table_el(ATTACH_FACTOR_TABLE))
    if products[2].find("table") is None:
        products[2].append(_make_table_el(ATTACH_FACTOR_TABLE))

    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=False)


def main() -> None:
    from src.sim import JSBSimAdapter

    # Measure before trim at 11.0 m/s
    sim_pre = JSBSimAdapter.from_config_file(REPO_ROOT / "configs" / "aircraft" / "rev8_22.json")
    st_pre, tr_pre = sim_pre.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445, psi_deg=0.0)

    for af in ("rev8_20", "rev8_22", "rev8_24"):
        p = REPO_ROOT / "models" / "aircraft" / af / f"{af}.xml"
        patch_rev8_xml(p)
        print(f"Patched documented post-stall model in {p}")

    # Verify cruise trim at 11.0 m/s is 100% invariant
    sim_post = JSBSimAdapter.from_config_file(REPO_ROOT / "configs" / "aircraft" / "rev8_22.json")
    st_post, tr_post = sim_post.reset_cruise_trim(h_sl_ft=200.0 / 0.3048, vc_kts=11.0 / 0.5144444444444445, psi_deg=0.0)
    print(f"Trim invariance check: alpha pre={math.degrees(st_pre.alpha_rad):.6f} post={math.degrees(st_post.alpha_rad):.6f}, "
          f"elev pre={tr_pre.trim_action.elevator:.6f} post={tr_post.trim_action.elevator:.6f}, "
          f"thr pre={tr_pre.trim_action.throttle:.6f} post={tr_post.trim_action.throttle:.6f}")


if __name__ == "__main__":
    main()
