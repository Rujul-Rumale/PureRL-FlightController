"""Build REV8 mechanical inspection meshes in metres. Work in mm internally."""
from pathlib import Path
import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import trimesh as tm

ROOT = Path("models/rev8")
PARTS = ROOT / "parts"
GAP = 0.8
END_GAP = 1.0
BEVEL = 27


def frame(body, tail, side):
    if tail:
        c, s = np.cos(np.radians(40)), np.sin(np.radians(40))
        origin = np.array([791.94907, side * 11.25, 46])
        basis = np.array([[1, 0, 0], [0, side*c, s], [0, -side*s, c]])
        eta = np.array([.08, .91])
        stations = eta * 255.59875
        x = -(120.32 - 58.32*eta) * [.35, .59]
        height = 0
    else:
        c, s = np.cos(np.radians(2)), np.sin(np.radians(2))
        origin = np.array([266.01407, 0, -21.637])
        basis = np.array([[c, 0, -s], [0, side, 0], [s, 0, c]])
        stations = np.array([800.1263125, 1000.1263125])
        x = np.full(2, .75*209.21145)
        section = tm.intersections.mesh_plane(body, basis[0], origin + x[0]*basis[0])
        h = (section.reshape(-1, 3) - origin) @ basis[2]
        height = (h.min() + h.max()) / 2
    ends = origin + np.column_stack((x, stations, [height]*2)) @ basis
    axis = ends[1] - ends[0]
    length = np.linalg.norm(axis)
    axis /= length
    # A right-handed frame with local +x aft and +y pointing outboard.
    aft = np.cross(axis, basis[2]) * side
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((aft, axis, side*basis[2]))
    matrix[:3, 3] = ends[0]
    return matrix, length


def cutter(matrix, length, mobile):
    if mobile:
        profile = [(GAP/2 + abs(z)*np.tan(np.radians(BEVEL)), z) for z in (-30, 0, 30)]
        limits = [0, length]
    else:
        profile = [(-GAP/2, -30), (-GAP/2, 30)]
        limits = [-END_GAP, length+END_GAP]
    profile.extend([(100, 30), (100, -30)])
    return tm.convex.convex_hull(np.array([[x, y, z] for y in limits for x, z in profile])).apply_transform(matrix)


def save(name, mesh):
    if not mesh.is_volume:
        raise ValueError(f"Invalid solid {name}")
    mesh.copy().apply_scale(.001).export(PARTS / (name + ".stl"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vspscript", type=Path, help="OpenVSP vspscript executable")
    args = parser.parse_args()
    PARTS.mkdir(exist_ok=True)
    model = tm.load_mesh(ROOT / "REV8.stl")
    model.merge_vertices(digits_vertex=6)
    bodies = list(model.apply_scale(1000).split(only_watertight=False))
    wing, = [m for m in bodies if m.extents[1] > 2200]
    tails = [m for m in bodies if m.bounds[0, 0] > 660]
    assert len(tails) == 2
    rest = [m for m in bodies if m is not wing and m not in tails]
    tm.util.concatenate(rest).apply_scale(.001).export(PARTS / "airframe.stl")
    controls = {}
    assembly = list(rest)
    for parent in [wing, *tails]:
        tail = parent is not wing
        fixed = parent
        for side, suffix in [(1, "right"), (-1, "left")]:
            if tail and parent.centroid[1]*side < 0:
                continue
            name = ("ruddervator_" if tail else "aileron_") + suffix
            matrix, length = frame(parent, tail, side)
            fixed = tm.boolean.difference([fixed, cutter(matrix, length, False)], engine="manifold")
            panel = tm.boolean.intersection([parent, cutter(matrix, length, True)], engine="manifold")
            save(name, panel)
            assembly.append(panel)
            # In hinge coordinates rotation preserves span. The bevel keeps all
            # vertices aft of the notch for every angle up to the bevel angle.
            local = (panel.vertices - matrix[:3, 3]) @ matrix[:3, :3]
            x, y, z = local.T
            limit = 25 if tail else 20
            a = np.radians(limit)
            clearance = float((x*np.cos(a) - abs(z)*np.sin(a)).min() + GAP/2)
            if clearance < .7 or y.min() < -.001 or y.max() > length+.001:
                raise ValueError(f"Insufficient clearance {name}")
            for angle in (-limit, 0, limit):
                rotation = tm.transformations.rotation_matrix(np.radians(angle), matrix[:3, 1], matrix[:3, 3])
                overlap = tm.boolean.intersection([fixed, panel.copy().apply_transform(rotation)], engine="manifold")
                if len(overlap.faces):
                    raise ValueError(f"Collision {name} at {angle}")
            controls[name] = dict(origin_mm=matrix[:3, 3].tolist(), axis=matrix[:3, 1].tolist(),
                                  span_mm=length, limit_deg=limit, min_hinge_clearance_mm=clearance)
            print(name, length, clearance)
        save("tail_" + ("right" if parent.centroid[1]>0 else "left") if tail else "wing", fixed)
        assembly.append(fixed)
    tm.util.concatenate(assembly).apply_scale(.001).export(ROOT / "REV8_cut.stl")
    (PARTS / "hinges.json").write_text(json.dumps(controls, indent=2))
    if args.vspscript:
        target = ROOT / "REV8_cut.vsp3"
        subprocess.run([args.vspscript, "-script", ROOT / "cut.vspscript"], check=True)
        tree = ET.parse(target)
        # OpenVSP preserves obsolete control groups after deleting the wings.
        for parent in tree.findall(".//Control_Surface_Group/.."):
            parent.find("ControlSurfaceGroupCount").text = "0"
            for group in parent.findall("Control_Surface_Group"):
                parent.remove(group)
        counts = [int(e.text) for e in tree.findall(".//TMesh/Num_Tris")]
        names = ["wing", "tail_right", "tail_left", *controls]
        if counts != [len(tm.load_mesh(PARTS / (name + ".stl")).faces) for name in names]:
            raise ValueError("OpenVSP mesh import incomplete")
        tree.write(target, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
