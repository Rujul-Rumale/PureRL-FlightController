import copy
import json
import math
from pathlib import Path
import numpy as np
from src.envs.tasks import TaskManager


def test_alignment_preserves_route_geometry_and_rng():
    cfg = json.loads(Path("configs/environment/stages.json").read_text())["stages"]
    corrected = copy.deepcopy(cfg)
    corrected["S6_geometric_paths"]["align_initial_tangent"] = True
    shapes = set()
    for seed in range(30):
        a, b = TaskManager(cfg), TaskManager(corrected)
        ra, rb = np.random.default_rng(seed), np.random.default_rng(seed)
        ia, ib = a.sample_episode("S6_geometric_paths", ra), b.sample_episode("S6_geometric_paths", rb)
        shapes.add(b._shape_name)
        assert ia == ib and ra.random() == rb.random()
        error = (b._curve_pts[0].chi_rad-math.radians(ib["psi_deg"])+math.pi)%(2*math.pi)-math.pi
        assert abs(error) < 1e-12
        assert a._curve_total_s == b._curve_total_s
        for p, q in zip(a._curve_pts, b._curve_pts):
            assert p.kappa_inv_m == q.kappa_inv_m and p.s_m == q.s_m
            assert math.isclose(math.hypot(p.north_m, p.east_m), math.hypot(q.north_m, q.east_m), abs_tol=1e-9)
    assert shapes == {"orbit", "racetrack", "figure8", "scurve"}


def test_feasibility_bound_applies_to_actual_curve_turns():
    limit = 9.80665 * math.tan(math.radians(35)) / 58**2
    for shape in ("orbit", "racetrack", "figure8", "scurve"):
        points, length = TaskManager._generate_smooth_s6_curve(shape, 300, .7, 300, limit)
        positions = np.array([(p.north_m, p.east_m) for p in points])
        vectors = np.diff(positions, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        headings = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
        curvature = abs(np.diff(headings)) / (.5 * (lengths[:-1] + lengths[1:]))
        assert np.degrees(np.arctan(58**2 * max(curvature) / 9.80665)) <= 35.1
        assert max(lengths) < 20
