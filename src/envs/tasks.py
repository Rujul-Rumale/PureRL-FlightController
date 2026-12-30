"""Procedural task and trajectory generator covering curriculum stages S1-S7."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from src.sim.schema import NOMINAL_CRUISE_IAS_MPS, TaskReference
from src.sim.types import SimState

_KTS_TO_MPS = 0.5144444444444445

S7_WP_PATTERNS: tuple[str, ...] = (
    "polygon",
    "slalom_corridor",
    "dogleg_climb",
    "horizontal_scan",
    "vertical_scan",
    "spiral_climb",
    "spiral_descend",
    "zigzag_sweep",
    "bowtie_cross",
    "box_patrol",
    "staircase_ridge",
    "double_s_valley",
    "helix_orbit",
    "star_pentagram",
    "clover_leaf",
    "random_smooth",
)


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _lerp_angle(a: float, b: float, t: float) -> float:
    return _wrap_pi(a + t * _wrap_pi(b - a))


@dataclass(frozen=True)
class CurvePoint:
    """Dense 3D reference curve node with continuous tangent and signed curvature."""

    north_m: float
    east_m: float
    alt_m: float
    s_m: float
    chi_rad: float
    kappa_inv_m: float  # Signed path curvature (+ right turn, - left turn)


@dataclass
class TaskStepMetrics:
    """Ground-truth tracking quantities used for reward and evaluation."""

    ref: TaskReference
    cross_track_err_m: float
    along_track_delta_m: float
    track_err_rad: float
    heading_err_rad: float
    crab_angle_rad: float
    waypoint_accepted: bool
    route_completed: bool


class TaskManager:
    """Manages stage-specific references, procedural trajectories, and waypoint transitions."""

    def __init__(self, stages_cfg: dict[str, dict]) -> None:
        self._stages_cfg = stages_cfg
        self.stage_id: str = "S1_attitude"
        self.episode_s: float = 30.0
        self.initial_roll_offset_deg: float = 0.0
        self.initial_pitch_offset_deg: float = 0.0
        self.initial_psi_deg: float = 0.0

        self._ref = TaskReference()
        self._line_origin = (0.0, 0.0)
        self._prev_along_m = 0.0
        self._orbit_center = (0.0, 0.0)
        self._orbit_radius_m = 350.0
        self._orbit_dir = 1.0  # +1 CW, -1 CCW
        self._prev_orbit_angle = 0.0

        # Piecewise-linear path / waypoint list [(N, E), ...] + corresponding altitudes
        self._waypoints: list[tuple[float, float]] = []
        self._waypoints_alt_m: list[float] = []
        self._wp_idx = 0
        self._wp_closed = False
        self._wp_accept_radius_m = 50.0
        self._route_completed = False
        self._shape_name = "none"
        self._wp_pattern_name = "none"

        # Smooth dense curve state for S6 geometric paths and filleted S7 waypoints
        self._curve_pts: list[CurvePoint] = []
        self._curve_total_s: float = 0.0
        self._curve_closed: bool = False
        self._curve_idx: int = 0
        self._curve_waypoints_len: int = -1

        # Scheduled step & smooth ramp changes for S1 / S4
        self._step_schedule: list[tuple[float, dict[str, float]]] = []
        self._applied_schedule_idx = 0
        self._ramp_schedules: list[tuple[float, float, dict[str, tuple[float, float]]]] = []

    def sample_episode(
        self,
        stage_id: str,
        rng: np.random.Generator,
        trim_alt_m: float | None = None,
        trim_ias_mps: float = NOMINAL_CRUISE_IAS_MPS,
        wp_pattern: str | None = None,
    ) -> dict[str, float]:
        """Sample initial conditions and task geometry for a single episode."""
        if stage_id not in self._stages_cfg:
            raise ValueError(f"Unknown stage_id: {stage_id}")
        cfg = self._stages_cfg[stage_id]
        self.stage_id = stage_id
        self.episode_s = float(cfg["episode_s"])
        self._step_schedule = []
        self._applied_schedule_idx = 0
        self._ramp_schedules = []
        self._waypoints = []
        self._waypoints_alt_m = []
        self._wp_idx = 0
        self._wp_closed = False
        self._route_completed = False
        self._shape_name = "none"
        self._wp_pattern_name = "none"
        self._prev_along_m = 0.0
        self._curve_pts = []
        self._curve_total_s = 0.0
        self._curve_closed = False
        self._curve_idx = 0
        self._curve_waypoints_len = -1

        self.initial_roll_offset_deg = 0.0
        self.initial_pitch_offset_deg = 0.0
        self.initial_psi_deg = float(rng.uniform(0.0, 360.0))

        # Varied cruise altitude across flights (e.g. 200 m, 300 m, 400 m)
        if trim_alt_m is not None:
            base_alt_m = float(trim_alt_m)
        elif "cruise_alt_choices_m" in cfg and cfg["cruise_alt_choices_m"]:
            choices = [float(v) for v in cfg["cruise_alt_choices_m"]]
            base_alt_m = float(rng.choice(choices))
        else:
            base_alt_m = 300.0

        h_ft = base_alt_m / 0.3048
        vc_kts = trim_ias_mps / _KTS_TO_MPS

        if stage_id == "S1_attitude":
            r_off = float(cfg["init_roll_offset_deg"])
            p_off = float(cfg["init_pitch_offset_deg"])
            self.initial_roll_offset_deg = float(rng.uniform(-r_off, r_off))
            self.initial_pitch_offset_deg = float(rng.uniform(-p_off, p_off))
            r_ref = math.radians(float(rng.uniform(-cfg["ref_roll_max_deg"], cfg["ref_roll_max_deg"])))
            p_ref = math.radians(float(rng.uniform(-cfg["ref_pitch_max_deg"], cfg["ref_pitch_max_deg"])))
            self._ref = TaskReference(
                roll_ref_rad=r_ref,
                pitch_ref_rad=p_ref,
                alt_sl_ref_m=base_alt_m,
                ias_ref_mps=trim_ias_mps,
                att_active=True,
            )
            self._step_schedule.append((
                12.0,
                {
                    "roll_ref_rad": math.radians(float(rng.uniform(-cfg["ref_roll_max_deg"], cfg["ref_roll_max_deg"]))),
                    "pitch_ref_rad": math.radians(float(rng.uniform(-cfg["ref_pitch_max_deg"], cfg["ref_pitch_max_deg"]))),
                },
            ))

        elif stage_id in ("S2a_straight_calm", "S2b_straight_wind"):
            track_ref = math.radians(float(rng.uniform(0.0, 360.0)))
            hdg_off = float(rng.uniform(-cfg["init_heading_offset_deg"], cfg["init_heading_offset_deg"]))
            self.initial_psi_deg = (math.degrees(track_ref) + hdg_off) % 360.0
            lat_off = float(rng.uniform(-cfg["init_cross_track_m"], cfg["init_cross_track_m"]))
            self._line_origin = (
                -lat_off * (-math.sin(track_ref)),
                -lat_off * math.cos(track_ref),
            )
            self._ref = TaskReference(
                track_ref_rad=_wrap_pi(track_ref),
                heading_ref_rad=_wrap_pi(track_ref),
                alt_sl_ref_m=base_alt_m,
                ias_ref_mps=trim_ias_mps,
                track_active=True,
                alt_active=False,
            )

        elif stage_id == "S3_level_flight":
            alt_off = float(rng.uniform(-cfg["init_alt_offset_m"], cfg["init_alt_offset_m"]))
            ias_off = float(rng.uniform(-cfg["init_ias_offset_mps"], cfg["init_ias_offset_mps"]))
            vc_kts = (trim_ias_mps + ias_off) / _KTS_TO_MPS
            h_ft = max(140.0, base_alt_m + alt_off) / 0.3048
            track_ref = math.radians(self.initial_psi_deg)
            self._line_origin = (0.0, 0.0)
            self._ref = TaskReference(
                track_ref_rad=_wrap_pi(track_ref),
                heading_ref_rad=_wrap_pi(track_ref),
                alt_sl_ref_m=base_alt_m,
                ias_ref_mps=trim_ias_mps,
                track_active=True,
                alt_active=True,
            )

        elif stage_id == "S4_combined_refs":
            track0 = math.radians(self.initial_psi_deg)
            self._line_origin = (0.0, 0.0)
            self._ref = TaskReference(
                track_ref_rad=_wrap_pi(track0),
                heading_ref_rad=_wrap_pi(track0),
                alt_sl_ref_m=base_alt_m,
                ias_ref_mps=trim_ias_mps,
                track_active=True,
                alt_active=True,
            )
            d_trk = math.radians(float(rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 60.0)))
            d_alt = float(rng.choice([-1.0, 1.0]) * rng.uniform(cfg.get("min_alt_step_m",20.), cfg["alt_step_m"]))
            target_alt = max(150.0, min(550.0, base_alt_m + d_alt))
            new_ias = float(rng.uniform(cfg["ias_min_kts"], cfg["ias_max_kts"])) * _KTS_TO_MPS
            use_ramp = bool(rng.random() < 0.6)
            ramp_s = float(cfg.get("ramp_duration_s", 15.0))
            if use_ramp and ramp_s > 0.0:
                self._ramp_schedules.append((
                    8.0,
                    8.0 + ramp_s,
                    {
                        "track_ref_rad": (_wrap_pi(track0), _wrap_pi(track0 + d_trk)),
                        "heading_ref_rad": (_wrap_pi(track0), _wrap_pi(track0 + d_trk)),
                        "alt_sl_ref_m": (base_alt_m, target_alt),
                        "ias_ref_mps": (trim_ias_mps, new_ias),
                    },
                ))
            else:
                self._step_schedule.append((
                    10.0,
                    {
                        "track_ref_rad": _wrap_pi(track0 + d_trk),
                        "heading_ref_rad": _wrap_pi(track0 + d_trk),
                        "alt_sl_ref_m": target_alt,
                        "ias_ref_mps": new_ias,
                    },
                ))

        elif stage_id == "S5_coordinated_turns":
            r_m = float(rng.uniform(cfg["turn_radius_min_m"], cfg["turn_radius_max_m"]))
            d = float(rng.choice([-1.0, 1.0]))
            psi0 = math.radians(self.initial_psi_deg)
            right_n = -math.sin(psi0)
            right_e = math.cos(psi0)
            self._orbit_center = (d * r_m * right_n, d * r_m * right_e)
            self._orbit_radius_m = r_m
            self._orbit_dir = d
            self._prev_orbit_angle = math.atan2(-self._orbit_center[1], -self._orbit_center[0])
            self._ref = TaskReference(
                track_ref_rad=_wrap_pi(psi0),
                heading_ref_rad=_wrap_pi(psi0),
                alt_sl_ref_m=base_alt_m,
                ias_ref_mps=trim_ias_mps,
                curvature_ref_inv_m=d / r_m,
                track_active=True,
                alt_active=True,
                turn_active=True,
            )

        elif stage_id == "S6_geometric_paths":
            shape = str(rng.choice(["orbit", "racetrack", "figure8", "scurve"]))
            self._shape_name = shape
            r_m = float(rng.uniform(cfg["radius_min_m"], cfg["radius_max_m"]))
            psi0 = math.radians(self.initial_psi_deg)
            self._waypoints, self._wp_closed = self._generate_shape(shape, r_m, psi0)
            curvature_limit = None
            if "design_bank_deg" in cfg:
                bank = float(cfg["design_bank_deg"])
                speed = float(cfg.get("design_speed_mps", trim_ias_mps))
                if not 0 < bank <= 40 or speed <= 0:
                    raise ValueError("Invalid S6 bank/speed design limits")
                curvature_limit = 9.80665 * math.tan(math.radians(bank)) / speed**2
            self._curve_pts, self._curve_total_s = self._generate_smooth_s6_curve(
                shape, r_m, psi0, base_alt_m, curvature_limit
            )
            if curvature_limit is not None:
                # Use the same geometry for display/fallback and dense guidance.
                self._waypoints = [(p.north_m, p.east_m) for p in self._curve_pts]
            if cfg.get("align_initial_tangent", False):
                # Rotate the entire route, not just its reference: preserve the
                # geometry, curvature, aircraft heading, and sampled wind.
                rotation = _wrap_pi(psi0 - self._curve_pts[0].chi_rad)
                c, s = math.cos(rotation), math.sin(rotation)
                self._waypoints = [(c*n-s*e, s*n+c*e) for n, e in self._waypoints]
                self._curve_pts = [CurvePoint(c*p.north_m-s*p.east_m,
                    s*p.north_m+c*p.east_m, p.alt_m, p.s_m,
                    _wrap_pi(p.chi_rad+rotation), p.kappa_inv_m) for p in self._curve_pts]
            self._curve_closed = self._wp_closed
            self._curve_waypoints_len = len(self._waypoints)
            self._wp_accept_radius_m = 60.0
            self._wp_idx = 0
            k0 = self._curve_pts[0].kappa_inv_m if self._curve_pts else 0.0
            self._ref = TaskReference(
                track_ref_rad=_wrap_pi(psi0),
                heading_ref_rad=_wrap_pi(psi0),
                alt_sl_ref_m=base_alt_m,
                ias_ref_mps=trim_ias_mps,
                curvature_ref_inv_m=k0,
                track_active=True,
                alt_active=True,
                turn_active=(shape in ("orbit", "figure8")),
            )

        elif stage_id == "S7_waypoints":
            psi0 = math.radians(self.initial_psi_deg)
            self._wp_accept_radius_m = float(cfg["wp_accept_radius_m"])
            n_wps = int(cfg["num_waypoints"])
            alt_min = float(cfg.get("wp_alt_min_m", 150.0))
            alt_max = float(cfg.get("wp_alt_max_m", 500.0))
            wp_alts = self._generate_smooth_wp_altitudes(n_wps, rng, alt_min, alt_max)
            base_alt_m = float(wp_alts[0])
            h_ft = base_alt_m / 0.3048

            pattern = wp_pattern if wp_pattern is not None else str(rng.choice(S7_WP_PATTERNS))
            self._wp_pattern_name = pattern
            pts: list[tuple[float, float]] = [(0.0, 0.0)]
            d = float(rng.choice([-1.0, 1.0]))
            fwd_n, fwd_e = math.cos(psi0), math.sin(psi0)
            right_n, right_e = -math.sin(psi0), math.cos(psi0)

            def _rot_local(xs: list[tuple[float, float]], scale: float = 1.0) -> list[tuple[float, float]]:
                return [(scale * (x * fwd_n + y * right_n), scale * (x * fwd_e + y * right_e)) for x, y in xs]

            if pattern == "slalom_corridor":
                step_fwd = float(rng.uniform(860.0, 960.0))
                lat_amp = float(rng.uniform(520.0, 620.0))
                for k in range(1, n_wps + 1):
                    s_f = k * step_fwd
                    lat = d * lat_amp * math.sin(0.95 * math.pi * k / 2.5)
                    pts.append((s_f * fwd_n + lat * right_n, s_f * fwd_e + lat * right_e))
            elif pattern == "dogleg_climb":
                leg = float(rng.uniform(920.0, 1080.0))
                rel_xy = [
                    (0.95, 0.05 * d), (1.90, 0.45 * d), (2.75, 1.10 * d), (2.85, 2.05 * d),
                    (2.15, 2.75 * d), (1.25, 2.35 * d), (0.55, 1.60 * d), (-0.15, 0.85 * d),
                ]
                pts.extend(_rot_local(rel_xy[:n_wps], scale=leg))
            elif pattern in ("horizontal_scan", "vertical_scan"):
                # Chamfered boustrophedon survey lines aligned cleanly with initial heading lead-in
                scan_len = float(rng.uniform(1350.0, 1650.0))
                strip = float(rng.uniform(900.0, 1080.0))
                if pattern == "horizontal_scan":
                    # Lead ahead along nose then sweep broad side-to-side bands stepping downrange
                    raw_local = [
                        (1.00 * strip, 0.10 * d * scan_len),
                        (1.45 * strip, 0.75 * d * scan_len),
                        (2.05 * strip, 1.00 * d * scan_len),
                        (2.60 * strip, 0.70 * d * scan_len),
                        (2.85 * strip, -0.25 * d * scan_len),
                        (3.35 * strip, -0.75 * d * scan_len),
                        (3.95 * strip, -0.45 * d * scan_len),
                        (4.25 * strip, 0.50 * d * scan_len),
                    ]
                else:
                    # Lead ahead along nose then sweep longitudinal up/down raster lines stepping laterally
                    raw_local = [
                        (0.95 * scan_len, 0.08 * d * strip),
                        (1.30 * scan_len, 0.75 * d * strip),
                        (0.95 * scan_len, 1.45 * d * strip),
                        (0.10 * scan_len, 1.75 * d * strip),
                        (-0.45 * scan_len, 2.25 * d * strip),
                        (-0.15 * scan_len, 2.95 * d * strip),
                        (0.70 * scan_len, 3.25 * d * strip),
                        (1.45 * scan_len, 3.65 * d * strip),
                    ]
                pts.extend(_rot_local(raw_local[:n_wps], scale=1.0))
            elif pattern in ("spiral_climb", "spiral_descend"):
                r_start, r_end = (650.0, 1750.0) if pattern == "spiral_climb" else (1750.0, 700.0)
                cn, ce = d * r_start * right_n, d * r_start * right_e
                ang0 = math.atan2(-ce, -cn)
                for k in range(1, n_wps + 1):
                    frac = k / max(1, n_wps)
                    rk = r_start + frac * (r_end - r_start)
                    th = ang0 + d * (2.6 * math.pi * frac)
                    pts.append((cn + rk * math.cos(th), ce + rk * math.sin(th)))
                # Match smooth spiral altitude sweep
                lo_a = float(rng.uniform(alt_min + 10.0, alt_min + 60.0))
                hi_a = float(rng.uniform(alt_max - 60.0, alt_max - 10.0))
                a_seq = np.linspace(lo_a, hi_a, n_wps + 1) if pattern == "spiral_climb" else np.linspace(hi_a, lo_a, n_wps + 1)
                wp_alts = [float(round(a, 1)) for a in a_seq]
                # Enforce smooth step <= 32 m per leg
                for k in range(1, len(wp_alts)):
                    wp_alts[k] = float(max(alt_min, min(alt_max, wp_alts[k - 1] + max(-32.0, min(32.0, wp_alts[k] - wp_alts[k - 1])))))
                base_alt_m = float(wp_alts[0])
                h_ft = base_alt_m / 0.3048
            elif pattern == "zigzag_sweep":
                leg = float(rng.uniform(900.0, 1100.0))
                rel_xy = [
                    (0.90, 0.25 * d), (1.70, 0.90 * d), (2.55, 0.25 * d), (3.40, -0.50 * d),
                    (4.25, 0.25 * d), (5.05, 0.95 * d), (5.90, 0.25 * d), (6.75, -0.45 * d),
                ]
                pts.extend(_rot_local(rel_xy[:n_wps], scale=leg))
            elif pattern == "bowtie_cross":
                sc = float(rng.uniform(950.0, 1150.0))
                rel_xy = [
                    (0.95, 0.05 * d), (1.90, 0.55 * d), (2.40, 1.40 * d), (1.70, 2.05 * d),
                    (0.85, 1.35 * d), (0.15, 0.65 * d), (-0.45, 1.45 * d), (0.35, 2.25 * d),
                ]
                pts.extend(_rot_local(rel_xy[:n_wps], scale=sc))
            elif pattern == "box_patrol":
                sc = float(rng.uniform(900.0, 1080.0))
                rel_xy = [
                    (1.0, 0.05 * d), (1.95, 0.45 * d), (2.25, 1.40 * d), (1.95, 2.35 * d),
                    (1.0, 2.75 * d), (0.05, 2.35 * d), (-0.25, 1.40 * d), (0.05, 0.45 * d),
                ]
                pts.extend(_rot_local(rel_xy[:n_wps], scale=sc))
            elif pattern == "staircase_ridge":
                leg = float(rng.uniform(880.0, 1020.0))
                rel_xy = [(k * 0.98, d * 0.22 * math.sin(0.6 * k)) for k in range(1, n_wps + 1)]
                pts.extend(_rot_local(rel_xy, scale=leg))
                alt_0 = float(rng.uniform(alt_min + 15.0, alt_min + 65.0))
                wp_alts = [alt_0]
                for k in range(1, n_wps + 1):
                    step_k = 28.0 if k % 2 == 1 else 6.0
                    wp_alts.append(float(min(alt_max, wp_alts[-1] + step_k)))
                base_alt_m = float(wp_alts[0])
                h_ft = base_alt_m / 0.3048
            elif pattern == "double_s_valley":
                leg = float(rng.uniform(850.0, 1000.0))
                rel_xy = [
                    (0.9, 0.2 * d), (1.6, 0.9 * d), (1.9, 1.8 * d), (1.3, 2.5 * d),
                    (0.6, 3.2 * d), (0.9, 4.1 * d), (1.7, 4.7 * d), (2.6, 5.1 * d),
                ]
                pts.extend(_rot_local(rel_xy[:n_wps], scale=leg))
            elif pattern == "helix_orbit":
                r_m = float(rng.uniform(950.0, 1200.0))
                cn, ce = d * r_m * right_n, d * r_m * right_e
                ang0 = math.atan2(-ce, -cn)
                for k in range(1, n_wps + 1):
                    th = ang0 + d * (3.0 * math.pi * k / max(1, n_wps))
                    pts.append((cn + r_m * math.cos(th), ce + r_m * math.sin(th)))
                alt_0 = float(rng.uniform(170.0, 220.0))
                wp_alts = [float(min(alt_max, alt_0 + 28.0 * k)) for k in range(n_wps + 1)]
                base_alt_m = float(wp_alts[0])
                h_ft = base_alt_m / 0.3048
            elif pattern == "star_pentagram":
                sc = float(rng.uniform(1100.0, 1300.0))
                # Gentle wide 5-point sweeping chord traverse
                rel_xy = [
                    (1.0, 0.1 * d), (2.1, 0.55 * d), (1.6, 1.55 * d), (0.4, 1.95 * d),
                    (0.95, 2.95 * d), (2.05, 3.05 * d), (2.75, 2.15 * d), (1.95, 1.25 * d),
                ]
                pts.extend(_rot_local(rel_xy[:n_wps], scale=sc))
            elif pattern == "clover_leaf":
                sc = float(rng.uniform(950.0, 1150.0))
                rel_xy = [
                    (0.95, 0.15 * d), (1.70, 0.85 * d), (1.05, 1.65 * d), (0.15, 1.25 * d),
                    (-0.65, 1.95 * d), (-1.45, 1.25 * d), (-0.85, 0.35 * d), (0.05, -0.30 * d),
                ]
                pts.extend(_rot_local(rel_xy[:n_wps], scale=sc))
            elif pattern == "random_smooth":
                cur_n, cur_e = 0.0, 0.0
                hdg = psi0
                for step_i in range(n_wps):
                    # Gentle lead-in on WP1, bounded ~±45 deg turns thereafter
                    lim = 0.22 if step_i == 0 else 0.78
                    d_hdg = float(rng.uniform(-lim, lim))
                    hdg = _wrap_pi(hdg + d_hdg)
                    step_d = float(rng.uniform(920.0, 1250.0))
                    cur_n += step_d * math.cos(hdg)
                    cur_e += step_d * math.sin(hdg)
                    pts.append((cur_n, cur_e))
            else:
                r_base = float(rng.uniform(950.0, 1150.0))
                center_n = d * r_base * right_n
                center_e = d * r_base * right_e
                start_ang = math.atan2(-center_e, -center_n)
                for k in range(1, n_wps + 1):
                    theta = start_ang + d * (2.0 * math.pi * k / n_wps + float(rng.uniform(-0.05, 0.05)))
                    rad_k = r_base * float(rng.uniform(0.92, 1.08))
                    pts.append((center_n + rad_k * math.cos(theta), center_e + rad_k * math.sin(theta)))

            self._waypoints = pts
            self._waypoints_alt_m = wp_alts
            self._wp_closed = False
            self._wp_idx = 1
            self._curve_pts, self._curve_total_s = self._build_filleted_wp_curve(
                pts, wp_alts, self._wp_accept_radius_m, fillet_radius_m=400.0
            )
            self._curve_closed = False
            self._curve_waypoints_len = len(self._waypoints)
            self._ref = TaskReference(
                track_ref_rad=_wrap_pi(psi0),
                heading_ref_rad=_wrap_pi(psi0),
                alt_sl_ref_m=base_alt_m,
                ias_ref_mps=trim_ias_mps,
                curvature_ref_inv_m=0.0,
                track_active=True,
                alt_active=True,
                wp_active=True,
            )

        return {"h_sl_ft": h_ft, "vc_kts": vc_kts, "psi_deg": self.initial_psi_deg}

    @staticmethod
    def _generate_smooth_wp_altitudes(
        n_wps: int,
        rng: np.random.Generator,
        alt_min: float = 150.0,
        alt_max: float = 500.0,
    ) -> list[float]:
        """Generate smooth progressive altitudes across [150, 500] m for S7 waypoints."""
        lo = float(rng.uniform(alt_min, alt_min + 40.0))
        hi = float(rng.uniform(alt_max - 40.0, alt_max))
        mid = 0.5 * (lo + hi)
        amp = 0.5 * (hi - lo)
        # Smooth cosine sweep starting climb or descend gently across n_wps
        phase = float(rng.choice([math.pi, 0.0]) + rng.uniform(-0.35, 0.35))
        cycles = float(rng.uniform(0.65, 0.95))
        raw = [
            max(alt_min, min(alt_max, mid + amp * math.cos(2.0 * math.pi * cycles * (k / max(1, n_wps)) + phase)))
            for k in range(n_wps + 1)
        ]
        # Rate-limit step jumps between consecutive waypoints (~<= 1.6 m/s along filleted arc)
        smoothed = [raw[0]]
        max_step = 28.0
        for val in raw[1:]:
            prev = smoothed[-1]
            delta = max(-max_step, min(max_step, val - prev))
            smoothed.append(max(alt_min, min(alt_max, prev + delta)))
        return smoothed

    @staticmethod
    def _generate_shape(
        shape: str, radius_m: float, heading_rad: float
    ) -> tuple[list[tuple[float, float]], bool]:
        """Generate coarse polyline vertices (used for geometric bounds & plotting)."""
        pts: list[tuple[float, float]] = []
        c_h, s_h = math.cos(heading_rad), math.sin(heading_rad)

        def rot(fwd: float, right: float) -> tuple[float, float]:
            return (fwd * c_h - right * s_h, fwd * s_h + right * c_h)

        if shape == "orbit":
            n_pts = 48
            for i in range(n_pts):
                th = 2.0 * math.pi * i / n_pts
                pts.append(rot(radius_m * math.sin(th), radius_m * (1.0 - math.cos(th))))
            return pts, True
        if shape == "racetrack":
            straight = 2.5 * radius_m
            pts = [rot(0.0, 0.0), rot(straight, 0.0)]
            for i in range(1, 24):
                th = math.pi * i / 24.0
                pts.append(rot(straight + radius_m * math.sin(th), radius_m * (1.0 - math.cos(th))))
            pts.append(rot(0.0, 2.0 * radius_m))
            for i in range(1, 24):
                th = math.pi * i / 24.0
                pts.append(rot(-radius_m * math.sin(th), radius_m * (1.0 + math.cos(th))))
            return pts, True
        if shape == "figure8":
            n_pts = 72
            for i in range(n_pts):
                t = 2.0 * math.pi * i / n_pts
                pts.append(rot(radius_m * math.sin(t), radius_m * math.sin(t) * math.cos(t)))
            return pts, True
        n_pts = 120
        for i in range(n_pts + 1):
            frac = i / n_pts
            pts.append(rot(frac * 14.0 * radius_m, 0.75 * radius_m * math.sin(6.0 * math.pi * frac)))
        return pts, False

    @staticmethod
    def _smooth_curvatures(pts: list[CurvePoint], closed: bool, half_window_m: float = 28.0) -> list[CurvePoint]:
        """Apply light spatial smoothing over tangent transitions so roll-in/out stays steady."""
        n = len(pts)
        if n < 3:
            return pts
        out: list[CurvePoint] = []
        total_s = pts[-1].s_m + math.hypot(pts[0].north_m - pts[-1].north_m, pts[0].east_m - pts[-1].east_m)
        step_s = max(1.0, pts[1].s_m - pts[0].s_m)
        w = max(1, int(round(half_window_m / step_s)))
        for i in range(n):
            acc = 0.0
            cnt = 0
            for j in range(i - w, i + w + 1):
                if closed:
                    idx = j % n
                elif 0 <= j < n:
                    idx = j
                else:
                    continue
                acc += pts[idx].kappa_inv_m
                cnt += 1
            out.append(
                CurvePoint(
                    north_m=pts[i].north_m,
                    east_m=pts[i].east_m,
                    alt_m=pts[i].alt_m,
                    s_m=pts[i].s_m,
                    chi_rad=pts[i].chi_rad,
                    kappa_inv_m=acc / max(1, cnt),
                )
            )
        _ = total_s
        return out

    @classmethod
    def _generate_smooth_s6_curve(
        cls,
        shape: str,
        radius_m: float,
        heading_rad: float,
        alt_m: float,
        max_curvature_inv_m: float | None = None,
    ) -> tuple[list[CurvePoint], float]:
        """Generate dense (~12 m) smooth curve with continuous tangent & exact curvature."""
        c_h, s_h = math.cos(heading_rad), math.sin(heading_rad)

        def rot(fwd: float, right: float) -> tuple[float, float]:
            return (fwd * c_h - right * s_h, fwd * s_h + right * c_h)

        raw_pos: list[tuple[float, float, float]] = []  # (N, E, analytic_kappa)
        closed = shape != "scurve"
        ds_target = 12.0

        if shape == "orbit":
            n_pts = max(120, int(round(2.0 * math.pi * radius_m / ds_target)))
            for i in range(n_pts):
                th = 2.0 * math.pi * i / n_pts
                n, e = rot(radius_m * math.sin(th), radius_m * (1.0 - math.cos(th)))
                raw_pos.append((n, e, 1.0 / radius_m))

        elif shape == "racetrack":
            straight = 2.5 * radius_m
            n_st = max(40, int(round(straight / ds_target)))
            n_arc = max(60, int(round(math.pi * radius_m / ds_target)))
            # Straight 1: fwd 0 -> straight, right = 0
            for i in range(n_st):
                f = straight * (i / n_st)
                n, e = rot(f, 0.0)
                raw_pos.append((n, e, 0.0))
            # Semicircle 1: right turn radius_m
            for i in range(n_arc):
                th = math.pi * (i / n_arc)
                n, e = rot(straight + radius_m * math.sin(th), radius_m * (1.0 - math.cos(th)))
                raw_pos.append((n, e, 1.0 / radius_m))
            # Straight 2: fwd straight -> 0, right = 2 * radius_m
            for i in range(n_st):
                f = straight * (1.0 - i / n_st)
                n, e = rot(f, 2.0 * radius_m)
                raw_pos.append((n, e, 0.0))
            # Semicircle 2: right turn radius_m
            for i in range(n_arc):
                th = math.pi * (i / n_arc)
                n, e = rot(-radius_m * math.sin(th), radius_m * (1.0 + math.cos(th)))
                raw_pos.append((n, e, 1.0 / radius_m))

        elif shape == "figure8":
            n_pts = max(300, int(round(7.0 * radius_m / ds_target))) if max_curvature_inv_m is not None else 300
            for i in range(n_pts):
                t = 2.0 * math.pi * i / n_pts
                fwd = radius_m * math.sin(t)
                right = radius_m * math.sin(t) * math.cos(t)
                df = radius_m * math.cos(t)
                dr = radius_m * math.cos(2.0 * t)
                ddf = -radius_m * math.sin(t)
                ddr = -2.0 * radius_m * math.sin(2.0 * t)
                dn = df * c_h - dr * s_h
                de = df * s_h + dr * c_h
                ddn = ddf * c_h - ddr * s_h
                dde = ddf * s_h + ddr * c_h
                spd3 = max(1e-6, math.hypot(dn, de) ** 3)
                kappa = (dn * dde - de * ddn) / spd3
                n, e = rot(fwd, right)
                raw_pos.append((n, e, kappa))

        else:  # scurve (3-cycle smooth sine)
            length_m = 14.0 * radius_m
            amp_m = 0.75 * radius_m
            w = 6.0 * math.pi / length_m
            n_pts = max(360, int(round(length_m / ds_target)))
            for i in range(n_pts + 1):
                x = length_m * (i / n_pts)
                y = amp_m * math.sin(w * x)
                dy = amp_m * w * math.cos(w * x)
                ddy = -amp_m * w * w * math.sin(w * x)
                dn = c_h - dy * s_h
                de = s_h + dy * c_h
                ddn = -ddy * s_h
                dde = ddy * c_h
                spd3 = max(1e-6, math.hypot(dn, de) ** 3)
                kappa = (dn * dde - de * ddn) / spd3
                n, e = rot(x, y)
                raw_pos.append((n, e, kappa))

        if max_curvature_inv_m is not None:
            if max_curvature_inv_m <= 0:
                raise ValueError("Curvature bound must be positive")
            # Check analytic curvature before smoothing; enlarge the whole shape
            # and resample at the target spacing rather than masking sharp bends.
            scale = max(abs(p[2]) for p in raw_pos) / max_curvature_inv_m
            if scale > 1.0:
                return cls._generate_smooth_s6_curve(shape, radius_m * scale * 1.01,
                    heading_rad, alt_m, max_curvature_inv_m)

        curve: list[CurvePoint] = []
        s_acc = 0.0
        n_tot = len(raw_pos)
        for i in range(n_tot):
            if i > 0:
                s_acc += math.hypot(raw_pos[i][0] - raw_pos[i - 1][0], raw_pos[i][1] - raw_pos[i - 1][1])
            nxt = (i + 1) % n_tot if closed else min(n_tot - 1, i + 1)
            prv = (i - 1) % n_tot if closed else max(0, i - 1)
            dn = raw_pos[nxt][0] - raw_pos[prv][0]
            de = raw_pos[nxt][1] - raw_pos[prv][1]
            chi = _wrap_pi(math.atan2(de, dn))
            curve.append(CurvePoint(raw_pos[i][0], raw_pos[i][1], alt_m, s_acc, chi, raw_pos[i][2]))

        total_s = s_acc
        if closed and n_tot > 1:
            total_s += math.hypot(raw_pos[0][0] - raw_pos[-1][0], raw_pos[0][1] - raw_pos[-1][1])
        curve = cls._smooth_curvatures(curve, closed=closed, half_window_m=24.0)
        return curve, total_s

    @classmethod
    def _build_filleted_wp_curve(
        cls,
        wps: list[tuple[float, float]],
        alts: list[float],
        accept_radius_m: float,
        fillet_radius_m: float = 340.0,
    ) -> tuple[list[CurvePoint], float]:
        """Build smooth C1 circular-filleted 3D guidance path through 3D waypoints."""
        if len(wps) < 2:
            return [], 0.0

        ds_target = 14.0
        segments: list[tuple[float, float, float, float]] = []  # (N, E, alt, kappa)
        prev_end = wps[0]
        prev_alt = alts[0]

        for k in range(1, len(wps) - 1):
            p_prev = wps[k - 1]
            p_c = wps[k]
            p_next = wps[k + 1]
            v1_n, v1_e = p_c[0] - p_prev[0], p_c[1] - p_prev[1]
            v2_n, v2_e = p_next[0] - p_c[0], p_next[1] - p_c[1]
            l1 = math.hypot(v1_n, v1_e)
            l2 = math.hypot(v2_n, v2_e)
            if l1 < 1e-3 or l2 < 1e-3:
                continue
            u1_n, u1_e = v1_n / l1, v1_e / l1
            u2_n, u2_e = v2_n / l2, v2_e / l2
            dot = max(-0.9999, min(0.9999, u1_n * u2_n + u1_e * u2_e))
            delta = math.acos(dot)
            cross = u1_n * u2_e - u1_e * u2_n
            d_turn = 1.0 if cross >= 0.0 else -1.0

            if delta < 0.05:
                continue

            half = 0.5 * delta
            tan_h = max(1e-4, math.tan(half))
            sec_m1 = max(1e-4, 1.0 / math.cos(half) - 1.0)
            # Bound fillet so straight legs remain clean and arc passes inside WP accept cylinder
            r_max_leg = (0.38 * min(l1, l2)) / tan_h
            r_max_miss = (0.78 * accept_radius_m) / sec_m1
            r_fil = min(fillet_radius_m, r_max_leg, r_max_miss)
            t_d = r_fil * tan_h

            t1 = (p_c[0] - t_d * u1_n, p_c[1] - t_d * u1_e)
            t2 = (p_c[0] + t_d * u2_n, p_c[1] + t_d * u2_e)
            t1_alt = alts[k] - (t_d / l1) * (alts[k] - alts[k - 1])
            t2_alt = alts[k] + (t_d / l2) * (alts[k + 1] - alts[k])

            # Straight segment from prev_end -> t1
            seg_d = math.hypot(t1[0] - prev_end[0], t1[1] - prev_end[1])
            n_st = max(2, int(round(seg_d / ds_target)))
            for i in range(n_st):
                frac = i / n_st
                segments.append((
                    prev_end[0] + frac * (t1[0] - prev_end[0]),
                    prev_end[1] + frac * (t1[1] - prev_end[1]),
                    prev_alt + frac * (t1_alt - prev_alt),
                    0.0,
                ))

            # Circular arc T1 -> T2
            # Center lies perpendicular right/left of u1: right(u1) = (-u1_e, u1_n)
            c_n = t1[0] + d_turn * r_fil * (-u1_e)
            c_e = t1[1] + d_turn * r_fil * u1_n
            a0 = math.atan2(t1[1] - c_e, t1[0] - c_n)
            arc_len = r_fil * delta
            n_arc = max(8, int(round(arc_len / ds_target)))
            for i in range(n_arc + 1):
                frac = i / n_arc
                ang = a0 + d_turn * delta * frac
                segments.append((
                    c_n + r_fil * math.cos(ang),
                    c_e + r_fil * math.sin(ang),
                    t1_alt + frac * (t2_alt - t1_alt),
                    d_turn / max(1.0, r_fil),
                ))
            prev_end = t2
            prev_alt = t2_alt

        # Final straight leg prev_end -> last WP
        p_last = wps[-1]
        last_alt = alts[-1]
        seg_d = math.hypot(p_last[0] - prev_end[0], p_last[1] - prev_end[1])
        n_end = max(2, int(round(seg_d / ds_target)))
        for i in range(n_end + 1):
            frac = i / n_end
            segments.append((
                prev_end[0] + frac * (p_last[0] - prev_end[0]),
                prev_end[1] + frac * (p_last[1] - prev_end[1]),
                prev_alt + frac * (last_alt - prev_alt),
                0.0,
            ))

        curve: list[CurvePoint] = []
        s_acc = 0.0
        n_tot = len(segments)
        for i in range(n_tot):
            if i > 0:
                s_acc += math.hypot(segments[i][0] - segments[i - 1][0], segments[i][1] - segments[i - 1][1])
            nxt = min(n_tot - 1, i + 1)
            prv = max(0, i - 1)
            dn = segments[nxt][0] - segments[prv][0]
            de = segments[nxt][1] - segments[prv][1]
            chi = _wrap_pi(math.atan2(de, dn))
            curve.append(CurvePoint(segments[i][0], segments[i][1], segments[i][2], s_acc, chi, segments[i][3]))

        curve = cls._smooth_curvatures(curve, closed=False, half_window_m=24.0)
        return curve, s_acc

    def _eval_curve_at_s(self, s_query: float) -> tuple[float, float, float]:
        """Evaluate interpolated (chi_rad, kappa_inv_m, alt_m) at arc-length s_query."""
        curve = self._curve_pts
        n = len(curve)
        if n == 0:
            return 0.0, 0.0, self._ref.alt_sl_ref_m
        if self._curve_closed and self._curve_total_s > 0.0:
            s_q = s_query % self._curve_total_s
        else:
            s_q = max(0.0, min(self._curve_total_s, s_query))

        # Locate segment via fast local scan from _curve_idx
        idx = self._curve_idx
        for offset in range(-5, 50):
            cand = (idx + offset) % n if self._curve_closed else max(0, min(n - 2, idx + offset))
            nxt = (cand + 1) % n if self._curve_closed else cand + 1
            s0 = curve[cand].s_m
            s1 = self._curve_total_s if (self._curve_closed and nxt == 0) else curve[nxt].s_m
            if s0 <= s_q <= s1 and s1 > s0:
                t = (s_q - s0) / (s1 - s0)
                chi = _lerp_angle(curve[cand].chi_rad, curve[nxt].chi_rad, t)
                kap = curve[cand].kappa_inv_m + t * (curve[nxt].kappa_inv_m - curve[cand].kappa_inv_m)
                alt = curve[cand].alt_m + t * (curve[nxt].alt_m - curve[cand].alt_m)
                return chi, kap, alt
        return curve[idx].chi_rad, curve[idx].kappa_inv_m, curve[idx].alt_m

    def _project_onto_curve(
        self,
        state: SimState,
        lookahead_m: float = 40.0,
        alt_lookahead_m: float = 55.0,
    ) -> tuple[float, float, float, float, float]:
        """Return (ct_err_m, s_proj_m, chi_ref_rad, kappa_ref_inv_m, alt_ref_m)."""
        curve = self._curve_pts
        n = len(curve)
        closed = self._curve_closed
        n_segs = n if closed else (n - 1)

        best_d2 = float("inf")
        best_i = self._curve_idx
        best_t = 0.0
        best_pn = curve[best_i].north_m
        best_pe = curve[best_i].east_m

        for off in range(-6, 48):
            if closed:
                i = (self._curve_idx + off) % n
                j = (i + 1) % n
            else:
                i = self._curve_idx + off
                if i < 0 or i >= n_segs:
                    continue
                j = i + 1

            an, ae = curve[i].north_m, curve[i].east_m
            bn, be = curve[j].north_m, curve[j].east_m
            sn, se = bn - an, be - ae
            seg_len2 = sn * sn + se * se
            if seg_len2 < 1e-8:
                t = 0.0
            else:
                t = max(0.0, min(1.0, ((state.north_m - an) * sn + (state.east_m - ae) * se) / seg_len2))
            pn, pe = an + t * sn, ae + t * se
            d2 = (state.north_m - pn) ** 2 + (state.east_m - pe) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
                best_t = t
                best_pn = pn
                best_pe = pe

        self._curve_idx = best_i
        j_best = (best_i + 1) % n if closed else min(n - 1, best_i + 1)
        s0 = curve[best_i].s_m
        s1 = self._curve_total_s if (closed and j_best == 0) else curve[j_best].s_m
        s_proj = s0 + best_t * max(0.0, s1 - s0)

        chi_local = _lerp_angle(curve[best_i].chi_rad, curve[j_best].chi_rad, best_t)
        dn = state.north_m - best_pn
        de = state.east_m - best_pe
        ct_err = dn * (-math.sin(chi_local)) + de * math.cos(chi_local)

        chi_eval, kappa_eval, _ = self._eval_curve_at_s(s_proj + lookahead_m)
        _, _, alt_eval = self._eval_curve_at_s(s_proj + alt_lookahead_m)
        return ct_err, s_proj, chi_eval, kappa_eval, alt_eval

    def _apply_schedule(self, state: SimState) -> None:
        while (
            self._applied_schedule_idx < len(self._step_schedule)
            and state.sim_time_s >= self._step_schedule[self._applied_schedule_idx][0]
        ):
            updates = self._step_schedule[self._applied_schedule_idx][1]
            self._ref = TaskReference(
                roll_ref_rad=updates.get("roll_ref_rad", self._ref.roll_ref_rad),
                pitch_ref_rad=updates.get("pitch_ref_rad", self._ref.pitch_ref_rad),
                heading_ref_rad=updates.get("heading_ref_rad", self._ref.heading_ref_rad),
                track_ref_rad=updates.get("track_ref_rad", self._ref.track_ref_rad),
                alt_sl_ref_m=updates.get("alt_sl_ref_m", self._ref.alt_sl_ref_m),
                ias_ref_mps=updates.get("ias_ref_mps", self._ref.ias_ref_mps),
                cross_track_err_m=self._ref.cross_track_err_m,
                curvature_ref_inv_m=self._ref.curvature_ref_inv_m,
                wp_dist_m=self._ref.wp_dist_m,
                att_active=self._ref.att_active,
                track_active=self._ref.track_active,
                alt_active=self._ref.alt_active,
                turn_active=self._ref.turn_active,
                wp_active=self._ref.wp_active,
            )
            if "track_ref_rad" in updates:
                self._line_origin = (state.north_m, state.east_m)
                self._prev_along_m = 0.0
            self._applied_schedule_idx += 1

        for t0, t1, fields in self._ramp_schedules:
            if state.sim_time_s < t0:
                continue
            frac = 1.0 if state.sim_time_s >= t1 else max(0.0, (state.sim_time_s - t0) / max(1e-6, t1 - t0))
            if state.sim_time_s <= t1 + 0.03:
                chi_old = self._ref.track_ref_rad
                along_m = (state.north_m - self._line_origin[0]) * math.cos(chi_old) + (
                    state.east_m - self._line_origin[1]
                ) * math.sin(chi_old)
                new_trk = (
                    _lerp_angle(fields["track_ref_rad"][0], fields["track_ref_rad"][1], frac)
                    if "track_ref_rad" in fields
                    else self._ref.track_ref_rad
                )
                new_hdg = (
                    _lerp_angle(fields["heading_ref_rad"][0], fields["heading_ref_rad"][1], frac)
                    if "heading_ref_rad" in fields
                    else self._ref.heading_ref_rad
                )
                new_alt = (
                    fields["alt_sl_ref_m"][0] + frac * (fields["alt_sl_ref_m"][1] - fields["alt_sl_ref_m"][0])
                    if "alt_sl_ref_m" in fields
                    else self._ref.alt_sl_ref_m
                )
                new_ias = (
                    fields["ias_ref_mps"][0] + frac * (fields["ias_ref_mps"][1] - fields["ias_ref_mps"][0])
                    if "ias_ref_mps" in fields
                    else self._ref.ias_ref_mps
                )
                if "track_ref_rad" in fields:
                    # Pivot line cleanly at longitudinal projection so centerline stays continuous
                    self._line_origin = (
                        self._line_origin[0] + along_m * math.cos(chi_old),
                        self._line_origin[1] + along_m * math.sin(chi_old),
                    )
                    self._prev_along_m = 0.0
                self._ref = TaskReference(
                    roll_ref_rad=self._ref.roll_ref_rad,
                    pitch_ref_rad=self._ref.pitch_ref_rad,
                    heading_ref_rad=new_hdg,
                    track_ref_rad=new_trk,
                    alt_sl_ref_m=new_alt,
                    ias_ref_mps=new_ias,
                    cross_track_err_m=self._ref.cross_track_err_m,
                    curvature_ref_inv_m=self._ref.curvature_ref_inv_m,
                    wp_dist_m=self._ref.wp_dist_m,
                    att_active=self._ref.att_active,
                    track_active=self._ref.track_active,
                    alt_active=self._ref.alt_active,
                    turn_active=self._ref.turn_active,
                    wp_active=self._ref.wp_active,
                )

    def update(self, state: SimState, reset: bool = False) -> TaskStepMetrics:
        """Compute current TaskReference and ground-truth tracking metrics for SimState."""
        self._apply_schedule(state)
        ct_err = 0.0
        along_delta = 0.0
        wp_accepted = False

        if self.stage_id in ("S2a_straight_calm", "S2b_straight_wind", "S3_level_flight", "S4_combined_refs"):
            chi = self._ref.track_ref_rad
            dn = state.north_m - self._line_origin[0]
            de = state.east_m - self._line_origin[1]
            ct_err = dn * (-math.sin(chi)) + de * math.cos(chi)
            along_m = dn * math.cos(chi) + de * math.sin(chi)
            along_delta = 0.0 if reset else (along_m - self._prev_along_m)
            self._prev_along_m = along_m

        elif self.stage_id == "S5_coordinated_turns":
            rn = state.north_m - self._orbit_center[0]
            re = state.east_m - self._orbit_center[1]
            r = math.hypot(rn, re)
            ang = math.atan2(re, rn)
            d = self._orbit_dir
            ct_err = d * (self._orbit_radius_m - r)
            tangent_track = _wrap_pi(ang + d * (math.pi / 2.0))
            d_ang = _wrap_pi(ang - self._prev_orbit_angle)
            along_delta = 0.0 if reset else (d * d_ang * self._orbit_radius_m)
            self._prev_orbit_angle = ang
            self._ref = TaskReference(
                roll_ref_rad=self._ref.roll_ref_rad,
                pitch_ref_rad=self._ref.pitch_ref_rad,
                heading_ref_rad=tangent_track,
                track_ref_rad=tangent_track,
                alt_sl_ref_m=self._ref.alt_sl_ref_m,
                ias_ref_mps=self._ref.ias_ref_mps,
                cross_track_err_m=ct_err,
                curvature_ref_inv_m=d / self._orbit_radius_m,
                track_active=True,
                alt_active=True,
                turn_active=True,
            )

        elif self.stage_id in ("S6_geometric_paths", "S7_waypoints") and len(self._waypoints) >= 2:
            use_smooth_curve = (
                len(self._curve_pts) >= 2 and len(self._waypoints) == self._curve_waypoints_len
            )

            if use_smooth_curve:
                ct_err, s_proj, chi, kappa_ref, alt_ref = self._project_onto_curve(
                    state, lookahead_m=40.0, alt_lookahead_m=55.0
                )
                if reset:
                    along_delta = 0.0
                else:
                    raw_d = s_proj - self._prev_along_m
                    if self._curve_closed and self._curve_total_s > 0.0:
                        if raw_d < -0.5 * self._curve_total_s:
                            raw_d += self._curve_total_s
                        elif raw_d > 0.5 * self._curve_total_s:
                            raw_d -= self._curve_total_s
                    along_delta = raw_d
                self._prev_along_m = s_proj

                wp_dist = 0.0
                if self.stage_id == "S7_waypoints":
                    # Robust sequential waypoint trigger (cylinder OR along-track plane passage)
                    for _ in range(len(self._waypoints)):
                        a = self._waypoints[max(0, self._wp_idx - 1)]
                        b = self._waypoints[self._wp_idx]
                        seg_n, seg_e = b[0] - a[0], b[1] - a[1]
                        seg_len = max(1e-6, math.hypot(seg_n, seg_e))
                        along_seg = ((state.north_m - a[0]) * seg_n + (state.east_m - a[1]) * seg_e) / seg_len
                        dist_wp = math.hypot(b[0] - state.north_m, b[1] - state.east_m)
                        passed = (dist_wp <= self._wp_accept_radius_m) or (along_seg >= seg_len)
                        if passed and not self._route_completed:
                            wp_accepted = (dist_wp <= self._wp_accept_radius_m) or (along_seg >= seg_len)
                            if self._wp_idx < len(self._waypoints) - 1:
                                self._wp_idx += 1
                                continue
                            else:
                                self._route_completed = True
                        break
                    b_cur = self._waypoints[self._wp_idx]
                    wp_dist = math.hypot(b_cur[0] - state.north_m, b_cur[1] - state.east_m)

                self._ref = TaskReference(
                    track_ref_rad=chi,
                    heading_ref_rad=chi,
                    alt_sl_ref_m=alt_ref,
                    ias_ref_mps=self._ref.ias_ref_mps,
                    cross_track_err_m=ct_err,
                    curvature_ref_inv_m=kappa_ref,
                    wp_dist_m=wp_dist if self._ref.wp_active else 0.0,
                    track_active=True,
                    alt_active=True,
                    turn_active=self._ref.turn_active,
                    wp_active=self._ref.wp_active,
                )
            else:
                # Polygonal fallback (preserves explicit _waypoints override in unit tests)
                n_pts = len(self._waypoints)
                for _ in range(n_pts):
                    i0 = self._wp_idx % n_pts
                    i1 = (i0 + 1) % n_pts if self._wp_closed else min(n_pts - 1, i0 + 1)
                    a, b = self._waypoints[i0], self._waypoints[i1]
                    seg_n, seg_e = b[0] - a[0], b[1] - a[1]
                    seg_len = max(1e-6, math.hypot(seg_n, seg_e))
                    along_seg = ((state.north_m - a[0]) * seg_n + (state.east_m - a[1]) * seg_e) / seg_len
                    dist_b = math.hypot(b[0] - state.north_m, b[1] - state.east_m)
                    if (dist_b < self._wp_accept_radius_m) or (along_seg >= seg_len):
                        wp_accepted = True
                        if self._wp_closed:
                            self._wp_idx = (self._wp_idx + 1) % n_pts
                            continue
                        if self._wp_idx < n_pts - 2:
                            self._wp_idx += 1
                            continue
                        self._route_completed = True
                    break
                i0 = self._wp_idx % n_pts
                i1 = (i0 + 1) % n_pts if self._wp_closed else min(n_pts - 1, i0 + 1)
                a, b = self._waypoints[i0], self._waypoints[i1]
                seg_n, seg_e = b[0] - a[0], b[1] - a[1]
                chi = _wrap_pi(math.atan2(seg_e, seg_n))
                dn, de = state.north_m - a[0], state.east_m - a[1]
                ct_err = dn * (-math.sin(chi)) + de * math.cos(chi)
                along_m = dn * math.cos(chi) + de * math.sin(chi)
                along_delta = 0.0 if (reset or wp_accepted) else (along_m - self._prev_along_m)
                self._prev_along_m = along_m
                wp_dist = math.hypot(b[0] - state.north_m, b[1] - state.east_m)
                self._ref = TaskReference(
                    track_ref_rad=chi,
                    heading_ref_rad=chi,
                    alt_sl_ref_m=self._ref.alt_sl_ref_m,
                    ias_ref_mps=self._ref.ias_ref_mps,
                    cross_track_err_m=ct_err,
                    wp_dist_m=wp_dist if self._ref.wp_active else 0.0,
                    track_active=True,
                    alt_active=True,
                    turn_active=self._ref.turn_active,
                    wp_active=self._ref.wp_active,
                )

        self._ref = TaskReference(
            roll_ref_rad=self._ref.roll_ref_rad,
            pitch_ref_rad=self._ref.pitch_ref_rad,
            heading_ref_rad=self._ref.heading_ref_rad,
            track_ref_rad=self._ref.track_ref_rad,
            alt_sl_ref_m=self._ref.alt_sl_ref_m,
            ias_ref_mps=self._ref.ias_ref_mps,
            cross_track_err_m=ct_err,
            curvature_ref_inv_m=self._ref.curvature_ref_inv_m,
            wp_dist_m=self._ref.wp_dist_m,
            att_active=self._ref.att_active,
            track_active=self._ref.track_active,
            alt_active=self._ref.alt_active,
            turn_active=self._ref.turn_active,
            wp_active=self._ref.wp_active,
        )

        trk_err = _wrap_pi(self._ref.track_ref_rad - state.ground_track_rad)
        hdg_err = _wrap_pi(self._ref.heading_ref_rad - state.yaw_rad)
        crab = _wrap_pi(state.yaw_rad - state.ground_track_rad)

        return TaskStepMetrics(
            ref=self._ref,
            cross_track_err_m=ct_err,
            along_track_delta_m=along_delta,
            track_err_rad=trk_err,
            heading_err_rad=hdg_err,
            crab_angle_rad=crab,
            waypoint_accepted=wp_accepted,
            route_completed=self._route_completed,
        )
