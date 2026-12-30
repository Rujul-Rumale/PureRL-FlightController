"""Build geographic routes for the time-limited navigation exercises."""
from dataclasses import dataclass
import math

from src.envs.coordinates import CRUISE, G, TAU, Frame, Route, unit, wrap
from src.sim.schema import TaskReference


@dataclass(frozen=True)
class AirspeedSchedule:
    initial_mps: float
    target_mps: float
    start_s: float
    end_s: float

    def at(self, elapsed_s):
        if elapsed_s < self.start_s:
            return self.initial_mps
        if elapsed_s >= self.end_s:
            return self.target_mps
        fraction = (elapsed_s - self.start_s) / (self.end_s - self.start_s)
        return self.initial_mps + fraction * (self.target_mps - self.initial_mps)


def origin_for(rng, mission_options):
    if "plan" in mission_options:
        return mission_options["plan"]["origin"]
    if "origin" in mission_options:
        return list(mission_options["origin"])
    return [float(rng.uniform(-55, 55)), float(rng.uniform(-180, 180))]


def build_exercise(tasks, ic, stage, cfg, mission_cfg, options, rng):
    """Return a plan, stage flags, and optional independent speed schedule."""
    origin = origin_for(rng, options)
    frame = Frame(*origin)
    speed = mission_cfg["design_speed_mps"]
    bank = mission_cfg["design_bank_deg"]
    min_radius = speed * speed / (G * math.tan(math.radians(bank)))
    ref = tasks._ref
    altitude = ref.alt_sl_ref_m
    start = complex(*tasks._line_origin)
    course = ref.track_ref_rad
    cruise = mission_cfg.get("cruise_mps", CRUISE)
    length = (speed if cruise < 20 else 70.) * tasks.episode_s + 400.
    schedule = None
    family = "straight"
    turn = ref.turn_active
    commands = []

    def line(target, height):
        commands.append({"type": "LINE", "to": frame.geo(target, height)})

    def orbit(kind, radius, direction, **extra):
        center = start + direction * 1j * radius * unit(course)
        command = dict(type=kind, center=frame.geo(center, altitude), radius_m=radius,
                       direction="CW" if direction > 0 else "CCW", **extra)
        if kind == "FIGURE8":
            command["second_center"] = frame.geo(2 * start - center, altitude)
        commands.append(command)

    if cfg.get("vertical_drill"):
        delta=float(options.get("delta_m",rng.choice([-1,1])*rng.choice([5,10,20,40,60])))
        altitude=250.
        ic["h_sl_ft"]=altitude/.3048
        family="climb" if delta>0 else "descent"
        distance=100.
        line(start+distance*unit(course),altitude)
        height=altitude
        changes=[delta] if cfg["vertical_drill"]=="ramp" else [delta/2,delta/2,-delta]
        for change in changes:
            distance+=max(140.,abs(change)*speed/(.55 if change>0 else .9))
            height+=change
            line(start+distance*unit(course),height)
            distance+=220.
            line(start+distance*unit(course),height)
        tasks.episode_s=distance/cruise*1.35
    elif stage == "S4_combined_refs":
        family = "combined"
        if tasks._ramp_schedules:
            begin, end, values = tasks._ramp_schedules[0]
            next_course = values["track_ref_rad"][1]
            next_altitude = values["alt_sl_ref_m"][1]
            next_speed = values["ias_ref_mps"][1]
        else:
            begin, values = tasks._step_schedule[0]
            end = begin
            next_course = values["track_ref_rad"]
            next_altitude = values["alt_sl_ref_m"]
            next_speed = values["ias_ref_mps"]
        schedule = AirspeedSchedule(ref.ias_ref_mps, next_speed, begin, end)
        corner = start + max(70. if cruise < 20 else 600., cruise * begin) * unit(course)
        line(corner, altitude)
        trim = 1.02 * min_radius * math.tan(abs(wrap(next_course - course)) / 2)
        transition_m = trim + max(300. if cruise < 20 else 950., abs(next_altitude - altitude) * speed / 1.4)
        if mission_cfg.get("vertical"):
            transition_m=max(transition_m,trim+abs(next_altitude-altitude)*speed/.45)
            length=transition_m+400
        line(corner + transition_m * unit(next_course), next_altitude)
        line(corner + length * unit(next_course), next_altitude)
    elif stage == "S5_coordinated_turns":
        family = "orbit"
        radius = max(tasks._orbit_radius_m, 1.02 * min_radius)
        if mission_cfg.get("vertical") and rng.random()<.7:
            change=float(rng.choice([-1,1])*rng.choice([10,20,40]))
            laps=math.ceil(abs(change)*speed/(.5*TAU*radius))
            orbit("SPIRAL",radius,tasks._orbit_dir,laps=laps,end_alt_m=altitude+change)
            family="spiral"
        else:
            orbit("ORBIT", radius, tasks._orbit_dir, laps=math.ceil(length / (TAU * radius)))
    elif stage == "S6_geometric_paths":
        family = str(options.get("family") or rng.choice(["orbit", "racetrack", "figure8", "scurve"]))
        altitude = ic["h_sl_ft"] * .3048
        course = math.radians(ic["psi_deg"])
        low = max(cfg["radius_min_m"], 1.02 * min_radius)
        radius = float(rng.uniform(low, max(low, cfg["radius_max_m"])))
        direction = int(rng.choice([-1, 1]))
        turn = family in ("orbit", "figure8")
        if family == "orbit":
            orbit("ORBIT", radius, direction, laps=math.ceil(length / (TAU * radius)))
        elif family == "racetrack":
            orbit("HOLD", radius, direction, straight_m=radius,
                  laps=math.ceil(length / ((TAU + 2) * radius)))
        elif family == "figure8":
            orbit("FIGURE8", radius, direction, laps=math.ceil(length / (2 * TAU * radius)))
        elif family == "scurve":
            position = start
            for offset_deg in (0, 30, 0, -30, 0):
                heading = course + direction * math.radians(offset_deg)
                position += (length / 5 + 150) * unit(heading)
                line(position, altitude)
        else:
            raise ValueError(f"Unsupported S6 path family {family}")
    else:
        line(start + length * unit(course), altitude)

    spec = dict(version=3, origin=origin, start=frame.geo(start, altitude), family=family,
                commands=commands)
    route = Route(options.get("plan", spec), speed, bank, cruise)
    if "plan" in options:
        # Keep the stage's sampled height and heading perturbations relative to the new route.
        n, e, height, _, heading, _ = route.sample(0.0)
        altitude_offset = ic["h_sl_ft"] * .3048 - altitude
        heading_offset = wrap(math.radians(ic["psi_deg"]) - course)
        ic["h_sl_ft"] = (height + altitude_offset) / .3048
        true_heading = heading - route.frame.north_angle(complex(n, e))
        ic["psi_deg"] = math.degrees(wrap(true_heading + heading_offset)) % 360
        if stage == "S6_geometric_paths":
            turn = route.spec["commands"][0]["type"] in ("ORBIT", "FIGURE8")

    flags = TaskReference(track_active=True, alt_active=not stage.startswith("S2"),
                          turn_active=turn, ias_ref_mps=cruise if stage=="S6_geometric_paths" else ref.ias_ref_mps)
    return route, flags, schedule
