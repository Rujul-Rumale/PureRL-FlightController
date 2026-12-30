"""Render 3D fixed-wing replays from recorded JSBSim state."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from src.envs.coordinates import Frame, Route
from src.reporting.flight_video import FF, label, run, verify

WIDTH, HEIGHT, FPS = 1280, 720, 24
BG, INK, MUTED = "#071423", "#F2F7FC", "#AAC1D1"
PLAN, FLOWN, ALERT = "#FFC559", "#60E5DD", "#FF8E7E"


def body_to_ned(roll, pitch, yaw):
    """Rotate body forward/right/down to navigation north/east/down."""
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array([
        [cp*cy, sr*sp*cy-cr*sy, cr*sp*cy+sr*sy],
        [cp*sy, sr*sp*sy+cr*cy, cr*sp*sy-sr*cy],
        [-sp, sr*cp, cr*cp],
    ])


def plane_mesh():
    """Stylized high-wing single-engine aircraft in body axes."""
    faces = []

    def ring(x, half_width, top, bottom):
        return [(x, -half_width, top), (x, half_width, top),
                (x, half_width, bottom), (x, -half_width, bottom)]

    sections = [ring(3.6, .33, -.36, .42), ring(1.25, .65, -.94, .55),
                ring(-1.2, .62, -.53, .54), ring(-3.65, .17, -.15, .15)]
    shades = ["#EDF5FF", "#7498AF", "#375368", "#9EBBCB"]
    faces.append((sections[0], "#C6D8E7"))
    for front, tail in zip(sections, sections[1:]):
        for i, shade in enumerate(shades):
            j = (i + 1) % 4
            faces.append(([front[i], front[j], tail[j], tail[i]], shade))
    for side, tip in [(-1, "#FF705F"), (1, "#6FEAD3")]:
        faces.extend([
            ([(1.26, 0, -.69), (.85, side*5.15, -.54),
              (-.75, side*5.15, -.54), (-1.1, 0, -.69)], "#EDF6FB"),
            ([(.85, side*5.15, -.56), (.83, side*5.57, -.54),
              (-.70, side*5.57, -.54), (-.75, side*5.15, -.56)], tip),
            ([(-2.6, 0, -.08), (-3.05, side*1.87, -.07),
              (-3.83, side*1.7, -.07), (-3.92, 0, -.08)], "#CBDDEA"),
            ([(1.83, side*.52, -.64), (1.18, side*.66, -.91),
              (-.13, side*.65, -.57), (.78, side*.65, -.23)], "#245271"),
        ])
    faces.append(([(-2.52, 0, -.14), (-3.34, 0, -1.48),
                   (-3.91, 0, -1.57), (-3.74, 0, .12)], "#67BAD9"))
    faces.append(([(3.66, -.13, -1.48), (3.66, .13, -1.4),
                   (3.66, .13, 1.48), (3.66, -.13, 1.4)], "#8CABC0"))
    return [(np.asarray(vertices), color) for vertices, color in faces]


MESH = plane_mesh()


def uav_rev7_mesh(twin=False):
    """REV 7 proportions, V-tail and pusher, simplified for legible flight replay."""
    faces = []
    sections = [(0., .012, .027), (.092, .0475, .005), (.536, .038, .010), (.86, .021, .027)]
    rings = [np.array([(x,-w,z-.8*w),(x,w,z-.8*w),(x,w,z+.8*w),(x,-w,z+.8*w)])
             for x,w,z in sections]
    for front, rear in zip(rings,rings[1:]):
        for i in range(4):
            faces.append((np.array([front[i],front[(i+1)%4],rear[(i+1)%4],rear[i]]),'#AEC9D9'))
    for side,color in ((-1,'#FF705F'),(1,'#60E5DD')):
        faces.append((np.array([(.266,0,-.022),(.266,side*1.143,-.022),
                               (.475,side*1.143,-.029),(.475,0,-.029)]),'#EDF6FB'))
        faces.append((np.array([(.423,side*.800,-.027),(.423,side*1.,-.027),
                               (.475,side*1.,-.029),(.475,side*.800,-.029)]),color))
        faces.append((np.array([(.672,side*.011,.046),(.730,side*.207,.210),
                               (.792,side*.207,.210),(.792,side*.011,.046)]),color))
    faces.append((np.array([(.897,-.007,-.100),(.897,.007,-.100),
                           (.897,.007,.154),(.897,-.007,.154)]),'#93B5CB'))
    if twin:
        faces.pop()
        for y in (-.35,.35):
            faces.append((np.array([(.20,y-.019,-.022),(.44,y-.019,-.022),
                                    (.44,y+.019,-.022),(.20,y+.019,-.022)]),'#529AC6'))
            faces.append((np.array([(.196,y-.009,-.149),(.196,y+.009,-.149),
                                    (.196,y+.009,.105),(.196,y-.009,.105)]),'#FFBE52'))
    # OpenVSP aft/right/up metres to the renderer's enlarged forward/right/down body axes.
    return [((vertices-np.array([.307366,0,.005]))*np.array([-5,5,-5]),color)
            for vertices,color in faces]


def get_route(track):
    if "reference_ne_alt" in track:
        return np.asarray(track["reference_ne_alt"])
    if "plan" not in track:
        return None
    return Route(track["plan"]).points[:, :3]


def dotted(draw, coords, color, scale=1):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    for start in np.arange(0, distance[-1], 12 * scale):
        samples = [start, min(start + 6 * scale, distance[-1])]
        pixels = np.column_stack([np.interp(samples, distance, channel) for channel in coords.T])
        draw.line([tuple(point) for point in pixels], fill=color, width=round(3 * scale))


def render_clip(path, case, playback=5, height=720):
    pixel_scale = height / HEIGHT
    width = round(WIDTH * pixel_scale)

    def px(*coords):
        return tuple(round(value * pixel_scale) for value in coords)

    def caption(draw, x, y, value, size, *args, **kwargs):
        label(draw, *px(x, y), value, round(size * pixel_scale), *args, **kwargs)

    track, episode = case["track"], case["episode"]
    rows = track["points"]
    times = np.asarray([row["t"] for row in rows])
    position = np.asarray([[row["n"], row["e"], row["alt_m"]] for row in rows])
    attitudes = np.unwrap(np.deg2rad([[row[key] for key in ("roll_deg", "pitch_deg", "yaw_deg")]
                                     for row in rows]), axis=0)
    airspeed = np.asarray([row["ias_mps"] for row in rows])
    cross_track = np.asarray([row["ct_m"] for row in rows])
    route = get_route(track)
    if route is not None and track.get("plan") and case["stage"] != "S7" and "reference_ne_alt" not in track:
        remaining = rows[-1]["nav"]["remaining_m"]
        length = Route(track["plan"]).length_m
        end = min(len(route), max(2, math.ceil((length-remaining+250)/length*len(route))))
        route = route[:end]
    combined = np.vstack([route, position]) if route is not None else position
    span = np.ptp(combined, axis=0)
    center = (combined.min(axis=0) + combined.max(axis=0)) / 2
    z_scale = min(12., max(1., .27 * max(span[:2]) / max(15., span[2])))
    azimuth, elevation = map(math.radians, (34, 34))
    ca, sa, ce, se = math.cos(azimuth), math.sin(azimuth), math.cos(elevation), math.sin(elevation)
    # Projection accepts NED vectors. Larger depth is nearer the viewer.
    screen = np.array([[-sa, ca, 0.], [se*ca, se*sa, ce]])
    depth = np.array([ce*ca, ce*sa, -se])

    def camera(points):
        shifted = points - center
        shifted[..., 2] *= -z_scale
        return shifted @ screen.T

    projected = camera(combined)
    projected_center = (projected.min(axis=0) + projected.max(axis=0)) / 2
    scale = min(898 / max(150, np.ptp(projected[:, 0])), 412 / max(150, np.ptp(projected[:, 1])))

    def project(points):
        return ((camera(points)-projected_center)*scale + [491, 344]) * pixel_scale

    bg = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(bg)
    draw.rounded_rectangle(px(983, 105, 1261, 612), radius=round(16 * pixel_scale), fill="#102538")
    viewport = px(20, 105)
    map_panel = Image.new("RGB", px(947, 508), "#102538")
    map_draw = ImageDraw.Draw(map_panel)
    map_mask = Image.new("L", map_panel.size)
    ImageDraw.Draw(map_mask).rounded_rectangle(
        (0, 0, map_panel.width - 1, map_panel.height - 1), radius=round(16 * pixel_scale), fill=255)
    ground_alt = combined[:, 2].min() - max(6., 26 / z_scale)
    for j in range(2):
        for distance in np.linspace(combined[:, j].min(), combined[:, j].max(), 6):
            ends = np.zeros((2, 3))
            ends[:, j] = distance
            ends[:, 1-j] = [combined[:, 1-j].min(), combined[:, 1-j].max()]
            ends[:, 2] = ground_alt
            pixels = project(ends) - viewport
            map_draw.line(tuple(map(tuple, pixels)), fill="#2A4356", width=1)
    if route is not None:
        dotted(map_draw, project(route) - viewport, PLAN, pixel_scale)
    bg.paste(map_panel, viewport, map_mask)
    if route is not None:
        caption(draw, 33, 640, "Dashed reference route", 19, PLAN, True)
    caption(draw, 279, 640, "Recorded flight", 19, FLOWN, True)
    caption(draw, 938, 640, f"Vertical scale {z_scale:.1f}x  /  aircraft enlarged", 17, MUTED, anchor="rm")
    caption(draw, 24, 31, case["title"], 33, INK, True)
    caption(draw, 25, 75, f"{case['run']}   /   seed {episode['seed']}   /   {case['steps']:,} PPO steps", 20, MUTED)
    outcome = "Completed" if episode["route_completed"] else "Terminated" if episode["violations"] else (
        "Timed out" if case["stage"] == "S7" else "Finished timed exercise")
    caption(draw, 1257, 74, outcome, 21, ALERT if episode["violations"] else FLOWN, True, "rm")
    if episode["violations"]:
        caption(draw, 1256, 665, ", ".join(episode["violations"]), 18, ALERT, anchor="rm")
    elif track.get("plan"):
        lat, lon = track["plan"]["origin"]
        caption(draw, 1256, 665, f"Origin {lat:+.4f}, {lon:+.4f}", 18, MUTED, anchor="rm")
    caption(draw, 26, 681, f"{playback:g}x replay speed   /   recorded attitude interpolated", 16, MUTED)
    hud_box = px(990, 110, 1258, 609)
    aircraft_mesh = uav_rev7_mesh(True) if case.get("aircraft")=="rev8" else uav_rev7_mesh() if case.get("aircraft") == "uav_rev7" else MESH
    hud_background = bg.crop(hud_box)
    hud_labels = ImageDraw.Draw(hud_background)
    titles = ("Simulated time", "Bank", "Pitch", "Heading", "Altitude MSL",
              "Indicated airspeed", "Cross-track")
    for j, title in enumerate(titles):
        caption(hud_labels, 14, 19 + j * 67, title, 17, MUTED)

    frame_count = max(2, math.ceil(times[-1] / playback * FPS) + FPS)
    clock = np.minimum(times[-1], np.arange(frame_count) * playback / FPS)
    interpolate = lambda fields: np.column_stack([np.interp(clock, times, channel) for channel in fields.T])
    interpolated = interpolate(position)
    angles = interpolate(attitudes)
    origin = track.get("plan", {}).get("origin") or track.get("origin")
    if origin is not None:
        geographic_frame = Frame(*origin)
        grid_rotation = np.interp(clock, times,
            [geographic_frame.north_angle(complex(north, east)) for north, east, _ in position])
    else:
        grid_rotation = np.zeros(frame_count)
    trace = project(interpolated)
    speed = np.interp(clock, times, airspeed)
    ct = np.interp(clock, times, cross_track)
    tmp = path.with_suffix(".part.mp4")
    encoders = (["-c:v", "h264_nvenc", "-preset", "p3", "-rc", "constqp", "-qp", "22"],
                ["-c:v", "libx264", "-preset", "veryfast", "-threads", "4", "-crf", "19"])
    for encoding in encoders:
        background = bg.copy()
        trace_paint = ImageDraw.Draw(background)
        args = [FF, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                "-framerate", str(FPS), "-i", "pipe:0", "-an", *encoding,
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                final_index = int(np.searchsorted(clock, times[-1]))
                for i, (roll, pitch, yaw) in enumerate(angles[:final_index + 1]):
                    if i:
                        trace_paint.line([tuple(trace[i-1]), tuple(trace[i])], FLOWN, round(3 * pixel_scale))
                    frame = background.copy()
                    live = ImageDraw.Draw(frame)
                    transform = body_to_ned(roll, pitch, yaw + grid_rotation[i])
                    polygons = []
                    for vertices, color in aircraft_mesh:
                        ned = vertices @ transform.T
                        pixels = ned @ screen.T * (7.5 * pixel_scale) + trace[i]
                        polygons.append((float((ned @ depth).mean()), pixels, color))
                    for _, pixels, color in sorted(polygons, key=lambda polygon: polygon[0]):
                        live.polygon(tuple(map(tuple, pixels)), fill=color, outline="#294357")
                    bank, pitch_deg, yaw_deg = np.rad2deg([roll, pitch, yaw])
                    if i % 3 == 0 or i == final_index:
                        hud = hud_background.copy()
                        hud_draw = ImageDraw.Draw(hud)
                        values = (
                            f"{int(clock[i])//60:02}:{clock[i]%60:04.1f}",
                            f"{bank:+.1f} deg", f"{pitch_deg:+.1f} deg", f"{yaw_deg%360:05.1f} deg",
                            f"{interpolated[i,2]:.1f} m", f"{speed[i]:.1f} m/s",
                            f"{ct[i]:+.1f} m" if route is not None else "—",
                        )
                        for j, value in enumerate(values):
                            color = ALERT if j == 1 and abs(bank) >= 60 else INK
                            caption(hud_draw, 14, 44 + j * 67, value, 26, color, True)
                    frame.paste(hud, hud_box[:2])
                    encoded_frame = frame.tobytes()
                    process.stdin.write(encoded_frame)
                for _ in range(frame_count - final_index - 1):
                    process.stdin.write(encoded_frame)
                process.stdin.close()
            except BrokenPipeError:
                pass
            error = process.stderr.read().decode(errors="replace")
            if process.wait() == 0:
                verify(tmp, frame_count)
                tmp.replace(path)
                return frame_count
            print(f"{path.name} encoder retry: {error.strip()}", flush=True)
    raise RuntimeError(f"Could not encode {path}")


def join(clips, out, frame_count):
    playlist = out.with_suffix(".concat.txt")
    playlist.write_text("".join(f"file '{path.name}'\n" for path in clips), encoding="utf-8")
    tmp = out.with_suffix(".part.mp4")
    run(["-f", "concat", "-safe", "1", "-i", playlist.name, "-c", "copy",
         "-movflags", "+faststart", tmp.name], cwd=out.parent)
    verify(tmp, frame_count)
    tmp.replace(out)
    playlist.unlink()
