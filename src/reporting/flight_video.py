"""Render recorded PPO flights. Static chart layers + time-coded vector overlays."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FF = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 30
BG, PANEL, GRID = "#071322", "#102338", "#243D53"
INK, SUB, AQUA, GOLD, RED = "#F5FAFF", "#B5CCE0", "#42E8DA", "#FFCE64", "#FF8279"
TITLES = {"S1": "Attitude control", "S2a": "Straight flight in calm air",
          "S2b": "Straight flight in wind", "S3": "Level flight",
          "S4": "Changing flight targets", "S5": "Coordinated turns",
          "S6": "Geometric paths", "S7": "Waypoint navigation"}
NAMES = {"curriculum_progression": "Curriculum", "fixed_route_learning": "Same route",
         "final_missions": "Final missions", "all_checkpoints": "All checkpoints"}


@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    except OSError:
        from matplotlib import get_data_path
        return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" /
            ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def label(d, x, y, s, size=26, color=INK, bold=False, anchor="lm"):
    d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)


def coords(x, y):
    return list(zip(np.rint(x).astype(int).tolist(), np.rint(y).astype(int).tolist()))


def stamp(seconds):
    whole = int(seconds + 1e-6)
    return f"{whole//60:02d}:{whole%60:02d}"


def reference(root, stage, seed, points, cache):
    """Regenerate static geometry only. S4 targets pivot with the aircraft."""
    prefix = stage.split("_")[0]
    if prefix in ("S1", "S4"):
        return None
    key = root, stage, seed
    if key not in cache:
        from src.envs import FixedWingEnv
        cfg = json.loads((root / "config.json").read_text())
        env = FixedWingEnv(**{k+"_path": str(root/"frozen_configs"/Path(cfg[k]).name)
            for k in ("aircraft_config", "sensor_config", "stages_config", "reward_config")})
        try:
            _, info = env.reset(seed=seed, options={"stage_id": stage})
            task = env._tasks
            if prefix == "S7":
                route = env._mission.points[:, :2].copy()
            elif prefix == "S6":
                route = np.array([(p.north_m, p.east_m) for p in task._curve_pts])
                if task._curve_closed:
                    route = np.vstack((route, route[0]))
            elif prefix == "S5":
                angle = np.linspace(0, math.tau, 361)
                route = task._orbit_center + task._orbit_radius_m * np.stack(
                    (np.cos(angle), np.sin(angle)), axis=1)
            else:
                chi = info["ref"].track_ref_rad
                route = (np.array(task._line_origin), np.array([math.cos(chi), math.sin(chi)]))
            cache[key] = route
        finally:
            env.close()
    route = cache[key]
    if isinstance(route, tuple):
        origin, vec = route
        along = (points[:, 1:3] - origin) @ vec
        route = origin + np.outer([min(0., along.min()), along.max()+50], vec)
    # Verify nearest line distances at sample locations before displaying a route.
    a = route[:-1]
    v = route[1:] - a
    denom = np.maximum(1e-9, np.sum(v*v, axis=1))
    errors = []
    for p in points[::max(1, len(points)//24)]:
        w = p[1:3] - a
        u = np.clip(np.sum(w*v, axis=1)/denom, 0, 1)
        dist = np.linalg.norm(w - u[:, None]*v, axis=1).min()
        errors.append(abs(dist-abs(p[6])))
    return route if np.median(errors) < 3 else None


def flight(data, seed, steps, stage, root, cache, route=None):
    ep = next(e for e in data["metrics"]["episodes"] if e["seed"] == seed)
    traj = next(t for t in data["trajectories"] if t["seed"] == seed)
    points = np.array([[row[k] for k in ("t", "n", "e", "alt_m", "roll_deg", "ias_mps", "ct_m", "yaw_deg")]
                       for row in traj["points"]], dtype=float)
    if len(points) == 0 or not np.isfinite(points).all():
        raise ValueError(f"Invalid trajectory at {steps}, seed {seed}")
    points[:, 7] = np.unwrap(np.deg2rad(points[:, 7]))
    extra = {"origin": traj["origin"]} if "origin" in traj else {}
    if traj.get("plan"):
        from src.envs.coordinates import Route
        mission=Route(traj["plan"])
        route=mission.points[:,:2]
        extra.update(plan=traj["plan"], nav=[p["nav"] for p in traj["points"]],
                     origin=traj["plan"]["origin"])
    elif route is None:
        route = reference(root, stage, seed, points, cache)
    return dict(stage=stage.split("_")[0], steps=steps, ep=ep, p=points, route=route,**extra)


def collect(roots, out, fixed):
    cache, history, all_clips, final, same = {}, [], [], [], []
    paths = sorted((f for root in roots for f in root.glob("segment_*/validation_*.json.gz")),
                   key=lambda f: int(f.name.split("_")[1].split(".")[0]))
    def get(path, seed):
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        m = data["metrics"]
        if seed not in {e["seed"] for e in m["episodes"]}:
            seed = m["episodes"][0]["seed"]
        steps = int(path.name.split("_")[1].split(".")[0])
        return flight(data, seed, steps, m["stage_id"], path.parents[1], cache), m

    for path in paths:
        c, m = get(path, 1001)
        history.append((c["steps"], m["survival_rate"]*100))
        c["index"] = len(all_clips)
        all_clips.append(c)
    if not all_clips:
        raise ValueError("No recorded evaluations")
    # First, middle and last per stage. Include the troublesome figure eight and hold.
    highlights = []
    for stage,geo in dict.fromkeys((c["stage"],"plan" in c) for c in all_clips):
        group = [c for c in all_clips if c["stage"] == stage and ("plan" in c)==geo]
        for i in np.linspace(0, len(group)-1, min(3, len(group)), dtype=int):
            c = group[i]
            if stage in ("S6", "S7"):
                j = c["index"]
                c, _ = get(paths[j], 1007)
                c["index"] = j
            highlights.append(c)
    if all_clips[-1]["stage"] == "S7":
        selected=out/"selected_validation.txt"
        index=len(paths)-1
        if selected.exists():
            index=[p.resolve() for p in paths].index(Path(selected.read_text().strip()).resolve())
            _,m=get(paths[index],1001)
        for e in m["episodes"]:
            c, _ = get(paths[index], e["seed"])
            c["index"] = index
            final.append(c)
    if fixed:
        for item in json.loads((out/"fixed_route_replays.json").read_text()):
            d = dict(metrics=item["metrics"], trajectories=[item["trajectory"]])
            same.append(flight(d, item["trajectory"]["seed"], item["total_steps"], "S7", None,
                               cache, np.array(item["route"])[:, :2]))
        bounds = np.vstack([same[0]["route"]] + [c["p"][:, 1:3] for c in same])
        for i, c in enumerate(same):
            c.update(index=i, bounds=bounds)
    for group in (same,highlights,all_clips):
        durations={}
        for c in group:
            key=(c["stage"],c["ep"]["seed"],"plan" in c)
            durations[key]=max(durations.get(key,0),c["p"][-1,0])
        for c in group:
            key=(c["stage"],c["ep"]["seed"],"plan" in c)
            c["clock_s"]=durations[key]
    return dict(curriculum_progression=highlights, fixed_route_learning=same,
                final_missions=final, all_checkpoints=all_clips), np.array(history)


def background(c, name, number, count, history, seconds):
    im = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(im)
    p, ep, ref = c["p"], c["ep"], c["route"]
    t, n, e, alt, bank, ias, ct, yaw = p.T
    title = TITLES[c["stage"]]
    if ep.get("mission_family"):
        title = ep["mission_family"].title() + "  /  " + title
    elif ep.get("path_shape") not in (None, "none"):
        title += "  /  " + ep["path_shape"].replace("_", " ").title()
    version = ("    /    "+("REVISED PATH" if ep.get("s6_tangent_aligned") else "ORIGINAL PATH")) if c["stage"]=="S6" else ""
    label(d, 52, 42, f"{NAMES[name].upper()}    /    {number:02d} OF {count:02d}    /    SEED {ep['seed']}"+version, 25, AQUA, True)
    label(d, 50, 104, c["stage"] + "    " + title, 48, INK, True)
    label(d, 1868, 42, "PPO   /   TRAINING STEPS", 24, SUB, True, "rm")
    label(d, 1868, 103, f"{c['steps']:,}", 52, INK, True, "rm")
    d.rounded_rectangle((46, 160, 1150, 887), 24, fill=PANEL)
    label(d, 78, 206, "GROUND TRACK", 24, SUB, True)
    if "origin" in c:
        lat,lon=c["origin"]
        label(d,320,206,f"{lat:+.4f}°  {lon:+.4f}°",21,SUB)
    label(d, 1098, 206, "N ↑", 28, INK, True, "rm")
    bounds = c.get("bounds", np.vstack((p[:, 1:3], ref)) if ref is not None else p[:, 1:3])
    cn, ce = (bounds.min(axis=0)+bounds.max(axis=0))/2
    scale = min(960/max(1, np.ptp(bounds[:, 1])), 492/max(1, np.ptp(bounds[:, 0])))
    def xy(north, east):
        return 598+(east-ce)*scale, 527-(north-cn)*scale
    step = 10**math.floor(math.log10(158/scale))
    step *= max(x for x in (1, 2, 5) if x*step*scale <= 158)
    for x in np.arange(598, 1120, step*scale):
        for xx in {x,1196-x}:
            d.line((xx,249,xx,805), GRID, 2)
    for y in np.arange(527, 805, step*scale):
        for yy in {y,1054-y}:
            d.line((78,yy,1118,yy), GRID, 2)
    x,y = xy(n,e)
    d.line(coords(x,y), "#658DA1", 6, joint="curve")
    if ref is not None:
        path = np.array(xy(*ref.T)).T
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        for offset in np.arange(0, arc[-1], 26):
            dash = [np.interp([offset, offset+15], arc, q) for q in path.T]
            d.line(coords(*dash), GOLD, 14)
        label(d, 313, 845, "– –  Target", 25, GOLD, True)
    if "plan" in c:
        from src.envs.coordinates import Frame
        frame=Frame(*c["plan"]["origin"])
        marks=[]
        for command in c["plan"]["commands"]:
            anchors=[]
            for key in ("to","center","second_center"):
                if key in command:
                    point,_=frame.point(command[key])
                    a,b=xy(point.real,point.imag)
                    if 64<a<1130 and 254<b<798:
                        anchors.append((a,b))
                        d.ellipse((a-6,b-6,a+6,b+6),fill=GOLD,outline=INK,width=2)
                        if key!="to":
                            label(d,a+12 if a<970 else a-12,b,f"R {command['radius_m']:.0f} m",19,INK,True,
                                  "lm" if a<970 else "rm")
            marks.append(anchors)
        c["marks"]=marks
    d.line((78,845,121,845), AQUA, 7)
    label(d, 134, 845, "Flown", 25, INK, True)
    d.line((1098-step*scale,845,1098,845), INK, 4)
    label(d, 1080-step*scale,845, f"{step/1000:g} km" if step>=1000 else f"{step:g} m", 23, SUB, False, "rm")
    label(d, 561, 845, f"{c.get('clock_s',t[-1])/seconds:.1f}× replay", 24, SUB)
    # Three aligned flight profiles with a shared moving cursor.
    charts = []
    for k,(desc,v,color,unit) in enumerate((("Altitude",alt,AQUA,"m"),("Bank",bank,GOLD,"°"),
                                             ("Cross-track error",abs(ct),"#ABB9FF","m"))):
        top = 160 + k*192
        d.rounded_rectangle((1176,top,1874,top+177), 20, fill=PANEL)
        label(d,1203,top+36,desc,28,INK,True)
        if k == 0:
            lo, hi = math.floor((min(v)-1)/5)*5, math.ceil((max(v)+1)/5)*5
        elif k == 1:
            hi = max(65,math.ceil(max(abs(v))))
            lo = -hi
        else:
            lo, hi = 0, max(10,math.ceil(max(v)/10)*10)
        yy = top+151-(v-lo)*84/(hi-lo)
        xx = 1304+t/t[-1]*537
        for y0,val in [(top+67,hi),(top+151,lo)]:
            d.line((1304,y0,1841,y0),GRID,2)
            label(d,1284,y0,f"{val:,}",21,SUB,False,"rm")
        if k == 1:
            for limit in (-60,60):
                line_y=top+151-(limit-lo)*84/(hi-lo)
                for a in range(1304,1839,19):
                    d.line((a,line_y,a+10,line_y), RED, 2)
        d.line(coords(xx,yy),color,5,joint="curve")
        charts.append((yy,top,unit,color))
    d.rounded_rectangle((1176,736,1874,887),20,fill=PANEL)
    airspeed = f"IAS  /  target {c['nav'][0]['ias_ref_mps']:.2f}" if "plan" in c else "Airspeed"
    label(d,1203,773,airspeed,26,SUB,True)
    label(d,1538,773,"Flight time",26,SUB,True)
    d.line((1512,765,1512,859),GRID,2)
    d.rounded_rectangle((46,912,1874,1041),22,fill=PANEL)
    idx = c["index"]
    hx = 492 + 850*(history[:,0]-history[0,0])/max(1,np.ptp(history[:,0]))
    hy = 1011 - (history[:,1]-min(0,history[:,1].min()))*68/max(1,history[:,1].max())
    name0 = "Replay RMS error" if name=="fixed_route_learning" else "Validation survival"
    label(d,78,952,name0,24,SUB,True)
    label(d,78,997,f"{history[idx,1]:.1f} m" if name=="fixed_route_learning" else f"{history[idx,1]:.0f}%",34,INK,True)
    for h in (943,1011):
        d.line((492,h,1342,h),GRID,2)
    if len(hx)>1:
        d.line(coords(hx,hy),"#537189",4)
    if idx:
        d.line(coords(hx[:idx+1],hy[:idx+1]),AQUA,5)
    a,b = hx[idx],hy[idx]
    d.ellipse((a-9,b-9,a+9,b+9),fill=INK)
    label(d,1829,951,"FLIGHT OUTCOME",22,SUB,True,"rm")
    result = "Completed" if ep["route_completed"] else "Timed out" if c["stage"]=="S7" else "Survived"
    if ep["violations"]:
        result = "Limit • " + ep["violations"][0].removeprefix("max_").replace("_"," ")
    label(d,1829,998,result,31, RED if ep["violations"] else AQUA if result!="Timed out" else GOLD,True,"rm")
    return im,x,y,charts


HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Live,Segoe UI,42,&H00FFFFFF,&H00FFFFFF,&H00152310,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def clock(frame):
    # Put boundaries between frames, avoiding rounding gaps in libass.
    tick = max(0,round((frame-.5)*100/FPS))
    return f"0:{tick//6000:02d}:{tick//100%60:02d}.{tick%100:02d}"


def color(rgb):
    return "&H"+rgb[5:7]+rgb[3:5]+rgb[1:3]+"&"


def overlay(path, c, frames, x, y, charts):
    """Rasterize only moving elements in FFmpeg. Each overlay has frame-accurate timing."""
    t, _, _, alt, bank, ias, ct, yaw = c["p"].T
    values = (alt,bank,abs(ct))
    plane = np.array([(0,-35),(5,-26),(6,-9),(36,5),(36,12),(6,7),(4,23),
                      (14,30),(14,35),(0,32),(-14,35),(-14,30),(-4,23),
                      (-6,7),(-36,12),(-36,5),(-6,-9),(-5,-26)])
    with path.open("w",encoding="utf-8") as f:
        f.write(HEADER)
        def event(first,last,tags,body,layer=1):
            f.write(f"Dialogue: {layer},{clock(first)},{clock(last)},Live,,0,0,0,,{{{tags}}}{body}\n")
        def poly(first,last,verts,tint,layer=1,outline=0):
            pts = [f"{round(a)} {round(b)}" for a,b in verts]
            event(first,last,rf"\an7\pos(0,0)\p1\1c{color(tint)}\bord{outline}\3c{color(BG)}",
                  "m "+pts[0]+" l "+" ".join(pts[1:]),layer)
        def readout(first,last,x,y,s,tint,size=42,anchor=6):
            event(first,last,rf"\an{anchor}\pos({x},{y})\fs{size}\1c{color(tint)}",s)
        times = np.minimum(t[-1],np.linspace(0,c.get("clock_s",t[-1]),frames))
        stop=int(np.searchsorted(times,t[-1]))
        if c["ep"]["violations"]:
            readout(stop,frames,594,775,f"LIMIT   /   {t[-1]:.2f} s",RED,38,5)
        xs, ys, heading = (np.interp(times,t,v) for v in (x,y,yaw))
        # Emit the full trace in short groups and only animate the leading edge.
        cuts = np.unique(np.r_[times,t])
        px,py = np.interp(cuts,t,x),np.interp(cuts,t,y)
        dx,dy = np.diff(px),np.diff(py)
        mag = np.maximum(.001,np.hypot(dx,dy))
        vx,vy = dx/mag,dy/mag
        segs=[]
        for i in range(len(dx)):
            if mag[i]<.001:
                segs.append("")
                continue
            a,b = px[i]-vx[i],py[i]-vy[i]
            u,v = px[i+1]+vx[i],py[i+1]+vy[i]
            m,n = -vy[i]*4,vx[i]*4
            segs.append(f"m {a+m:.0f} {b+n:.0f} l {u+m:.0f} {v+n:.0f} {u-m:.0f} {v-n:.0f} {a-m:.0f} {b-n:.0f} ")
        starts = np.searchsorted(cuts,times)
        for start in range(0,frames-1,FPS):
            stop = min(start+FPS,frames-1)
            for j in range(start+1,stop+1):
                body = "".join(segs[starts[j-1]:starts[j]])
                if body and j<stop:
                    event(j,stop,rf"\an7\pos(0,0)\p1\1c{color(AQUA)}",body,0)
            body = "".join(segs[starts[start]:starts[stop]])
            if body:
                event(stop,frames,rf"\an7\pos(0,0)\p1\1c{color(AQUA)}",body,0)
        for i,sec in enumerate(times):
            cs,sn = math.cos(heading[i]),math.sin(heading[i])
            verts = plane @ [[cs,sn],[-sn,cs]] + [xs[i],ys[i]]
            poly(i,i+1,verts,INK,3,3)
            x0 = 1304+537*sec/t[-1]
            for k,(yy,top,unit,tint) in enumerate(charts):
                y0 = np.interp(sec,t,yy)
                poly(i,i+1,[(x0-1,top+59),(x0+2,top+59),(x0+2,top+159),(x0-1,top+159)],INK)
                poly(i,i+1,[(x0+9*math.cos(q),y0+9*math.sin(q)) for q in np.arange(0,6.28,.52)],INK,2,2)
                if i%3 == 0 or i==frames-1:
                    val=np.interp(sec,t,values[k])
                    txt = "Off" if k==2 and c["stage"]=="S1" else f"{val:.1f} {unit}"
                    readout(i,min(frames-1,i+3) if i<frames-1 else frames,1841,top+35,txt,tint)
            if i%3 == 0 or i==frames-1:
                end = min(frames-1,i+3) if i<frames-1 else frames
                readout(i,end,1203,834,f"{np.interp(sec,t,ias):.1f} m/s",INK,49,4)
                readout(i,end,1538,834,f"{stamp(sec)} / {stamp(t[-1])}",INK,43,4)
                if "plan" in c:
                    j=max(0,int(np.searchsorted(t,sec,side="right"))-1)
                    nav=c["nav"][j]
                    k=nav["command"]
                    kind=c["plan"]["commands"][k]["type"]
                    readout(i,end,1004,206,f"{kind} {k+1}  /  {nav['remaining_m']/1000:.2f} km left",GOLD,29)
                    for a,b in c["marks"][k]:
                        poly(i,end,[(a-11,b),(a,b-11),(a+11,b),(a,b+11)],GOLD,2,2)


def run(args, cwd=None):
    p = subprocess.run([FF,"-hide_banner","-nostdin","-loglevel","error","-y",*args],
                       cwd=cwd,capture_output=True,text=True,errors="replace")
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    return p.stdout


def verify(path, frames):
    result = run(["-xerror","-i",str(path),"-progress","pipe:1","-nostats","-f","null","-"])
    actual = int(result.rsplit("frame=",1)[1].splitlines()[0])
    if actual != frames:
        raise ValueError(f"{path} has {actual} frames, expected {frames}")
    with path.open("rb") as f:
        header = f.read(1024*1024)
    if b"moov" not in header or b"avc1" not in header:
        raise ValueError(f"Missing H.264 index at start of {path}")


def encode(folder, c, name, number, count, history, gpu, frames):
    dest = folder/f"{number:04d}.mp4"
    if dest.exists():
        return dest
    im,x,y,charts = background(c,name,number,count,history,frames/FPS)
    png = dest.with_suffix(".png")
    ass = dest.with_suffix(".ass")
    im.save(png,compress_level=1)
    overlay(ass,c,frames,x,y,charts)
    tmp = dest.with_suffix(".part.mp4")
    inputs = ["-framerate",str(FPS),"-i",png.name,"-vf",
              f"format=yuv420p,loop=loop=-1:size=1:start=0,setpts=N/({FPS}*TB),ass={ass.name}",
              "-frames:v",str(frames),"-r",str(FPS),"-an"]
    outputs = ["-g","60","-bf","0","-pix_fmt","yuv420p","-movflags","+faststart",tmp.name]
    if gpu:
        try:
            run(inputs+["-c:v","h264_nvenc","-preset","p3","-rc","constqp","-qp","17"]+outputs,folder)
        except RuntimeError as err:
            print("Hardware encoder unavailable",err,flush=True)
            gpu = False
    if not gpu:
        run(inputs+["-c:v","libx264","-threads","3","-preset","veryfast","-crf","16"]+outputs,folder)
    tmp.replace(dest)
    ass.unlink()
    png.unlink()
    return dest


def render(roots, out, fixed=True, only=None, workers=2):
    groups, history = collect(roots,out,fixed)
    gpu = True
    try:
        run(["-f","lavfi","-i","color=s=1920x1080:r=30","-frames:v","3","-c:v","h264_nvenc","-f","null","-"])
    except RuntimeError:
        gpu = False
    print("Encoder", "NVENC" if gpu else "x264",flush=True)
    for name,clips in groups.items():
        if not clips or (only and name not in only):
            continue
        h = history if name!="fixed_route_learning" else np.array([(c["steps"],c["ep"]["ct_rms_m"]) for c in clips])
        digest = hashlib.sha256(Path(__file__).read_bytes()+h.tobytes())
        sizes = []
        for c in clips:
            sizes.append(max(2,round(c["p"][-1,0]*FPS/5)) if name=="final_missions" else
                         FPS*(5 if name=="all_checkpoints" else 10))
            digest.update(c["p"].tobytes()+json.dumps(c["ep"],sort_keys=True).encode())
            digest.update(json.dumps([c.get("origin"),c.get("plan"),c.get("nav"),c.get("clock_s")]).encode())
            if c["route"] is not None:
                digest.update(c["route"].tobytes())
        folder = out/".video_cache"/name/digest.hexdigest()[:16]
        folder.mkdir(parents=True,exist_ok=True)
        def job(i):
            return encode(folder,clips[i],name,i+1,len(clips),h,gpu,sizes[i])
        print(name,len(clips),"clips",sum(sizes),"frames",folder,flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i,path in enumerate(pool.map(job,range(len(clips)))):
                if i%10==0 or i+1==len(clips):
                    print(name,i+1,"of",len(clips),flush=True)
        playlist = folder/"clips.txt"
        playlist.write_text("".join(f"file '{i+1:04d}.mp4'\n" for i in range(len(clips))))
        tmp = folder/"joined.mp4"
        run(["-f","concat","-safe","1","-i",playlist.name,"-c","copy","-movflags","+faststart",tmp.name],folder)
        verify(tmp,sum(sizes))
        dest = out/(name+".mp4")
        run(["-ss",str((sum(sizes)-sizes[-1]*.23)/FPS),"-i",str(tmp),"-frames:v","1","-update","1",str(dest.with_suffix(".png"))])
        tmp.replace(dest)
        with dest.with_suffix(".csv").open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["start_s","frames","stage","steps","seed","target_shown","outcome","route_family"])
            for i,c in enumerate(clips):
                ep = c["ep"]
                writer.writerow([sum(sizes[:i])/FPS,sizes[i],c["stage"],c["steps"],ep["seed"],c["route"] is not None,
                    ",".join(ep["violations"]) or ("completed" if ep["route_completed"] else "timeout" if c["stage"]=="S7" else "survived"),
                    ep.get("mission_family") or ep.get("path_shape") or ""])
        print("Verified",dest,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--roots",type=Path,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--only",choices=NAMES,nargs="+")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    render(args.roots,args.out,only=args.only,workers=args.workers)
