"""Geographic flight plans compiled to ordered analytic legs in a local NE frame."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
import numpy as np

CRUISE = 43.7278
G = 9.80665
TAU = math.tau
A = 6378137.
B = A*(1-1/298.257223563)
E2 = 1-(B/A)**2
FAMILIES = ("transit", "slalom", "survey", "orbit", "hold", "figure8", "spiral", "mixed")


def wrap(a):
    return (a+math.pi) % TAU - math.pi


class Frame:
    """WGS84 ellipsoid, orthographic tangent plane. MSL height is a separate channel."""
    def __init__(self, lat, lon):
        if not -89 <= lat <= 89 or not -180 <= lon <= 180:
            raise ValueError("Invalid flight origin")
        self.lat, self.lon = math.radians(lat), math.radians(lon)
        self.c, self.s = math.cos(self.lat), math.sin(self.lat)
        r = A/math.sqrt(1-E2*self.s**2)
        self.x, self.z = r*self.c, r*(1-E2)*self.s

    def project(self, lat, lon):
        s, c = math.sin(lat), math.cos(lat)
        r = A/math.sqrt(1-E2*s*s)
        dl = lon-self.lon
        return (self.c*(r*(1-E2)*s-self.z)-self.s*(r*c*math.cos(dl)-self.x),
                r*c*math.sin(dl))

    def point(self, geo):
        lat, lon, h = map(float, geo)
        if not -90<=lat<=90 or not -180<=lon<=180 or not 150<=h<=500:
            raise ValueError("Expected latitude, longitude, altitude MSL (150–500 m)")
        phi, lam = math.radians(lat), math.radians(lon)
        n,e = self.project(phi, lam)
        if math.hypot(n,e)>100000 or self.s*math.sin(phi)+self.c*math.cos(phi)*math.cos(lam-self.lon)<0:
            raise ValueError("Point outside 100 km navigation frame")
        return complex(n,e), h

    def geo(self, p, h):
        # Intersect the line parallel to the origin normal with the ellipsoid.
        x,y,z = self.x-self.s*p.real, p.imag, self.z+self.c*p.real
        a = (self.c/A)**2 + (self.s/B)**2
        b = x*self.c/A**2 + z*self.s/B**2
        c = (x*x+y*y)/A**2+(z/B)**2-1
        u = -c/(b+math.sqrt(b*b-a*c))
        x,z = x+self.c*u,z+self.s*u
        return [math.degrees(math.atan2(z, (1-E2)*math.hypot(x,y))),
                math.degrees(wrap(self.lon+math.atan2(y,x))), float(h)]

    def north_angle(self, position):
        """Angle of local true north in the route's north/east plane."""
        latitude, longitude, _ = self.geo(position, 0.0)
        phi, delta_lon = math.radians(latitude), math.radians(longitude) - self.lon
        north = self.s * math.sin(phi) * math.cos(delta_lon) + self.c * math.cos(phi)
        east = -math.sin(phi) * math.sin(delta_lon)
        return math.atan2(east, north)


def unit(chi):
    return complex(math.cos(chi), math.sin(chi))


def angle(p):
    return math.atan2(p.imag, p.real)


@dataclass(frozen=True)
class Leg:
    p: complex
    h: float
    chi: float
    length: float
    k: float
    slope: float
    command: int

    def at(self, d):
        turn = self.k*d
        p = self.p + unit(self.chi+turn/2)*(2*math.sin(turn/2)/self.k if self.k else d)
        return p, self.h+self.slope*d, self.chi+turn

    def project(self, p, near):
        v = (p-self.p)*unit(-self.chi)
        if not self.k:
            return v.real
        # Use the revolution nearest the current cursor, including repeated laps.
        phase = math.atan2(self.k*v.real, 1-self.k*v.imag)
        return near + wrap(phase-self.k*near)/self.k


class Route:
    def __init__(self, spec, speed=58., bank=35, cruise=CRUISE, *, agile=False):
        self.agile=agile
        if (spec["version"]!=3 or spec.get("type","SEQUENCE")!="SEQUENCE"
                or not 0<bank<=40 or not 0<cruise<=speed<=100):
            raise ValueError("Invalid mission version or design envelope")
        self.spec, self.family = spec, spec.get("family","custom")
        self.frame = Frame(*spec["origin"])
        self.design_speed_mps = speed
        self.min_r = speed**2/(G*math.tan(math.radians(bank)))
        self.p,self.h = self.frame.point(spec["start"])
        self.legs, self.starts, self.required = [], [], []
        self.length_m = 0.
        self.chi = None
        self.radius = 12. if cruise < 20 else 95.
        commands = spec["commands"]
        if not 1 <= len(commands) <= 256:
            raise ValueError("Expected 1–256 ordered commands")
        for i,cmd in enumerate(commands):
            self.index = i
            kind = cmd["type"]
            self.radius = float(cmd.get("accept_m",12 if cruise < 20 else 95))
            if not 1 <= self.radius <= 300:
                raise ValueError("Invalid acceptance radius")
            if kind in ("LINE","WAYPOINT"):
                target,h = self.frame.point(cmd["to"])
                following = commands[i+1] if i+1 < len(commands) else {}
                if following.get("type") in ("LINE","WAYPOINT"):
                    q,_ = self.frame.point(following["to"])
                    self.corner(target,h,q,cmd.get("fly_over",False))
                else:
                    self.line(target,h)
                    if cmd.get("fly_over"):
                        self.required.append((self.length_m,target,h,self.radius))
            elif kind in ("ORBIT","SPIRAL","FIGURE8","HOLD"):
                center,center_h = self.frame.point(cmd["center"])
                if abs(center_h-self.h)>.01:
                    raise ValueError("Center altitude must match the orbit entry altitude")
                direction = {"CW":1,"CCW":-1}[cmd["direction"]]
                r = float(cmd["radius_m"])
                if abs(abs(self.p-center)-r)>.1:
                    raise ValueError("Orbit entry must be on the specified circle")
                chi = angle((center-self.p)/complex(0,direction))
                laps = cmd.get("laps",1)
                if not isinstance(laps,int) or not 1<=laps<=32:
                    raise ValueError("Expected 1–32 laps")
                if kind=="FIGURE8":
                    other,other_h = self.frame.point(cmd["second_center"])
                    if abs(other_h-self.h)>.01 or abs(other+center-2*self.p)>.1:
                        raise ValueError("Figure eight centers must straddle the crossover")
                    for _ in range(laps):
                        self.arc(chi,direction*TAU,r,self.h)
                        self.arc(chi,-direction*TAU,r,self.h)
                elif kind=="HOLD" and cmd.get("straight_m",0):
                    for _ in range(laps):
                        for _ in range(2):
                            self.arc(chi,direction*math.pi,r,self.h)
                            chi = self.chi
                            self.add(chi,float(cmd["straight_m"]),0,self.h)
                else:
                    end_h = float(cmd["end_alt_m"]) if kind=="SPIRAL" else self.h
                    self.arc(chi,direction*TAU*laps,r,end_h)
                if cmd.get("exit_tangent") and i+1 < len(commands):
                    # Continue around the last circle until tangent to the outbound fix.
                    following=commands[i+1]
                    if following["type"] not in ("LINE","WAYPOINT","SURVEY"):
                        raise ValueError("An orbit exit requires an outbound fix")
                    target,_=self.frame.point(following["to"])
                    if kind=="FIGURE8":
                        direction=-direction
                    center=self.p+direction*1j*r*unit(self.chi)
                    if abs(target-center)<=r:
                        raise ValueError("Outbound fix must be outside the exit circle")
                    tangent=angle(target-center)+direction*math.asin(r/abs(target-center))
                    sweep=(direction*(tangent-self.chi))%TAU
                    if min(sweep,TAU-sweep)>1e-5:
                        self.arc(self.chi,direction*sweep,r,self.h)
            elif kind=="SURVEY":
                end,h = self.frame.point(cmd["to"])
                length = abs(end-self.p)
                chi = angle(end-self.p)
                direction = {"right":1,"left":-1}[cmd["side"]]
                passes = cmd["passes"]
                if not isinstance(passes,int) or not 2<=passes<=64 or abs(h-self.h)>.01:
                    raise ValueError("Survey requires 2–64 level passes")
                for j in range(passes):
                    self.add(chi,length,0,h)
                    if j+1<passes:
                        self.arc(chi,direction*math.pi,float(cmd["spacing_m"])/2,h)
                        chi,direction = self.chi,-direction
            else:
                raise ValueError(f"Unknown coordinate command {kind}")
        if self.length_m<2*self.radius:
            raise ValueError("Route too short for acceptance radius")
        self.duration_s = self.length_m/cruise*(1.30 if cruise < 20 else 1.25)
        self.end = self.p,self.h
        if "vertical_profile" in spec:
            # Altitude knots by along-track fraction. Split arcs analytically.
            knots=spec["vertical_profile"]
            if (len(knots)<2 or knots[0]!=[0,self.legs[0].h] or knots[-1][0]!=1 or
                any(not 150<=h<=500 for _,h in knots) or
                any(b[0]<=a[0] for a,b in zip(knots,knots[1:]))):
                raise ValueError("Invalid altitude profile")
            distances=[x*self.length_m for x,_ in knots]
            heights=[h for _,h in knots]
            def height(s):
                return float(np.interp(s,distances,heights))
            legs,starts=[],[]
            for leg,s in zip(self.legs,self.starts):
                edges=[s]+[x for x in distances if s+1e-7<x<s+leg.length-1e-7]+[s+leg.length]
                for lo,hi in zip(edges,edges[1:]):
                    p,_,chi=leg.at(lo-s)
                    slope=(height(hi)-height(lo))/(hi-lo)
                    if not self.valid_grade(slope, speed):
                        raise ValueError("Profile exceeds vertical limit")
                    starts.append(lo)
                    legs.append(Leg(p,height(lo),chi,hi-lo,leg.k,slope,leg.command))
            self.legs,self.starts=legs,starts
            self.h=heights[-1]
            self.end=self.p,self.h
            self.required=[(s,p,height(s),r) for s,p,_,r in self.required]

    def valid_grade(self,slope,speed):
        if self.agile:return -2.30<=slope*speed<=1.45
        return abs(slope*speed)<=1.500001

    def add(self,chi,length,k,h):
        if not all(map(math.isfinite,(chi,length,k,h))) or length<.1 or not 150<=h<=500:
            raise ValueError("Invalid leg geometry")
        if self.chi is not None and abs(wrap(chi-self.chi))>1e-4:
            raise ValueError("Non-tangent join; add an approach leg")
        if not self.valid_grade((h-self.h)/length,self.design_speed_mps) or abs(k)>1/self.min_r+1e-10:
            raise ValueError("Climb or bank exceeds design envelope")
        if self.length_m+length>100000 or len(self.legs)>=512:
            raise ValueError("Mission exceeds 100 km or 512 legs")
        self.starts.append(self.length_m)
        leg = Leg(self.p,self.h,chi,length,k,(h-self.h)/length,self.index)
        self.legs.append(leg)
        self.p,self.h,self.chi = leg.at(length)
        self.length_m += length

    def line(self,p,h):
        self.add(angle(p-self.p),abs(p-self.p),0,h)

    def arc(self,chi,turn,r,h):
        if not r>=self.min_r:
            raise ValueError("Radius below bank-limited minimum")
        self.add(chi,abs(turn)*r,math.copysign(1/r,turn),h)

    def corner(self,p,h,q,over):
        chi = angle(p-self.p)
        turn = wrap(angle(q-p)-chi)
        r = self.min_r*1.02
        if over or abs(turn)<1e-5:
            self.line(p,h)
            if over:
                self.required.append((self.length_m,p,h,self.radius))
            if abs(turn)<1e-5:
                return
            # Pass through the fix, then turn onto the tangent to the next fix.
            sign = math.copysign(1,turn)
            center = p+sign*1j*r*unit(chi)
            if abs(q-center)<=r:
                raise ValueError("No feasible fly-over exit tangent")
            tangent = angle(q-center)+sign*math.asin(r/abs(q-center))
            self.arc(chi,sign*((sign*(tangent-chi))%TAU),r,h)
            return
        trim = r*math.tan(abs(turn)/2)
        if trim>=min(abs(p-self.p),abs(q-p))-.1:
            raise ValueError("Insufficient leg length for fly-by")
        self.line(p-trim*unit(chi),h)
        self.arc(chi,turn,r,h)

    def index_at(self,s):
        return max(0,bisect_right(self.starts,s)-1)

    def sample(self,s):
        s = min(self.length_m,max(0.,s))
        i = self.index_at(s)
        leg = self.legs[i]
        p,h,chi = leg.at(s-self.starts[i])
        return p.real,p.imag,h,s,chi,leg.k

    @property
    def points(self):
        """Only for offline plotting. Guidance stores one object per line or arc."""
        return np.array([self.sample(s) for s in np.linspace(0,self.length_m,math.ceil(self.length_m/12)+1)])


class Navigator:
    def __init__(self,mission):
        self.mission = mission
        self.s = self.high_water = 0.
        self.next_required = 0
        self.alt_tolerance = 20.

    def sample(self,s):
        return self.mission.sample(s)

    def update(self,north,east,altitude,speed,dt,reset=False):
        m = self.mission
        p = complex(north,east)
        reach = 100. if reset else max(2.,2*speed*dt+1)
        lo,hi = max(0.,self.s-reach),min(m.length_m,self.s+reach)
        if self.next_required<len(m.required):
            s,q,h,r = m.required[self.next_required]
            if hi>=s-r and abs(q-p)<=r and abs(h-altitude)<=self.alt_tolerance:
                self.next_required+=1
            else:
                hi = min(hi,s)
        best = math.inf
        old = self.s
        for i in range(m.index_at(lo),m.index_at(hi)+1):
            leg,start = m.legs[i],m.starts[i]
            d = max(0.,lo-start,min(leg.length,hi-start,leg.project(p,old-start)))
            foot,_,chi = leg.at(d)
            err = p-foot
            if abs(err)<best:
                best = abs(err)
                self.s = start+d
                ct = (err*unit(-chi)).imag
        delta = max(0.,self.s-self.high_water)+min(0.,self.s-old)
        self.high_water = max(self.high_water,self.s)
        reached = (self.next_required==len(m.required) and self.s>=m.length_m-m.radius and
                   abs(p-m.end[0])<=m.radius and abs(altitude-m.end[1])<=self.alt_tolerance)
        return ct,0. if reset else delta,bool(reached)

def generate(rng,cfg):
    """Sample compact commands, convert to WGS84, then compile just like a user plan."""
    families = cfg.get("families",FAMILIES)
    weights = np.array([cfg.get("family_weights",{}).get(k,1.) for k in families])
    family = str(rng.choice(families,p=weights/weights.sum()))
    if family not in FAMILIES:
        raise ValueError(f"Unsupported family {family}")
    buckets = cfg["distance_km"]
    low,high = buckets[rng.choice(len(buckets),p=cfg["distance_weights"])]
    length = rng.uniform(low,high)*1000
    origin = list(cfg["origin"]) if "origin" in cfg else [rng.uniform(-55,55),rng.uniform(-180,180)]
    frame = Frame(*origin)
    chi = rng.uniform(-math.pi,math.pi)
    u = unit(chi)
    sign = int(rng.choice([-1,1]))
    side = sign*1j*u
    direction = "CW" if sign>0 else "CCW"
    h = rng.uniform(235,405)
    if cfg.get("min_cross_track_offset_m"):
        offset = rng.choice([-1,1])*rng.uniform(cfg["min_cross_track_offset_m"],cfg["cross_track_offset_m"])
    else:
        offset = rng.uniform(-cfg["cross_track_offset_m"],cfg["cross_track_offset_m"])
    p = side*offset
    commands = []
    spec = dict(version=3,origin=origin,start=frame.geo(p,h),family=family,commands=commands)
    radius = rng.uniform(*cfg.get("radius_range_m",[530,820]))
    def line(end,alt):
        nonlocal p,h
        p,h=end,float(alt)
        commands.append(dict(type="LINE",to=frame.geo(p,h)))
    def circle(kind,laps):
        nonlocal h
        cmd = dict(type=kind,center=frame.geo(p+side*radius,h),radius_m=radius,direction=direction,laps=laps)
        if kind=="FIGURE8":
            cmd["second_center"]=frame.geo(p-side*radius,h)
        if kind=="SPIRAL":
            h = float(np.clip(h+rng.choice([-1,1])*rng.uniform(*cfg.get("spiral_change_m",[35,70])),155,495))
            cmd["end_alt_m"]=h
        commands.append(cmd)
    if family in ("slalom","transit"):
        count = max(1,int(length/(cfg.get("slalom_leg_m",1450) if family=="slalom" else 5500)))
        delta = rng.uniform(.22,.56) if family=="slalom" else rng.uniform(.05,.28)
        for i in range(count):
            course = chi if i==0 else chi+sign*(-1)**i*delta
            end = p+unit(course)*length/count
            change = rng.uniform(-1,1)*min(55,length/count*(.038 if cfg.get("vertical") else .011))
            line(end,np.clip(h+change,190,465))
    elif family=="survey":
        passes = max(2,int(length/5000)+1)
        distance = max(750.,(length-(passes-1)*math.pi*radius)/passes)
        commands.append(dict(type="SURVEY",to=frame.geo(p+u*distance,h),passes=passes,
                             side="right" if sign>0 else "left",spacing_m=2*radius))
    elif family=="mixed":
        # Reserve combinations of previously trained primitives for evaluation.
        types = ["ORBIT","SPIRAL"]
        if cfg.get("held_out"):
            types = cfg.get("composition",["SPIRAL","FIGURE8"])
        budget = max(length, sum((2 if k=="FIGURE8" else 1)*TAU*radius for k in types)+2000)
        for k in types:
            line(p+u*850,h)
            circle(k,1)
        distance = budget-1700-sum((2 if k=="FIGURE8" else 1)*TAU*radius for k in types)
        line(p+u*distance*.55,h)
        line(p+unit(chi+sign*.4)*distance*.45,h)
    else:
        lap = TAU*radius*(2 if family=="figure8" else 1)
        laps = min(32,max(1,int((length-450)/lap)))
        extra = max(0.,length-laps*lap)
        if family=="hold":
            straight = max(0.,(extra-600)/(2*laps))
            line(p+u*600,h)
            circle("HOLD",laps)
            commands[-1]["straight_m"]=straight if straight>10 else 0.
        else:
            if extra>300:
                line(p+u*extra,h)
            circle(family.upper(),laps)
    if cfg.get("vertical") and family in ("survey","figure8","orbit","hold") and rng.random()<.75:
        change=float(rng.choice([-1,1])*min(60.,length*.008))
        spec["vertical_profile"]=[[0,h],[.15,h],[.45,h+change],[.6,h+change],[.95,h],[1,h]]
    return spec


def sample_route(rng,cfg):
    for rejected in range(32):
        spec = cfg.get("plan") or generate(rng,cfg)
        try:
            route = Route(spec,cfg["design_speed_mps"],cfg["design_bank_deg"],cfg.get("cruise_mps",CRUISE))
            if cfg.get("vertical"):
                if any(not -1.19 <= leg.slope*route.design_speed_mps <= .6 for leg in route.legs):
                    raise ValueError("Altitude change exceeds REV8 climb or descent authority")
            return route,rejected
        except ValueError:
            if "plan" in cfg:
                raise
    raise ValueError("No feasible coordinate mission in 32 attempts")
