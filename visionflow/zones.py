"""Detector-independent polygon transitions, occupancy and dwell analytics."""
from dataclasses import dataclass
from math import hypot, isfinite

from .core import Observation, Point


def cross(a, b, p):
    return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])


def intersects(a, b, c, d):
    if (max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0])
            or max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1])):
        return False
    return cross(a,b,c)*cross(a,b,d) <= 0 and cross(c,d,a)*cross(c,d,b) <= 0


@dataclass(frozen=True)
class Zone:
    name: str
    vertices: tuple[Point, ...]
    deadband: float = 2.0

    def __post_init__(self):
        n = len(self.vertices)
        if (not self.name or n < 3 or n > 64 or len(set(self.vertices)) != n
                or not isfinite(self.deadband) or self.deadband < 0
                or not all(isfinite(v) for p in self.vertices for v in p)):
            raise ValueError("invalid zone geometry")
        edges = self.edges
        if any(intersects(*edges[i], *edges[j])
               for i in range(n) for j in range(i+2,n) if (i,j) != (0,n-1)):
            raise ValueError("zone polygon must be simple")
        area = sum(a[0]*b[1]-a[1]*b[0] for a,b in edges)
        if area == 0:
            raise ValueError("zone polygon has no area")

    @property
    def edges(self):
        return tuple(zip(self.vertices, self.vertices[1:]+self.vertices[:1], strict=True))

    def locate(self, point: Point) -> bool | None:
        px,py = point
        inside = False
        for (ax,ay),(bx,by) in self.edges:
            dx,dy=bx-ax,by-ay
            t=max(0,min(1,((px-ax)*dx+(py-ay)*dy)/(dx*dx+dy*dy)))
            if hypot(px-ax-dx*t,py-ay-dy*t) <= self.deadband:
                return None
            if (ay>py) != (by>py) and px < (py-ay)*dx/dy+ax:
                inside = not inside
        return inside


@dataclass(frozen=True)
class ZoneEvent:
    zone: str
    track: int
    kind: str
    time: float
    dwell_s: float | None


@dataclass
class Membership:
    inside: bool
    last_seen: float
    entered_at: float | None = None


class ZoneAnalytics:
    def __init__(self,zones: tuple[Zone,...], *, max_gap_s=.5, max_states=8192):
        if len({zone.name for zone in zones}) != len(zones) or not isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("invalid zone analytics settings")
        self.zones=zones
        self.max_gap_s=max_gap_s
        self.max_states=max_states
        self.memberships: dict[tuple[str,int],Membership] = {}
        self.unknown: set[str] = {z.name for z in zones}
        self.last_time=-1.0

    def occupancy(self):
        counts = {z.name:0 for z in self.zones}
        for (zone,_),record in self.memberships.items():
            counts[zone] += record.inside
        return {zone:None if zone in self.unknown else count for zone,count in counts.items()}

    def reconcile(self, zone: str, observed_inside: set[int], timestamp: float):
        """Mark occupancy known after a trusted inventory of current tracks."""
        actual = {track for (name,track),old in self.memberships.items()
                  if name == zone and old.inside and timestamp-old.last_seen <= self.max_gap_s}
        if zone not in {z.name for z in self.zones} or actual != observed_inside:
            raise ValueError("inventory differs from current observed membership")
        self.unknown.discard(zone)

    def end_observation(self):
        """Censor visits that have no observed exit."""
        events=[ZoneEvent(zone,track,"censored",record.last_seen,None)
                for (zone,track),record in sorted(self.memberships.items()) if record.inside]
        self.memberships.clear()
        self.unknown.update(zone.name for zone in self.zones)
        return events

    def update(self, stamp: float, observations: tuple[Observation,...], *, continuous=True):
        if not isfinite(stamp) or stamp <= self.last_time:
            raise ValueError("zone observations require increasing source time")
        if len({record.track for record in observations}) != len(observations):
            raise ValueError("duplicate zone observation")
        self.last_time=stamp
        events=[] if continuous else self.end_observation()
        for key,record in tuple(self.memberships.items()):
            if stamp-record.last_seen > self.max_gap_s:
                if record.inside:
                    zone, track=key
                    self.unknown.add(zone)
                    events.append(ZoneEvent(zone,track,"censored",record.last_seen,None))
                del self.memberships[key]
        for obs in sorted(observations,key=lambda value:value.track):
            for zone in self.zones:
                key=zone.name,obs.track
                state=zone.locate(obs.point)
                record=self.memberships.get(key)
                if state is None:
                    if record:
                        record.last_seen=stamp
                    continue
                if record is None:
                    if len(self.memberships) >= self.max_states:
                        raise ValueError("zone state limit reached")
                    self.memberships[key]=Membership(state,stamp)
                    continue
                if state != record.inside:
                    dwell = (stamp-record.entered_at if not state and record.entered_at is not None
                             else None)
                    events.append(ZoneEvent(zone.name,obs.track,"enter" if state else "exit",stamp,dwell))
                    record.inside=state
                    record.entered_at=stamp if state else None
                record.last_seen=stamp
        return events
