"""Alert rules evaluated over engine steps. Pure state, no I/O.

Two clocks are used on purpose. Dwell and movement follow source time, so a
slow decoder cannot create loitering. Schedules and cooldowns follow wall time,
so they keep their meaning when a stream reconnects and source time restarts.
"""
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from math import hypot
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import Config
from .detection import CLASSES
from .engine import Step
from .vehicle_tracking import ENCLOSED_VEHICLE, ENCLOSED_VEHICLE_CLASSES

MAX_RULES = 64
# A stopped window keeps about this many points however long it is.
PATH_POINTS = 128
# A waiting object that the tracker loses and finds again under a new id keeps
# its visit, so it is not reported twice. "Waiting" is at most STILL box heights
# of movement over its last RECENT samples; the new box must overlap where it
# stood by HANDOFF_IOU within HANDOFF_S seconds.
HANDOFF_S, HANDOFF_IOU, STILL, RECENT = 2.0, .5, .25, 30
# Absorbs float error in timestamps that land exactly on a threshold.
TICK = 1e-6

# kind -> (required fields, optional fields with their defaults)
FIELDS: dict[str, tuple[set[str], dict[str, float]]] = {
    "restricted_area": ({"zone"}, {}),
    "loitering": ({"zone", "seconds"}, {}),
    "wrong_way": ({"gate", "direction"}, {}),
    "stopped": ({"zone", "seconds"}, {"max_move": .25}),
    "occupancy_limit": ({"zone", "limit"}, {"seconds": 1.0}),
}


class Schedule(BaseModel):
    """Weekly local-time window. ``days`` name the day on which a window starts."""
    model_config = ConfigDict(extra="forbid")
    days: set[int] = Field(default_factory=lambda: set(range(7)), min_length=1)
    start: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    timezone: str = Field(min_length=1, max_length=64)

    @field_validator("days")
    @classmethod
    def valid_days(cls, days):
        if days - set(range(7)):
            raise ValueError("days run from 0 (Monday) to 6")
        return days

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, name):
        try:
            ZoneInfo(name)
        except (KeyError, ValueError, OSError):
            raise ValueError("unknown IANA timezone") from None
        return name

    def active(self, wall_time: float) -> bool:
        """The end is exclusive; equal start and end mean a full 24 hours."""
        local = datetime.fromtimestamp(wall_time, ZoneInfo(self.timezone))
        now, today = f"{local:%H:%M}", local.weekday()
        if self.start < self.end:
            return today in self.days and self.start <= now < self.end
        return (now >= self.start and today in self.days
                or now < self.end and (today-1) % 7 in self.days)


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[0-9a-f]{32}$")
    name: str = Field(min_length=1, max_length=100)
    kind: Literal["restricted_area", "loitering", "wrong_way", "stopped", "occupancy_limit"]
    zone: str | None = None
    gate: str | None = None
    direction: Literal["negative_to_positive", "positive_to_negative"] | None = None
    seconds: float | None = Field(default=None, ge=0, le=86400)
    max_move: float | None = Field(default=None, gt=0, le=10)
    limit: int | None = Field(default=None, ge=0)
    classes: set[int] | None = Field(default=None, min_length=1)
    schedule: Schedule | None = None
    cooldown_s: float = Field(default=30, ge=0, le=86400)
    enabled: bool = True

    @model_validator(mode="after")
    def validate_kind(self):
        required, optional = FIELDS[self.kind]
        for name in ("zone", "gate", "direction", "seconds", "max_move", "limit"):
            value = getattr(self, name)
            if name in required and value is None:
                raise ValueError(f"{self.kind} needs {name}")
            if value is not None and name not in required and name not in optional:
                raise ValueError(f"{self.kind} does not use {name}")
            if value is None and name in optional:
                setattr(self, name, optional[name])
        if self.kind in ("loitering", "stopped") and not self.seconds:
            raise ValueError(f"{self.kind} needs a positive duration")
        if self.classes is not None and self.classes - CLASSES.keys() - {ENCLOSED_VEHICLE}:
            raise ValueError("invalid class selection")
        return self


def check_rules(rules: Sequence[Rule], config: Config) -> None:
    """Reject rules that this camera could never satisfy, rather than stay silent."""
    if len(rules) > MAX_RULES:
        raise ValueError(f"at most {MAX_RULES} rules per camera")
    if len({rule.id for rule in rules}) != len(rules):
        raise ValueError("rule ids must be unique")
    zones, gates = {z.name for z in config.zones}, {g.name for g in config.gates}
    classes = set(config.classes)
    if config.group_enclosed_vehicles and classes & ENCLOSED_VEHICLE_CLASSES:
        classes = classes - ENCLOSED_VEHICLE_CLASSES | {ENCLOSED_VEHICLE}
    for rule in rules:
        if rule.zone is not None and rule.zone not in zones:
            raise ValueError(f"rule {rule.name!r} names a missing zone")
        if rule.gate is not None and rule.gate not in gates:
            raise ValueError(f"rule {rule.name!r} names a missing gate")
        if config.method == "motion" and (rule.classes is not None or rule.kind == "stopped"):
            raise ValueError(f"rule {rule.name!r} needs box tracking")
        if rule.classes is not None and rule.classes - classes:
            raise ValueError(f"rule {rule.name!r} selects classes this camera does not report")


@dataclass(frozen=True)
class Alert:
    rule_id: str
    rule_name: str
    kind: str
    stamp: float
    wall_time: float
    track: int | None
    category: int | None
    place: str
    detail: dict
    frame: int | None


@dataclass
class Condition:
    """One occurrence that a rule may report at most once."""
    alerted: set[str] = field(default_factory=set)
    held: set[str] = field(default_factory=set)


@dataclass
class Visit(Condition):
    entered: float = 0.0
    last_seen: float = 0.0
    category: int = -1
    hits: int = 0
    # stopped rule id -> (stamp, x, y, box height) samples
    paths: dict[str, deque] = field(default_factory=dict)


@dataclass
class Excess(Condition):
    since: float = 0.0


def movement(path) -> float:
    """Extent of the path in box heights.

    A running median drops isolated box jumps. Measuring the extent of the
    whole window, not frame-to-frame steps, is what exposes slow drift.
    """
    rows = np.asarray(path)
    points = rows[:, 1:3]
    if len(points) >= 5:
        points = np.median(np.lib.stride_tricks.sliding_window_view(points, 5, axis=0), axis=-1)
    return hypot(*np.ptp(points, axis=0)) / max(1.0, float(np.median(rows[:, 3])))


def overlap(a, b) -> float:
    width = max(0.0, min(a[2], b[2])-max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3])-max(a[1], b[1]))
    shared = width*height
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-shared
    return shared/union if union > 0 else 0.0


def resting_box(boxes):
    """The box an object has been standing in, or None if it was moving."""
    if len(boxes) < 10:
        return None
    rows = np.asarray(boxes)
    centres = (rows[:, :2]+rows[:, 2:])/2
    drift = np.median(centres[-5:], axis=0)-np.median(centres[:5], axis=0)
    if hypot(*drift) > STILL*float(np.median(rows[:, 3]-rows[:, 1])):
        return None
    return np.median(rows, axis=0)


class RuleEngine:
    """Evaluate one camera's rules.

    Cooldown applies to the whole rule, so a second intruder is also held back.
    It is counted in ``suppressed`` at once. If its condition still holds when
    the cooldown ends, it alerts then and leaves the count. The count is
    therefore exactly the occurrences that nobody was told about.
    """

    def __init__(self, rules: Sequence[Rule], config: Config):
        check_rules(rules, config)
        self.rules = tuple(rule for rule in rules if rule.enabled)
        used = {rule.zone for rule in self.rules}
        self.zones = tuple(z.geometry() for z in config.zones if z.name in used)
        self.max_gap = max(.5, 1.75/config.fps)
        self.suppressed = {rule.id: 0 for rule in rules}
        self.last_alert: dict[str, float] = {}
        self.restart()

    def restart(self) -> None:
        """Forget tracks and source time. Cooldowns stay, or a flapping stream would flood."""
        self.visits: dict[tuple[str, int], Visit] = {}
        self.excess: dict[str, Excess] = {}
        self.sampled: float | None = None
        # (zone, track) -> (recent boxes, last stamp, visit), kept briefly after a track ends.
        self.recent: dict[tuple[str, int], tuple[deque, float, Visit]] = {}

    def evaluate(self, stamp: float, wall_time: float, step: Step, *,
                 frame: int | None = None) -> list[Alert]:
        if not step.continuous:
            self.restart()
        # A skipped frame has no tracks because nobody looked, not because they left.
        if not step.sample:
            return []
        self._observe(stamp, step)
        alerts = []
        for rule in self.rules:
            # Excess is timed outside the schedule too, like visits.
            found = list(self._found(rule, stamp, step))
            if not found or (rule.schedule and not rule.schedule.active(wall_time)):
                continue
            for condition, track, category, detail in found:
                if self._admit(rule, condition, wall_time):
                    alerts.append(Alert(rule.id, rule.name, rule.kind, stamp, wall_time, track, category,
                                        rule.zone or rule.gate, detail, frame))
        return alerts

    def _observe(self, stamp, step):
        present = {obs.track for obs in step.tracks}
        for key, visit in tuple(self.visits.items()):
            # A track seen on both neighbouring samples has no gap, however far apart they are.
            unbroken = key[1] in present and visit.last_seen == self.sampled
            if stamp-visit.last_seen > self.max_gap and not unbroken:
                del self.visits[key]
        for obs in sorted(step.tracks, key=lambda row: row.track):
            for zone in self.zones:
                key = zone.name, obs.track
                inside = zone.locate(obs.point)
                if inside is False:
                    self.visits.pop(key, None)
                    continue
                visit = self.visits.get(key)
                if visit is None:
                    if inside is None:
                        continue
                    visit = self._handoff(zone.name, stamp, step.boxes.get(obs.track), present)
                    self.visits[key] = visit = visit or Visit(entered=stamp)
                visit.last_seen, visit.category = stamp, obs.category
                visit.hits += inside is True
                self._follow(visit, zone.name, stamp, obs, step.boxes.get(obs.track))
        self.sampled = stamp
        self._remember(stamp, step, present)

    def _handoff(self, zone, stamp, box, present):
        """Return the visit of a waiting object that this new track has replaced."""
        if box is None:
            return None
        best, found = HANDOFF_IOU, None
        for key, (boxes, seen, _) in self.recent.items():
            if key[0] != zone or key[1] in present or stamp-seen > HANDOFF_S:
                continue
            stood = resting_box(boxes)
            if stood is not None and overlap(box, stood) >= best:
                best, found = overlap(box, stood), key
        if found is None:
            return None
        self.visits.pop(found, None)
        return self.recent.pop(found)[2]

    def _remember(self, stamp, step, present):
        for key, visit in self.visits.items():
            if key[1] in present and (box := step.boxes.get(key[1])) is not None:
                entry = self.recent.get(key)
                boxes = entry[0] if entry else deque(maxlen=RECENT)
                boxes.append(box)
                self.recent[key] = boxes, stamp, visit
        for key, (_, seen, _) in tuple(self.recent.items()):
            if stamp-seen > HANDOFF_S:
                del self.recent[key]

    def _follow(self, visit, zone, stamp, obs, box):
        if box is None:
            return
        for rule in self.rules:
            if rule.kind != "stopped" or rule.zone != zone:
                continue
            path = visit.paths.setdefault(rule.id, deque())
            if path and stamp-path[-1][0]+TICK < rule.seconds/PATH_POINTS:
                continue
            path.append((stamp, *obs.point, box[3]-box[1]))
            # Keep one point at or before the start of the window.
            while len(path) > 1 and stamp-path[1][0]+TICK >= rule.seconds:
                path.popleft()

    def _found(self, rule, stamp, step):
        """Yield (condition, track, category, detail) for everything true right now."""
        def selected(category):
            return rule.classes is None or category in rule.classes

        if rule.kind == "wrong_way":
            for event in step.events:
                if event.line == rule.gate and event.direction == rule.direction and selected(event.category):
                    yield Condition(), event.track, event.category, {
                        "direction": event.direction, "crossing_time": event.crossing_time}
            return
        visits = [(track, visit) for (zone, track), visit in self.visits.items()
                  if zone == rule.zone and selected(visit.category)]
        if rule.kind == "occupancy_limit":
            if len(visits) <= rule.limit:
                self.excess.pop(rule.id, None)
                return
            excess = self.excess.setdefault(rule.id, Excess(since=stamp))
            if stamp-excess.since+TICK >= rule.seconds:
                yield excess, None, None, {"count": len(visits), "limit": rule.limit,
                                           "excess_s": round(stamp-excess.since, 3)}
            return
        for track, visit in sorted(visits, key=lambda row: row[0]):
            if visit.last_seen != stamp or rule.id in visit.alerted:
                continue
            detail = {"dwell_s": round(stamp-visit.entered, 3)}
            if rule.kind == "restricted_area":
                # One observation can be a flickering box.
                if visit.hits < 2:
                    continue
            elif rule.kind == "loitering":
                if stamp-visit.entered+TICK < rule.seconds:
                    continue
            else:
                path = visit.paths.get(rule.id)
                if not path or path[-1][0] != stamp or stamp-path[0][0]+TICK < rule.seconds:
                    continue
                moved = movement(path)
                if moved > rule.max_move:
                    continue
                detail |= {"stopped_s": round(stamp-path[0][0], 3), "moved": round(moved, 3)}
            yield visit, track, visit.category, detail

    def _admit(self, rule, condition, wall_time) -> bool:
        if rule.id in condition.alerted:
            return False
        last = self.last_alert.get(rule.id)
        # A wall clock set backwards must not extend the silence.
        if last is not None and 0 <= wall_time-last < rule.cooldown_s:
            if rule.id not in condition.held:
                condition.held.add(rule.id)
                self.suppressed[rule.id] += 1
            return False
        if rule.id in condition.held:
            condition.held.discard(rule.id)
            self.suppressed[rule.id] -= 1
        condition.alerted.add(rule.id)
        self.last_alert[rule.id] = wall_time
        return True
