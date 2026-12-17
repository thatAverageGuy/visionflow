"""Directional events from observed, confirmed tracks in source pixel space."""
from dataclasses import dataclass
from math import hypot, isfinite

Point = tuple[float, float]


@dataclass(frozen=True)
class Line:
    name: str
    start: Point
    end: Point
    deadband: float = 2.0

    def __post_init__(self):
        values = (*self.start, *self.end, self.deadband)
        if not all(map(isfinite, values)) or self.start == self.end or self.deadband < 0:
            raise ValueError("invalid line")

    def project(self, point: Point) -> tuple[float, float]:
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        x, y = point[0] - self.start[0], point[1] - self.start[1]
        length = hypot(dx, dy)
        return (dx * y - dy * x) / length, (dx * x + dy * y) / (length ** 2)


@dataclass(frozen=True)
class Observation:
    track: int
    point: Point
    confidence: float = 1.0
    category: int = -1


@dataclass(frozen=True)
class Event:
    camera: str
    epoch: int
    track: int
    line: str
    direction: str
    frame: int
    time: float
    confidence: float
    category: int = -1
    crossing_time: float | None = None


class Counter:
    def __init__(self, camera: str, lines: tuple[Line, ...], max_gap: float = 0.5,
                 confirm_crossing: int = 1):
        if confirm_crossing < 1 or len({line.name for line in lines}) != len(lines) or not isfinite(max_gap) or max_gap <= 0:
            raise ValueError("invalid counter configuration")
        self.camera, self.lines, self.max_gap = camera, lines, max_gap
        self.confirm_crossing = confirm_crossing
        self.epoch = -1
        self.reset()

    def reset(self) -> None:
        self.epoch += 1
        self.last_frame = -1
        self.last_time = -1.0
        self.last_observed_frame = -1
        self.pending: dict[tuple[int, str], tuple[int, int, int, float, float]] = {}
        self.history: dict[tuple[int, str], tuple[int, float, float, float]] = {}

    def update(self, frame: int, time: float, observations: tuple[Observation, ...],
               *, observed_frame: bool = True) -> list[Event]:
        if frame <= self.last_frame:
            return []
        if frame < 0 or not isfinite(time) or time < 0 or time <= self.last_time:
            raise ValueError("expected strictly increasing source timestamps")
        if len({obs.track for obs in observations}) != len(observations):
            raise ValueError("duplicate track observation")
        if any(not all(map(isfinite, obs.point)) or not 0 <= obs.confidence <= 1
               for obs in observations):
            raise ValueError("invalid observation")
        self.last_frame, self.last_time = frame, time
        self.history = {key: value for key, value in self.history.items()
                        if time - value[3] <= self.max_gap}
        previous_observed = self.last_observed_frame
        self.pending = {key: value for key, value in self.pending.items()
                        if value[2] == previous_observed and time-value[3] <= self.max_gap}
        if not observed_frame:
            return []
        self.last_observed_frame = frame
        # An attempted detection with no active observation invalidates its proposal.
        present = {obs.track for obs in observations}
        self.pending = {key: value for key, value in self.pending.items() if key[0] in present}
        events = []
        for obs in sorted(observations, key=lambda row: row.track):
            for line in self.lines:
                distance, along = line.project(obs.point)
                key = obs.track, line.name
                if abs(distance) <= line.deadband:
                    self.pending.pop(key, None)
                    continue
                side = 1 if distance > 0 else -1
                previous = self.history.get(key)
                proposal = self.pending.get(key)
                if proposal is not None and proposal[0] == side:
                    streak = proposal[1]+1
                    crossing_time = proposal[4]
                else:
                    if previous is None or previous[0] == side:
                        self.history[key] = side, distance, along, time
                        self.pending.pop(key, None)
                        continue
                    _, old_distance, old_along, old_time = previous
                    fraction = old_distance / (old_distance - distance)
                    if not 0 <= old_along + fraction * (along - old_along) <= 1:
                        self.history[key] = side, distance, along, time
                        self.pending.pop(key, None)
                        continue
                    streak = 1
                    crossing_time = old_time + fraction * (time-old_time)
                if streak < self.confirm_crossing:
                    self.pending[key] = side, streak, frame, time, crossing_time
                    continue
                self.history[key] = side, distance, along, time
                self.pending.pop(key, None)
                direction = "negative_to_positive" if side == 1 else "positive_to_negative"
                events.append(Event(self.camera, self.epoch, obs.track, line.name,
                                    direction, frame, time, obs.confidence, obs.category, crossing_time))
        return events
