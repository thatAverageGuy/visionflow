"""Camera analysis configuration shared by recorded jobs and live cameras."""
from dataclasses import dataclass

import cv2
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .cache import Box
from .core import Counter, Event, Line
from .detection import CLASSES
from .zones import Zone, ZoneAnalytics


class Gate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    start: tuple[float, float]
    end: tuple[float, float]
    deadband: float = 2
    entry: str | None = None

    def geometry(self):
        return Line(self.name, self.start, self.end, self.deadband)


class Polygon(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    vertices: tuple[tuple[float,float], ...] = Field(min_length=3, max_length=64)
    deadband: float = 2
    initially_empty: bool = False

    def geometry(self) -> Zone:
        return Zone(self.name, self.vertices, self.deadband)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera: str = Field(min_length=1, max_length=100)
    gates: list[Gate] = Field(default_factory=list, max_length=32)
    zones: list[Polygon] = Field(default_factory=list, max_length=32)
    method: str = Field(pattern="^(motion|sort|bytetrack|ocsort)$")
    fps: float = Field(gt=0, le=120)
    classes: set[int] = Field(default_factory=lambda: set(CLASSES))
    confirm_crossing: int = Field(default=1, ge=1, le=5)
    anchor: str = Field(default="center", pattern="^(center|bottom)$")
    relink: bool = False
    detect_every: int = Field(default=1, ge=1, le=8)
    detector_budget_hz: float | None = Field(default=None, ge=2.5, le=30)
    adaptive_measurement_clock: bool = False
    suppress_cross_class_vehicles: bool = False
    group_enclosed_vehicles: bool = False
    expected_frames: int | None = Field(default=None, gt=0)
    initial_occupancy: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_geometry(self):
        if not self.gates and not self.zones:
            raise ValueError("configure at least one gate or zone")
        Counter(self.camera, tuple(g.geometry() for g in self.gates))
        ZoneAnalytics(tuple(zone.geometry() for zone in self.zones))
        valid_entries = {None, "negative_to_positive", "positive_to_negative"}
        if any(g.entry not in valid_entries for g in self.gates):
            raise ValueError("invalid gate entry direction")
        if self.initial_occupancy is not None and (not self.gates or not all(g.entry for g in self.gates)):
            raise ValueError("occupancy requires every gate's entry direction")
        if not self.classes or self.classes - CLASSES.keys():
            raise ValueError("invalid COCO class selection")
        if self.detect_every > 1 and (self.method == "motion" or self.detect_every/self.fps > .5):
            raise ValueError("box sampling interval must be at most 0.5 seconds")
        if self.detector_budget_hz is not None and (self.method == "motion" or self.detect_every != 1):
            raise ValueError("adaptive admission requires box tracking without fixed stride")
        if self.relink and self.method == "motion":
            raise ValueError("relinking requires box tracking")
        if self.adaptive_measurement_clock and self.detector_budget_hz is None and self.detect_every == 1:
            raise ValueError("measurement clock requires adaptive admission or a fixed stride")
        if self.group_enclosed_vehicles and self.suppress_cross_class_vehicles:
            raise ValueError("choose one vehicle suppression policy")
        return self


@dataclass
class Occupancy:
    value: int | None
    entries: dict[str, str | None]

    def update(self, events: list[Event], continuous: bool) -> int | None:
        if not continuous:
            self.value = None
        if self.value is not None:
            self.value += sum(1 if self.entries[e.line] == e.direction else -1 for e in events)
            if self.value < 0:
                self.value = None
        return self.value


def suppress_duplicates(boxes: tuple[Box, ...]) -> tuple[Box, ...]:
    """Suppress overlapping vehicle hypotheses across selected COCO classes."""
    people = tuple(box for box in boxes if box.category == 0)
    vehicles = tuple(box for box in boxes if box.category != 0)
    if not vehicles:
        return people
    keep = cv2.dnn.NMSBoxes([(b.x, b.y, b.width, b.height) for b in vehicles],
                            [b.score for b in vehicles], 0, 0.6)
    return people + tuple(vehicles[int(index)] for index in keep)
