"""Configured local recorded-video analysis with annotated and JSONL outputs."""
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from time import perf_counter_ns

import cv2
from pydantic import BaseModel, ConfigDict, Field, model_validator

from box_tracking import BoxTracker
from cache import Box
from core import Counter, Event, Line
from detection import CLASSES, YoloX
from generate_cache import digest
from tracking import Centroids
from vehicle_tracking import group_enclosed_vehicles
from video import Motion, frames


class Gate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    start: tuple[float, float]
    end: tuple[float, float]
    deadband: float = 2
    entry: str | None = None

    def geometry(self):
        return Line(self.name, self.start, self.end, self.deadband)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera: str = Field(min_length=1)
    gates: list[Gate] = Field(min_length=1)
    method: str = Field(pattern="^(motion|sort|bytetrack)$")
    fps: float = Field(gt=0, le=120)
    classes: set[int] = Field(default_factory=lambda: set(CLASSES))
    confirm_crossing: int = Field(default=1, ge=1, le=5)
    suppress_cross_class_vehicles: bool = False
    group_enclosed_vehicles: bool = False
    expected_frames: int | None = Field(default=None, gt=0)
    initial_occupancy: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_geometry(self):
        Counter(self.camera, tuple(g.geometry() for g in self.gates))
        valid_entries = {None, "negative_to_positive", "positive_to_negative"}
        if any(g.entry not in valid_entries for g in self.gates):
            raise ValueError("invalid gate entry direction")
        if self.initial_occupancy is not None and not all(g.entry for g in self.gates):
            raise ValueError("occupancy requires every gate's entry direction")
        if not self.classes or self.classes - CLASSES.keys():
            raise ValueError("invalid COCO class selection")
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


def process(video: Path, config: Config, *, cache: Path | None = None,
            weights: Path | None = None, annotated: Path | None = None,
            sink=None):
    if config.method == "motion" and (cache or weights):
        raise ValueError("motion accepts raw video only")
    if config.method != "motion" and bool(cache) == bool(weights):
        raise ValueError("box tracking requires exactly one of cache or weights")
    if annotated and annotated.resolve() == video.resolve():
        raise ValueError("annotated output must differ from input")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cached = json.loads(cache.read_text()) if cache else None
    if cached is not None and cached["video_sha256"] != digest(video):
        raise ValueError("detection cache video hash mismatch")
    detector = Motion() if config.method == "motion" else YoloX(weights) if weights else None
    tracker = Centroids() if config.method == "motion" else BoxTracker(config.method, config.fps)
    counter = Counter(config.camera, tuple(g.geometry() for g in config.gates),
                      confirm_crossing=config.confirm_crossing)
    occupancy = Occupancy(config.initial_occupancy, {g.name: g.entry for g in config.gates})
    source = iter(frames(video))
    writer = None
    records, timings = [], []
    previous = None
    try:
        while True:
            start = perf_counter_ns()
            row = next(source, None)
            decoded = perf_counter_ns()
            if row is None:
                break
            index, stamp, image = row
            if not isfinite(stamp):
                raise ValueError("invalid decoder timestamp")
            continuous = previous is None or stamp-previous <= max(0.5, 1.75/config.fps)
            if not continuous:
                tracker.reset()
                counter.reset()
                if config.method == "motion":
                    detector = Motion()
            previous = stamp
            if cached is not None:
                if index >= len(cached["rows"]):
                    raise ValueError("detection cache ended before video")
                item = cached["rows"][index]
                if item["frame"] != index or abs(item["time"]-stamp) > 1e-6:
                    raise ValueError(f"detection cache alignment error: frame {index}")
                detections = tuple(Box(**box) for box in item["boxes"])
            else:
                detections = detector.detect(image)
            if config.method != "motion":
                detections = tuple(box for box in detections if box.category in config.classes)
                if config.group_enclosed_vehicles:
                    detections = group_enclosed_vehicles(detections)
                elif config.suppress_cross_class_vehicles:
                    detections = suppress_duplicates(detections)
            detected = perf_counter_ns()
            observations = tracker.update(index, detections)
            tracked = perf_counter_ns()
            events = counter.update(index, stamp, observations)
            occupied = occupancy.update(events, continuous)
            counted = perf_counter_ns()
            timings.append((decoded-start, detected-decoded, tracked-detected, counted-tracked))
            for event in events:
                record = asdict(event) | {"occupancy": occupied}
                records.append(record)
                if sink is not None:
                    sink.write(json.dumps(record)+"\n")
            if annotated:
                if writer is None:
                    h, w = image.shape[:2]
                    writer = cv2.VideoWriter(str(annotated), cv2.VideoWriter_fourcc(*"mp4v"),
                                             config.fps, (w, h))
                    if not writer.isOpened():
                        raise OSError("cannot open annotated video writer")
                for gate in config.gates:
                    cv2.line(image, tuple(map(round, gate.start)), tuple(map(round, gate.end)),
                             (0, 255, 255), 2)
                for obs in observations:
                    cv2.circle(image, tuple(map(round, obs.point)), 4, (0, 255, 0), -1)
                label = f"Crossings: {len(records)}   Occupancy: {occupied if occupied is not None else 'unknown'}"
                cv2.putText(image, label, (5, 20), 0, 0.45, (0, 255, 255), 1)
                writer.write(image)
    finally:
        source.close()
        if writer is not None:
            writer.release()
    if not timings:
        raise ValueError("no decodable video frames")
    if cached is not None and len(cached["rows"]) != len(timings):
        raise ValueError("detection cache has extra rows")
    dropped = None if config.expected_frames is None else max(0, config.expected_frames-len(timings))
    return dict(events=records, stages_ns=timings, frames=len(timings), dropped_frames=dropped,
                occupancy=occupancy.value if dropped in (0, None) else None)
