"""Configured local recorded-video analysis with annotated and JSONL outputs."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol, TextIO

import cv2
from numpy import ndarray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .box_tracking import BoxTracker
from .cache import Box
from .core import Counter, Event, Line
from .detection import CLASSES, YoloX
from .fingerprint import digest
from .replay_cache import open_cache, read_boxes
from .scheduling import BudgetScheduler
from .tracking import Centroids
from .vehicle_tracking import group_enclosed_vehicles
from .video import Motion, open_frames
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


class BoxDetector(Protocol):
    def detect(self, image: ndarray) -> tuple[Box, ...]: ...


def process(video: Path, config: Config, *, cache: Path | None = None,
            weights: Path | None = None, annotated: Path | None = None,
            sink: TextIO | None = None, timing_sink: TextIO | None = None,
            progress: Callable[[int, float, int], None] | None = None,
            collect: bool = True, box_detector: BoxDetector | None = None,
            max_pixels: int | None = None, frame_sink: Callable[[ndarray], None] | None = None,
            detail_sink: TextIO | None = None, zone_sink: TextIO | None = None,
            decoder: str = "opencv", decoder_scale: tuple[int, int] | None = None,
            track_sink: TextIO | None = None):
    """Analyze a source; use sinks with collect=False for long-running jobs."""
    choices = sum(item is not None for item in (cache, weights, box_detector))
    if config.method == "motion" and choices:
        raise ValueError("motion accepts raw video only")
    if config.method != "motion" and choices != 1:
        raise ValueError("box tracking requires one of cache, weights, or a detector")
    if annotated and frame_sink is not None:
        raise ValueError("use either a file output or a frame sink")
    if annotated and annotated.resolve() == video.resolve():
        raise ValueError("annotated output must differ from input")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    detector = Motion() if config.method == "motion" else YoloX(weights) if weights else box_detector
    tracker = Centroids() if config.method == "motion" else BoxTracker(config.method, config.fps, anchor=config.anchor)
    counter = Counter(config.camera, tuple(g.geometry() for g in config.gates),
                      confirm_crossing=config.confirm_crossing)
    budget = config.detector_budget_hz
    scheduler = BudgetScheduler(budget, counter.lines) if budget is not None else None
    region_geometry = tuple(zone.geometry() for zone in config.zones)
    regions = ZoneAnalytics(region_geometry) if region_geometry else None
    if regions is not None:
        for zone in config.zones:
            if zone.initially_empty:
                regions.reconcile(zone.name, set(), 0)
    occupancy = Occupancy(config.initial_occupancy, {g.name: g.entry for g in config.gates})
    if decoder_scale is not None and (annotated or frame_sink is not None):
        raise ValueError("decoder scaling is only available without annotated output")
    source = iter(open_frames(video, decoder, decoder_scale))
    writer = None
    records, timings = [], []
    previous = None
    dimensions = None
    frame_count = event_count = detection_frames = zone_event_count = 0
    measurement_index = 0
    stack = ExitStack()
    try:
        cached = stack.enter_context(open_cache(cache, digest(video))) if cache else None
        while True:
            start = perf_counter_ns()
            row = next(source, None)
            decoded = perf_counter_ns()
            if row is None:
                break
            index, stamp, image = row
            if max_pixels is not None and image.shape[0]*image.shape[1] > max_pixels:
                raise ValueError("decoded frame exceeds the configured pixel limit")
            if annotated or frame_sink is not None:
                if dimensions is None:
                    dimensions = image.shape[:2]
                elif image.shape[:2] != dimensions:
                    raise ValueError("source frame dimensions changed during the run")
            if not isfinite(stamp):
                raise ValueError("invalid decoder timestamp")
            continuous = previous is None or stamp-previous <= max(0.5, 1.75/config.fps)
            if not continuous:
                tracker.reset()
                measurement_index = 0
                counter.reset()
                if budget is not None:
                    scheduler = BudgetScheduler(budget, counter.lines)
                if config.method == "motion":
                    detector = Motion()
            previous = stamp
            detect_start = perf_counter_ns()
            sample, decision = (scheduler.visit(stamp, image) if scheduler is not None
                                else (index % config.detect_every == 0, "fixed"))
            if cached is not None:
                decoded_boxes = read_boxes(next(cached, None), index, stamp)
                detections = decoded_boxes if sample else ()
            else:
                detections = detector.detect(image) if sample else ()
            detector_end = perf_counter_ns()
            detection_frames += sample
            if config.method != "motion":
                detections = tuple(box for box in detections if box.category in config.classes)
                if config.group_enclosed_vehicles:
                    detections = group_enclosed_vehicles(detections)
                elif config.suppress_cross_class_vehicles:
                    detections = suppress_duplicates(detections)
            detected = perf_counter_ns()
            if config.adaptive_measurement_clock:
                observations = tracker.update(measurement_index, detections) if sample else ()
                measurement_index += sample
            else:
                observations = tracker.update(index, detections)
            tracked = perf_counter_ns()
            if scheduler is not None and sample:
                scheduler.tracks = observations
            events = counter.update(index, stamp, observations,
                                    observed_frame=sample or scheduler is None)
            occupied = occupancy.update(events, continuous)
            zone_events = regions.update(stamp, observations, continuous=continuous) if regions else ()
            zone_event_count += len(zone_events)
            counted = perf_counter_ns()
            timing = (decoded-start, detected-decoded, tracked-detected, counted-tracked)
            if collect:
                timings.append(timing)
            if timing_sink is not None:
                timing_sink.write(json.dumps(timing)+"\n")
            frame_count += 1
            event_count += len(events)
            for event in events:
                record = asdict(event) | {"occupancy": occupied}
                if collect:
                    records.append(record)
                if sink is not None:
                    sink.write(json.dumps(record)+"\n")
            if track_sink is not None and observations:
                # Trajectories: one line per frame with live tracks. Coordinates
                # are source pixels; ids are unique within (camera, epoch).
                boxes = getattr(tracker, "last_boxes", {})
                track_sink.write(json.dumps({
                    "camera": config.camera, "epoch": counter.epoch, "frame": index,
                    "time": round(stamp, 6), "detector_sample": bool(sample),
                    "tracks": [{"id": obs.track, "category": obs.category,
                                "confidence": round(float(obs.confidence), 4),
                                "point": [round(float(v), 2) for v in obs.point],
                                **({"box": [round(float(v), 2) for v in boxes[obs.track]]}
                                   if obs.track in boxes else {})}
                               for obs in observations]})+"\n")
            if zone_sink is not None:
                for event in zone_events:
                    zone_sink.write(json.dumps({"camera": config.camera,"epoch": counter.epoch,
                                                 "frame": index, **asdict(event)})+"\n")
            events_written = perf_counter_ns()
            rendered = events_written
            if annotated or frame_sink is not None:
                if annotated and writer is None:
                    h, w = image.shape[:2]
                    writer = cv2.VideoWriter(str(annotated), cv2.VideoWriter_fourcc(*"mp4v"),
                                             config.fps, (w, h))
                    if not writer.isOpened():
                        raise OSError("cannot open annotated video writer")
                for gate in config.gates:
                    cv2.line(image, tuple(map(round, gate.start)), tuple(map(round, gate.end)),
                             (0, 255, 255), 2)
                for zone in region_geometry:
                    for a,b in zone.edges:
                        cv2.line(image, tuple(map(round,a)), tuple(map(round,b)), (255,180,0), 2)
                for obs in observations:
                    cv2.circle(image, tuple(map(round, obs.point)), 4, (0, 255, 0), -1)
                label = f"Crossings: {event_count}   Occupancy: {occupied if occupied is not None else 'unknown'}"
                cv2.putText(image, label, (5, 20), 0, 0.45, (0, 255, 255), 1)
                rendered = perf_counter_ns()
                if frame_sink is not None:
                    frame_sink(image)
                else:
                    writer.write(image)
            output_written = perf_counter_ns()
            if progress is not None:
                progress(frame_count, stamp, event_count)
            if detail_sink is not None:
                stages = {
                    "decode": decoded-start, "frame_setup": detect_start-decoded,
                    "detector_or_replay": detector_end-detect_start,
                    "class_filter": detected-detector_end, "association": tracked-detected,
                    "count": counted-tracked, "event_and_profile_write": events_written-counted,
                    "render": rendered-events_written, "video_write": output_written-rendered,
                    "progress_write": perf_counter_ns()-output_written,
                }
                detector_stages = (getattr(detector, "last_stage_ns", {})
                                   if sample and cached is None else {})
                detail_sink.write(json.dumps({"frame": index, "source_time_s": stamp,
                                              "mode": "cache" if cached is not None else config.method,
                                              "detector_sample": sample, "schedule_decision": decision,
                                              "stages_ns": stages | detector_stages})+"\n")

        if cached is not None and next(cached, None) is not None:
            raise ValueError("detection cache has extra rows")
    finally:
        stack.close()
        source.close()
        if writer is not None:
            writer.release()
    if not frame_count:
        raise ValueError("no decodable video frames")
    dropped = None if config.expected_frames is None else max(0, config.expected_frames-frame_count)
    zone_occupancy = regions.occupancy() if regions else {}
    if dropped:
        zone_occupancy = dict.fromkeys(zone_occupancy)
    return dict(events=records, stages_ns=timings, frames=frame_count, events_count=event_count,
                detection_frames=detection_frames, zone_events_count=zone_event_count,
                zone_occupancy=zone_occupancy,
                dropped_frames=dropped, occupancy=occupancy.value if dropped in (0, None) else None)
