"""Configured local recorded-video analysis with annotated and JSONL outputs."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol, TextIO

import cv2
from numpy import ndarray

from .cache import Box
from .config import Config, Gate, Occupancy, Polygon, suppress_duplicates
from .detection import YoloX
from .engine import Engine
from .fingerprint import digest
from .replay_cache import open_cache, read_boxes
from .video import open_frames

__all__ = ["Config", "Gate", "Occupancy", "Polygon", "process", "suppress_duplicates"]


class BoxDetector(Protocol):
    def detect(self, image: ndarray) -> tuple[Box, ...]: ...


def _no_detector(_image):
    raise RuntimeError("a cached run must not call the detector")


def process(video: Path, config: Config, *, cache: Path | None = None,
            weights: Path | None = None, annotated: Path | None = None,
            sink: TextIO | None = None, timing_sink: TextIO | None = None,
            progress: Callable[[int, float, int], None] | None = None,
            collect: bool = True, box_detector: BoxDetector | None = None,
            max_pixels: int | None = None, frame_sink: Callable[[ndarray], None] | None = None,
            detail_sink: TextIO | None = None, zone_sink: TextIO | None = None,
            decoder: str = "opencv", decoder_scale: tuple[int, int] | None = None,
            track_sink: TextIO | None = None, relinker: Callable | None = None,
            observer: Callable | None = None):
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
    detector = YoloX(weights) if weights else box_detector
    if config.method == "motion":
        detect = None
    elif cache is not None:
        detect = _no_detector
    else:
        detect = detector.detect
    engine = Engine(config, detect, relinker=relinker)
    region_geometry = engine.regions.zones
    if decoder_scale is not None and (annotated or frame_sink is not None):
        raise ValueError("decoder scaling is only available without annotated output")
    source = iter(open_frames(video, decoder, decoder_scale))
    writer = None
    records, timings = [], []
    dimensions = None
    frame_count = event_count = detection_frames = zone_event_count = 0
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
            detect_start = perf_counter_ns()
            step = engine.step(index, stamp, image, replay=None if cached is None else
                               lambda: read_boxes(next(cached, None), index, stamp))
            counted = perf_counter_ns()
            if observer is not None:
                observer(step)
            sample, decision, observations = step.sample, step.decision, step.tracks
            events, zone_events, occupied = step.events, step.zone_events, step.occupancy
            detection_frames += sample
            zone_event_count += len(zone_events)
            detect_ns, filter_ns, track_ns, count_ns = step.stages_ns
            timing = (decoded-start, detect_start-decoded+detect_ns+filter_ns, track_ns, count_ns)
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
                boxes = step.boxes
                track_sink.write(json.dumps({
                    "camera": config.camera, "epoch": engine.counter.epoch, "frame": index,
                    "time": round(stamp, 6), "detector_sample": bool(sample),
                    "tracks": [{"id": obs.track, "category": obs.category,
                                "confidence": round(float(obs.confidence), 4),
                                "point": [round(float(v), 2) for v in obs.point],
                                **({"box": [round(float(v), 2) for v in boxes[obs.track]]}
                                   if obs.track in boxes else {})}
                               for obs in observations]})+"\n")
            if zone_sink is not None:
                for event in zone_events:
                    zone_sink.write(json.dumps({"camera": config.camera,"epoch": engine.counter.epoch,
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
                    "detector_or_replay": detect_ns,
                    "class_filter": filter_ns, "association": track_ns,
                    "count": count_ns, "event_and_profile_write": events_written-counted,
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
    zone_occupancy = engine.regions.occupancy()
    if dropped:
        zone_occupancy = dict.fromkeys(zone_occupancy)
    return dict(events=records, stages_ns=timings, frames=frame_count, events_count=event_count,
                detection_frames=detection_frames, zone_events_count=zone_event_count,
                zone_occupancy=zone_occupancy,
                dropped_frames=dropped, occupancy=engine.occupancy.value if dropped in (0, None) else None)
