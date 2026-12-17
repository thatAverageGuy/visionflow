"""Derive research-only line events directly from annotated trajectories."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Iterable

from .core import Line, Point


@dataclass(frozen=True)
class TrajectorySample:
    track_id: str
    category: int
    frame: int
    time: float
    point: Point


@dataclass(frozen=True)
class DerivedCrossing:
    track_id: str
    category: int
    gate: str
    direction: str
    crossing_time: float
    first_frame: int
    last_frame: int
    annotation_provenance: str = "trajectory_derived"


def derive_crossings(
    samples: Iterable[TrajectorySample], gate: Line, *, max_gap_seconds: float,
    max_frame_step: int = 1,
) -> list[DerivedCrossing]:
    """Use finite-segment intersections over consecutive measured positions.

    A sample exactly on the line needs observations on opposite sides.
    Longer runs on the line have ambiguous crossing times and are excluded.
    Call separately for each recording, with native timestamps and one anchor
    convention. Intervals with missing observations are excluded by default.
    """
    if not isfinite(max_gap_seconds) or max_gap_seconds <= 0 or max_frame_step < 1:
        raise ValueError("positive time and frame gap limits required")
    tracks = defaultdict(list)
    for sample in samples:
        if sample.frame < 0 or not all(map(isfinite, (sample.time, *sample.point))):
            raise ValueError("invalid annotation frame, timestamp or point")
        tracks[sample.track_id].append(sample)

    crossings = []
    for track in tracks.values():
        track.sort(key=lambda sample: sample.frame)
        if any(left.frame >= right.frame or left.time >= right.time or left.category != right.category
               for left, right in zip(track, track[1:])):
            raise ValueError("duplicate frames, nonincreasing timestamps or inconsistent track class")

        projections = [gate.project(sample.point) for sample in track]
        for index in range(len(track) - 1):
            distance, along = projections[index]
            if distance == 0:
                continue
            end = index + 1
            on_line = projections[end][0] == 0
            if on_line:
                end += 1
            if end == len(track):
                continue
            end_distance, end_along = projections[end]
            if distance * end_distance >= 0:
                continue
            if any(right.frame - left.frame > max_frame_step or right.time - left.time > max_gap_seconds
                   for left, right in zip(track[index:end], track[index + 1:end + 1])):
                continue

            first, last = track[index], track[end]
            if on_line:
                crossing_time = track[index + 1].time
                intersection = projections[index + 1][1]
            else:
                fraction = distance / (distance - end_distance)
                crossing_time = first.time + fraction * (last.time - first.time)
                intersection = along + fraction * (end_along - along)
            if 0 <= intersection <= 1:
                direction = "negative_to_positive" if distance < 0 else "positive_to_negative"
                crossings.append(DerivedCrossing(first.track_id, first.category, gate.name,
                                                 direction, crossing_time, first.frame, last.frame))
    return sorted(crossings, key=lambda event: (event.crossing_time, event.track_id))
