"""Deterministic centroid matching with an optional motion-prediction candidate."""
from dataclasses import dataclass
from math import dist

from .core import Observation, Point


@dataclass(frozen=True)
class Detection:
    point: Point
    confidence: float = 1.0


@dataclass
class Track:
    point: Point
    frame: int
    hits: int = 1
    velocity: Point = (0.0, 0.0)


class Centroids:
    def __init__(self, radius: float = 16, max_missing: int = 3, min_hits: int = 2,
                 predict: bool = False):
        self.radius, self.max_missing, self.min_hits = radius, max_missing, min_hits
        self.predict = predict
        self.reset()

    def reset(self) -> None:
        self.tracks: dict[int, Track] = {}
        self.next_id = 0
        self.last_frame = -1

    def update(self, frame: int, detections: tuple[Detection, ...]) -> tuple[Observation, ...]:
        if frame <= self.last_frame:
            return ()
        self.last_frame = frame
        self.tracks = {key: track for key, track in self.tracks.items()
                       if frame - track.frame <= self.max_missing + 1}
        pairs = []
        for key, track in self.tracks.items():
            gap = frame - track.frame
            x, y = track.point
            vx, vy = track.velocity
            expected = (x + vx * gap, y + vy * gap) if self.predict else track.point
            for index, detection in enumerate(detections):
                distance = dist(expected, detection.point)
                if distance <= self.radius:
                    pairs.append((distance, key, index))
        used_tracks, used_detections = set(), set()
        observed = []
        for _, key, index in sorted(pairs):
            if key in used_tracks or index in used_detections:
                continue
            track = self.tracks[key]
            detection = detections[index]
            gap = frame - track.frame
            x, y = track.point
            new_x, new_y = detection.point
            self.tracks[key] = Track(detection.point, frame, track.hits + 1,
                                     ((new_x - x) / gap, (new_y - y) / gap))
            if track.hits + 1 >= self.min_hits:
                observed.append(Observation(key, detection.point, detection.confidence))
            used_tracks.add(key)
            used_detections.add(index)
        for index, detection in enumerate(detections):
            if index not in used_detections:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(detection.point, frame)
                if self.min_hits == 1:
                    observed.append(Observation(key, detection.point, detection.confidence))
        return tuple(observed)
