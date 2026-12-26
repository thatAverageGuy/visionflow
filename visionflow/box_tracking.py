"""Class-isolated SORT and ByteTrack adapters over identical scored boxes."""
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker, SORTTracker

from .cache import Box
from .core import Observation


class BoxTracker:
    def __init__(self, method: str, fps: float, lost_buffer: int = 30, anchor: str = "center"):
        if anchor not in ("center", "bottom"):
            raise ValueError("anchor must be center or bottom")
        self.anchor = anchor
        self.name = method
        self.lost_buffer = lost_buffer
        if method == "ocsort":
            try:
                from trackers import OCSORTTracker
            except ImportError as exc:
                raise ValueError("OC-SORT requires the pinned research tracker environment") from exc
            self.method = OCSORTTracker
        else:
            self.method = {"sort": SORTTracker, "bytetrack": ByteTrackTracker}[method]
        self.fps = fps
        self.reset()

    def reset(self):
        self.trackers = {}
        self.last = -1
        self.next_id = 0
        self.identifiers: dict[tuple[int, int], tuple[int, int]] = {}

    def update(self, frame: int, boxes: tuple[Box, ...]) -> tuple[Observation, ...]:
        return self.observe(self.update_boxes(frame, boxes))

    def observe(self, rows) -> tuple[Observation, ...]:
        """Turn (id, xyxy, score, category) rows into anchored observations."""
        # Kept for trajectory export: the boxes behind the last observations.
        self.last_boxes = {identifier: xyxy for identifier, xyxy, _, _ in rows}
        # "bottom" is the ground-contact point reviewers label; "center" is
        # steadier under partial occlusion of the lower body.
        return tuple(Observation(identifier, ((x1+x2)/2, y2 if self.anchor == "bottom" else (y1+y2)/2),
                                 score, category)
                     for identifier, (x1, y1, x2, y2), score, category in rows)

    def update_boxes(self, frame: int, boxes: tuple[Box, ...]
                     ) -> tuple[tuple[int, tuple[float, float, float, float], float, int], ...]:
        """Track boxes and return (stream-local id, xyxy, score, category) rows."""
        if frame <= self.last:
            return ()
        if frame-self.last > 1:
            gap = frame-self.last-1
            if gap > self.fps:
                self.trackers.clear()
                self.identifiers.clear()
            else:
                for tracker in self.trackers.values():
                    for _ in range(gap):
                        tracker.update(sv.Detections.empty())
        self.last = frame
        # Keep mappings through the upstream lost-track buffer.
        keep = max(self.fps, self.lost_buffer*self.fps/30)+1
        self.identifiers = {key: entry for key, entry in self.identifiers.items()
                            if frame-entry[1] <= keep}
        results = []
        for category in sorted(self.trackers.keys() | {box.category for box in boxes}):
            if category not in self.trackers:
                options = {}
                if self.name in {"sort", "bytetrack"}:
                    options["track_activation_threshold"] = .35
                if self.name in {"ocsort", "bytetrack"}:
                    options["high_conf_det_threshold"] = .35
                self.trackers[category] = self.method(
                    frame_rate=self.fps, minimum_consecutive_frames=2,
                    minimum_iou_threshold=.1, lost_track_buffer=self.lost_buffer, **options)
            candidates = [b for b in boxes if b.category == category]
            detections = (sv.Detections(
                xyxy=np.array([(b.x, b.y, b.x+b.width, b.y+b.height) for b in candidates]),
                confidence=np.array([b.score for b in candidates]),
            ) if candidates else sv.Detections.empty())
            tracked = self.trackers[category].update(detections)
            if tracked.tracker_id is None:
                continue
            for (x1, y1, x2, y2), score, track in zip(
                  tracked.xyxy, tracked.confidence, tracked.tracker_id, strict=True):
                if track is not None and track >= 0:
                    # Third-party IDs can include a process-global offset.
                    # Assign stream-local IDs on first confirmed observation.
                    key = category, int(track)
                    saved = self.identifiers.get(key)
                    if saved is None:
                        identifier = self.next_id
                        self.next_id += 1
                    else:
                        identifier = saved[0]
                    self.identifiers[key] = identifier, frame
                    results.append((identifier, (float(x1), float(y1), float(x2), float(y2)),
                                    float(score), category))
        return tuple(results)
