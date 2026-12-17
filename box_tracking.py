"""Class-isolated SORT and ByteTrack adapters over identical scored boxes."""
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker, SORTTracker

from cache import Box
from core import Observation


class BoxTracker:
    def __init__(self, method: str, fps: float):
        self.method = {"sort": SORTTracker, "bytetrack": ByteTrackTracker}[method]
        self.fps = fps
        self.reset()

    def reset(self):
        self.trackers = {}
        self.last = -1
        self.generation = 0

    def update(self, frame: int, boxes: tuple[Box, ...]) -> tuple[Observation, ...]:
        if frame <= self.last:
            return ()
        if frame-self.last > 1:
            gap = frame-self.last-1
            if gap > self.fps:
                self.trackers.clear()
                self.generation += 1
            else:
                for tracker in self.trackers.values():
                    for _ in range(gap):
                        tracker.update(sv.Detections.empty())
        self.last = frame
        results = []
        for category in sorted(self.trackers.keys() | {box.category for box in boxes}):
            if category not in self.trackers:
                options = {"high_conf_det_threshold": 0.35} if self.method is ByteTrackTracker else {}
                self.trackers[category] = self.method(
                    frame_rate=self.fps, minimum_consecutive_frames=2,
                    track_activation_threshold=0.35, minimum_iou_threshold=0.1,
                    lost_track_buffer=30, **options)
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
                    # Reserve 8 bits for the class, and never reuse IDs even when
                    # upstream counters restart after a long discontinuity.
                    identifier = (self.generation << 48) | (int(track) << 8) | (category+1)
                    results.append(Observation(identifier, (float((x1+x2)/2), float((y1+y2)/2)),
                                               float(score), category))
        return tuple(results)
