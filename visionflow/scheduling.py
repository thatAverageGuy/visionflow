"""CPU inference admission based on source time and gate risk."""
import cv2

from .core import Line, Observation


class BudgetScheduler:
    """A two-token bucket with priority decisions and a periodic heartbeat."""

    def __init__(self, rate: float, gates: tuple[Line, ...], *, heartbeat_s: float = .4,
                 near_gate_px: float = 24, motion_threshold: float = 4):
        self.rate = rate
        self.gates = gates
        self.heartbeat_s = heartbeat_s
        self.near_gate_px = near_gate_px
        self.motion_threshold = motion_threshold
        self.previous_time: float | None = None
        self.last_inference: float | None = None
        self.previous_thumb = None
        self.credit = 1.0
        self.tracks: tuple[Observation, ...] = ()

    def visit(self, timestamp, image):
        thumb = cv2.cvtColor(cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
        motion = (self.previous_thumb is not None
                  and cv2.mean(cv2.absdiff(thumb, self.previous_thumb))[0] >= self.motion_threshold)
        self.previous_thumb = thumb
        if self.previous_time is not None:
            self.credit = min(self.capacity, self.credit + (timestamp-self.previous_time)*self.rate)
        self.previous_time = timestamp
        heartbeat = self.last_inference is None or timestamp-self.last_inference >= self.heartbeat_s-1e-9
        near = any(abs(distance) <= self.near_gate_px and -.05 <= fraction <= 1.05
                   for track in self.tracks for gate in self.gates
                   for distance, fraction in (gate.project(track.point),))
        reason = "heartbeat" if heartbeat else "gate" if near else "motion" if motion else None
        if self.credit < 1-1e-9:
            return False, "budget"
        if reason is None:
            return False, "idle"
        self.credit -= 1
        self.last_inference = timestamp
        return True, reason

    capacity = 2.0
