"""Live adapter: stream epochs and durable delivery around the shared engine."""
from dataclasses import replace
from typing import Callable

from .config import Config
from .engine import Engine, Step
from .live import Frame
from .outbox import EventOutbox


class StreamAnalytics:
    def __init__(self, stream: str, config: Config, outbox: EventOutbox,
                 detector: Callable | None = None, *, relinker: Callable | None = None):
        self.stream, self.config, self.outbox = stream, config, outbox
        self.engine = Engine(config, detector, relinker=relinker)
        self.epoch = None
        self.sequence = -1
        self.frames = self.gaps = 0
        self.last_step: Step | None = None

    @property
    def regions(self):
        return self.engine.regions

    @property
    def inferences(self):
        return self.engine.inferences

    def end_observation(self):
        """Close open visits when the stream stops or reconnects."""
        if self.epoch is None:
            return []
        return self.outbox.append_frame(self.stream, self.epoch, self.sequence+1,
                                        zones=self.engine.end_observation())

    def accept(self, frame: Frame):
        """Analyze one frame; return outbox cursors once its events are durable."""
        self.last_step = None
        if frame.stream_id != self.stream:
            raise ValueError("frame belongs to a different stream")
        if frame.epoch != self.epoch:
            if self.epoch is not None:
                if frame.epoch < self.epoch:
                    return []
                self.end_observation()
                self.engine.restart()
            self.epoch, self.sequence = frame.epoch, -1
        if frame.sequence <= self.sequence or (
                self.engine.stamp is not None and frame.pts_s <= self.engine.stamp):
            return []
        if self.sequence >= 0:
            self.gaps += frame.sequence-self.sequence-1
        first = self.sequence < 0
        step = self.engine.step(frame.sequence, frame.pts_s, frame.image,
                                discontinuity=frame.discontinuity and not first)
        self.sequence = frame.sequence
        cursors = self.outbox.append_frame(
            self.stream, frame.epoch, frame.sequence,
            tuple(replace(event, epoch=frame.epoch) for event in step.events), step.zone_events)
        self.frames += 1
        self.last_step = step
        return cursors
