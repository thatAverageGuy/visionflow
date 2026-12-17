"""Per-stream CPU analytics and durable event delivery."""
from dataclasses import replace
from typing import Callable

from .box_tracking import BoxTracker
from .core import Counter
from .live import Frame
from .outbox import EventOutbox
from .pipeline import Config, suppress_duplicates
from .scheduling import BudgetScheduler
from .tracking import Centroids
from .vehicle_tracking import group_enclosed_vehicles
from .video import Motion
from .zones import ZoneAnalytics


class StreamAnalytics:
    def __init__(self, stream: str, config: Config, outbox: EventOutbox,
                 detector: Callable | None = None):
        self.stream, self.config, self.outbox = stream, config, outbox
        if config.method != "motion" and detector is None:
            raise ValueError("box tracking needs a CPU detector")
        self.detector = detector
        self.epoch = None
        self.sequence = -1
        self.frames = self.gaps = self.inferences = 0

    def reset(self, epoch):
        cfg=self.config
        self.tracker=Centroids() if cfg.method=="motion" else BoxTracker(cfg.method,cfg.fps)
        self.counter=Counter(cfg.camera,tuple(g.geometry() for g in cfg.gates),
                             confirm_crossing=cfg.confirm_crossing)
        self.regions=ZoneAnalytics(tuple(zone.geometry() for zone in cfg.zones))
        self.motion=Motion() if cfg.method=="motion" else None
        self.scheduler=(BudgetScheduler(cfg.detector_budget_hz,self.counter.lines)
                        if cfg.detector_budget_hz is not None else None)
        if self.epoch is None:
            for zone in cfg.zones:
                if zone.initially_empty:
                    self.regions.reconcile(zone.name,set(),0)
        self.epoch, self.sequence, self.pts_s=epoch,-1,None
        self.measurement_index=0

    def end_observation(self):
        if self.epoch is not None:
            self.outbox.append_frame(self.stream,self.epoch,self.sequence+1,
                                     zones=tuple(self.regions.end_observation()))

    def accept(self, frame: Frame):
        if frame.stream_id != self.stream:
            raise ValueError("frame belongs to a different stream")
        if frame.epoch != self.epoch:
            if self.epoch is not None and frame.epoch < self.epoch:
                return []
            self.end_observation()
            self.reset(frame.epoch)
        if frame.sequence <= self.sequence or self.pts_s is not None and frame.pts_s <= self.pts_s:
            return []
        max_gap=max(.5,1.75/self.config.fps)
        continuous=(self.pts_s is None or (not frame.discontinuity and frame.pts_s-self.pts_s<=max_gap))
        if self.sequence >= 0:
            self.gaps += frame.sequence-self.sequence-1
        if not continuous:
            self.counter.reset()
            self.tracker.reset()
            self.measurement_index=0
            if self.motion is not None:
                self.motion=Motion()
            if self.scheduler is not None:
                self.scheduler=BudgetScheduler(self.config.detector_budget_hz,self.counter.lines)
        self.sequence, self.pts_s=frame.sequence,frame.pts_s
        sample=(self.scheduler.visit(frame.pts_s,frame.image)[0] if self.scheduler else
                frame.sequence % self.config.detect_every == 0)
        detections=()
        if sample:
            self.inferences+=1
            if self.motion is not None:
                detections=self.motion.detect(frame.image)
            else:
                detections=tuple(box for box in self.detector(frame.image)
                                 if box.category in self.config.classes)
                if self.config.group_enclosed_vehicles:
                    detections=group_enclosed_vehicles(detections)
                elif self.config.suppress_cross_class_vehicles:
                    detections=suppress_duplicates(detections)
        if self.config.adaptive_measurement_clock:
            tracks=self.tracker.update(self.measurement_index,detections) if sample else ()
            self.measurement_index+=sample
        else:
            tracks=self.tracker.update(frame.sequence,detections)
        if self.scheduler and sample:
            self.scheduler.tracks=tracks
        zones=self.regions.update(frame.pts_s, tracks, continuous=continuous)
        events=self.counter.update(frame.sequence,frame.pts_s,tracks,observed_frame=sample)
        cursors=self.outbox.append_frame(self.stream,frame.epoch,frame.sequence,
                                        tuple(replace(event,epoch=frame.epoch) for event in events),
                                        tuple(zones))
        self.frames+=1
        return cursors
