"""The single analytics engine behind recorded jobs and live cameras.

Callers own decoding, persistence and rendering. The engine owns everything
that can change a count: sampling, class policy, tracking, relinking, line and
zone transitions, and occupancy. Feeding it the same (index, time, image)
sequence therefore yields the same events whichever path the frames came from.
"""
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import perf_counter_ns

from .box_tracking import BoxTracker
from .config import Config, Occupancy, suppress_duplicates
from .core import Counter, Event, Observation
from .scheduling import BudgetScheduler
from .tracking import Centroids
from .vehicle_tracking import group_enclosed_vehicles
from .video import Motion
from .zones import ZoneAnalytics, ZoneEvent


@dataclass(frozen=True)
class Step:
    events: list[Event]
    zone_events: tuple[ZoneEvent, ...]
    tracks: tuple[Observation, ...]
    boxes: dict[int, tuple[float, float, float, float]]
    occupancy: int | None
    sample: bool
    decision: str
    continuous: bool
    # (scheduling and detection, class filter, association, counting)
    stages_ns: tuple[int, int, int, int]


class Engine:
    def __init__(self, config: Config, detect: Callable | None = None, *,
                 relinker: Callable | None = None):
        """``detect(image)`` returns boxes; ``relinker()`` builds a fresh relinker."""
        if config.method != "motion" and detect is None:
            raise ValueError("box tracking needs a detector")
        if relinker is not None and config.method == "motion":
            raise ValueError("relinking needs box tracking")
        self.config, self.detect, self.build_relinker = config, detect, relinker
        self.counter = Counter(config.camera, tuple(g.geometry() for g in config.gates),
                               confirm_crossing=config.confirm_crossing)
        self.regions = ZoneAnalytics(tuple(zone.geometry() for zone in config.zones))
        for zone in config.zones:
            if zone.initially_empty:
                self.regions.reconcile(zone.name, set(), 0)
        self.occupancy = Occupancy(config.initial_occupancy, {g.name: g.entry for g in config.gates})
        self.max_gap = max(.5, 1.75/config.fps)
        # Trackers confirm on consecutive updates. Counting skipped frames as
        # misses means a fixed stride above one never confirms any track.
        self.sampled_clock = config.adaptive_measurement_clock or config.detect_every > 1
        self.index, self.stamp = -1, None
        self.inferences = 0
        self._reset_tracking()

    def _reset_tracking(self):
        cfg = self.config
        self.tracker = Centroids() if cfg.method == "motion" else BoxTracker(
            cfg.method, cfg.fps, anchor=cfg.anchor)
        self.relinker = self.build_relinker() if self.build_relinker else None
        self.motion = Motion() if cfg.method == "motion" else None
        self.scheduler = (BudgetScheduler(cfg.detector_budget_hz, self.counter.lines)
                          if cfg.detector_budget_hz is not None else None)
        self.measurement = 0

    def restart(self) -> tuple[ZoneEvent, ...]:
        """Start a new observation session: clocks restart and occupancy is unknown."""
        censored = self.end_observation()
        self.counter.reset()
        self.regions.last_time = -1.0
        self.occupancy.value = None
        self.index, self.stamp = -1, None
        self._reset_tracking()
        return censored

    def end_observation(self) -> tuple[ZoneEvent, ...]:
        return tuple(self.regions.end_observation())

    def step(self, index: int, stamp: float, image, *, discontinuity: bool = False,
             replay: Callable | None = None) -> Step:
        """Advance one source frame. ``replay()`` supplies cached boxes for it."""
        cfg = self.config
        if not isfinite(stamp):
            raise ValueError("invalid decoder timestamp")
        started = perf_counter_ns()
        if self.motion is not None:
            # The reach between frames was set on small video; keep it in proportion.
            self.tracker.radius = 16*max(1.0, image.shape[1]/640)
        continuous = self.stamp is None or (not discontinuity and stamp-self.stamp <= self.max_gap)
        if not continuous:
            self.counter.reset()
            self._reset_tracking()
        self.index, self.stamp = index, stamp
        sample, decision = (self.scheduler.visit(stamp, image) if self.scheduler is not None
                            else (index % cfg.detect_every == 0, "fixed"))
        # A replay row is consumed for every frame, sampled or not.
        cached = replay() if replay is not None else None
        detections = ()
        if sample:
            self.inferences += 1
            detections = (cached if replay is not None else
                          self.motion.detect(image) if self.motion is not None else self.detect(image))
        detected = perf_counter_ns()
        if self.motion is None:
            detections = tuple(box for box in detections if box.category in cfg.classes)
            if cfg.group_enclosed_vehicles:
                detections = group_enclosed_vehicles(detections)
            elif cfg.suppress_cross_class_vehicles:
                detections = suppress_duplicates(detections)
        filtered = perf_counter_ns()
        clock = self.measurement if self.sampled_clock else index
        if self.sampled_clock and not sample:
            tracks = ()
        elif self.motion is not None:
            tracks = self.tracker.update(clock, detections)
        else:
            rows = self.tracker.update_boxes(clock, detections)
            if self.relinker is not None:
                rows = self.relinker.update(clock, image, rows)
            tracks = self.tracker.observe(rows)
        self.measurement += sample
        if self.scheduler is not None and sample:
            self.scheduler.tracks = tracks
        tracked = perf_counter_ns()
        # Skipped frames carry no evidence, so they must not clear a pending crossing.
        events = self.counter.update(index, stamp, tracks, observed_frame=sample)
        occupied = self.occupancy.update(events, continuous)
        zone_events = tuple(self.regions.update(stamp, tracks, continuous=continuous))
        counted = perf_counter_ns()
        return Step(events, zone_events, tracks, getattr(self.tracker, "last_boxes", {}) if tracks else {},
                    occupied, sample, decision, continuous,
                    (detected-started, filtered-detected, tracked-filtered, counted-tracked))
