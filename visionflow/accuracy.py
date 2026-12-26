"""How far a count can be trusted on one camera, measured on that camera.

An operator labels the crossings in a short sample; these functions compare the
labels with the system's events. Every rate carries its interval and event
count, because a perfect score on five crossings says almost nothing. The
module does no I/O, so recorded jobs, live cameras and tests share it.
"""
from collections import Counter as Tally, defaultdict
from dataclasses import dataclass, field
from math import ceil, floor, isfinite, sqrt
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Config
from .engine import Step

Z95 = 1.959963984540054
# Fewest labelled crossings that earn a verdict. A perfect 5/5 only
# shows recall above 56%; 20/20 shows it above 83%, so 20 is a round number at
# which a perfect result clears RELIABLE_FLOOR. One miss at 20 does not.
MIN_EVENTS = 20
# Floors for the *lower* interval bounds of recall and precision. They are
# product policy, not statistics: at worst one crossing in five wrong, or two in five.
RELIABLE_FLOOR = .8
CAUTION_FLOOR = .6
INSUFFICIENT, RELIABLE, CAUTION, UNRELIABLE = (
    "insufficient evidence", "reliable", "usable with caution", "not reliable")
REVIEWERS = {"ai": "an AI reviewer (not checked by a person)", "person": "a person"}


def _channels(events) -> dict[tuple[str, str], list[int]]:
    channels = defaultdict(list)
    for index, event in enumerate(events):
        time = event["time"]
        if isinstance(time, bool) or not isinstance(time, (int, float)) or not isfinite(time):
            raise ValueError("crossing times must be finite seconds")
        channels[event["line"], event["direction"]].append(index)
    return channels


def _assign(truth: list[tuple[float, int]], predicted: list[tuple[float, int]], tolerance: float):
    """Most pairs first, then the smallest total offset, so each miss links to the right moment."""
    if not truth or not predicted:
        return
    cost = np.abs(np.subtract.outer([t for t, _ in truth], [p for p, _ in predicted]))
    # Dearer than any full set of allowed pairs, so a pair is never given up for timing.
    forbidden = (min(cost.shape)+1)*(tolerance+1)
    for row, column in zip(*linear_sum_assignment(np.where(cost <= tolerance, cost, forbidden))):
        if cost[row, column] <= tolerance:
            yield truth[row][1], predicted[column][1]


def match_crossings(truth: list[dict], predicted: list[dict], tolerance: float) -> dict:
    """Pair labels and events one to one per line and direction.

    ``truth`` and ``predicted`` indices refer to the input lists. Categories are
    reported but not compared: a van labelled as a car is still one crossing.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite nonnegative number")
    labels, events = _channels(truth), _channels(predicted)
    matched = []
    for line, direction in sorted(labels.keys() | events.keys()):
        rows = sorted([(truth[i]["time"], 0, i) for i in labels.get((line, direction), ())]
                      + [(predicted[i]["time"], 1, i) for i in events.get((line, direction), ())])
        # No pair can span a silence longer than the tolerance. Solving each
        # burst alone keeps a long sample from needing one huge matrix.
        burst = ([], [])
        for position, (time, side, index) in enumerate(rows):
            burst[side].append((time, index))
            if position+1 == len(rows) or rows[position+1][0]-time > tolerance:
                matched += [dict(line=line, direction=direction, truth=t, predicted=p,
                                 time=truth[t]["time"],
                                 offset_s=predicted[p]["time"]-truth[t]["time"])
                            for t, p in _assign(*burst, tolerance)]
                burst = ([], [])
    matched.sort(key=lambda pair: (pair["time"], pair["truth"]))
    used = {pair["truth"] for pair in matched}, {pair["predicted"] for pair in matched}

    def rest(rows, taken):
        return sorted((dict(index=i, line=e["line"], direction=e["direction"], time=e["time"],
                            category=e.get("category")) for i, e in enumerate(rows) if i not in taken),
                      key=lambda row: (row["time"], row["index"]))
    return dict(matched=matched, missed=rest(truth, used[0]), extra=rest(predicted, used[1]))


def wilson(successes: int, total: int) -> tuple[float, float] | None:
    """95% interval that stays honest for small samples and for 0% or 100%."""
    if not 0 <= successes <= total:
        raise ValueError("successes must lie between zero and the total")
    if not total:
        return None
    rate, square = successes/total, Z95*Z95/total
    centre = rate+square/2
    spread = Z95*sqrt(rate*(1-rate)/total+square/(4*total))
    return (0.0 if successes == 0 else (centre-spread)/(1+square),
            1.0 if successes == total else (centre+spread)/(1+square))


def _rate(successes: int, total: int) -> dict:
    interval = wilson(successes, total)
    return dict(value=successes/total if total else None, low=interval[0] if interval else None,
                high=interval[1] if interval else None, events=total)


def _verdict(row: dict) -> str:
    if row["truth"] < MIN_EVENTS:
        return INSUFFICIENT
    # Enough labels but nothing counted is a failure, not missing evidence.
    if not row["predicted"]:
        return UNRELIABLE
    low = min(row["recall"]["low"], row["precision"]["low"])
    return RELIABLE if low >= RELIABLE_FLOOR else CAUTION if low >= CAUTION_FLOOR else UNRELIABLE


def _score(truth: int, predicted: int, offsets: list[float]) -> dict:
    matched = len(offsets)
    row = dict(truth=truth, predicted=predicted, matched=matched, missed=truth-matched,
               extra=predicted-matched, recall=_rate(matched, truth),
               precision=_rate(matched, predicted), count_error=predicted-truth,
               median_offset_s=float(median(offsets)) if offsets else None,
               p95_abs_offset_s=float(np.percentile(np.abs(offsets), 95)) if offsets else None)
    return row | {"verdict": _verdict(row)}


def _summary(overall: dict, reviewer: str, seconds: float, weak: list[str], setup: list[dict]) -> str:
    n = overall["truth"]
    head = (f"Based on {n} crossing{'' if n == 1 else 's'} labelled by {REVIEWERS[reviewer]} "
            f"in {seconds/60:.1f} minutes of video, ")
    if overall["verdict"] == INSUFFICIENT:
        body = (f"there is not enough evidence to judge this camera: the system matched "
                f"{overall['matched']} of {n}, with {overall['extra']} extra, and at least "
                f"{MIN_EVENTS} labelled crossings are needed.")
    else:
        verdict = {RELIABLE: "the count is reliable", CAUTION: "the count is usable with caution",
                   UNRELIABLE: "the count is not reliable enough to use"}[overall["verdict"]]
        body = (f"{verdict}: the system matched {overall['matched']} and missed {overall['missed']}, "
                f"with {overall['extra']} extra; the true share it finds could be as low as "
                f"{floor(100*overall['recall']['low'])}%")
        body += (f", and the share of its counts that are real as low as "
                 f"{floor(100*overall['precision']['low'])}%." if overall["predicted"] else ".")
    if weak:
        body += f" Results are clearly weaker for {', '.join(weak)}."
    if setup:
        body += f" The setup check raised {len(setup)} warning{'' if len(setup) == 1 else 's'}."
    return head+body


def accuracy_report(truth: list[dict], predicted: list[dict], *, tolerance: float = 1.0,
                    reviewed_seconds: float, reviewer: str, setup: list[dict] | None = None) -> dict:
    """Score one labelled sample. Pass only events from inside the reviewed window.

    The verdict uses interval lower bounds. A line and direction that is
    demonstrably below the reliable floor also caps the overall verdict, because
    a busy good direction would otherwise hide it.
    """
    if reviewer not in REVIEWERS:
        raise ValueError("reviewer must be ai or person")
    if not isfinite(reviewed_seconds) or reviewed_seconds <= 0:
        raise ValueError("reviewed_seconds must be positive")
    matches = match_crossings(truth, predicted, tolerance)
    labels, events = _channels(truth), _channels(predicted)
    offsets = defaultdict(list)
    for pair in matches["matched"]:
        offsets[pair["line"], pair["direction"]].append(pair["offset_s"])
    channels = [dict(line=line, direction=direction,
                     **_score(len(labels.get((line, direction), ())), len(events.get((line, direction), ())),
                              offsets[line, direction]))
                for line, direction in sorted(labels.keys() | events.keys())]
    overall = _score(len(truth), len(predicted), [pair["offset_s"] for pair in matches["matched"]])
    weak = [f"{row['line']} ({row['direction'].replace('_', ' ')})" for row in channels
            if any(row[rate]["events"] and row[rate]["high"] < RELIABLE_FLOOR
                   for rate in ("recall", "precision"))]
    if weak and overall["verdict"] == RELIABLE:
        overall["verdict"] = CAUTION
    setup = list(setup or ())
    return dict(schema="visionflow.accuracy/v1", reviewer=reviewer,
                labels=f"labelled by {REVIEWERS[reviewer]}", reviewed_seconds=reviewed_seconds,
                tolerance_s=tolerance, verdict=overall["verdict"],
                summary=_summary(overall, reviewer, reviewed_seconds, weak, setup),
                thresholds=dict(min_events=MIN_EVENTS, reliable_low=RELIABLE_FLOOR,
                                caution_low=CAUTION_FLOOR, confidence=.95),
                overall=overall, by_line_and_direction=channels, **matches, setup=setup)


# Setup checks. Sizes are heights after scaling to the detector input: YOLOX's
# finest grid is 8 px, so a 24 px person is three cells tall and about one wide.
SMALL_PX = 24
SMALL_SHARE, SMALL_SHARE_HIGH = .25, .5
# "At the line" means within half the object's own height, which tracks
# perspective where a fixed pixel distance would not.
REACH = .5
# People in view at once, and the share of them at least OVERLAP covered by
# another person. Development scenes that count well hold about six people.
CROWD_PEOPLE, CROWD_OVERLAP_SHARE, OVERLAP = 15, .25, .3
# Judged on a share of frames, so that a rush hour shows on a quiet camera.
CROWD_FRAMES = .1
# Development lines that count well sit at 0-6% of tracks, poor ones at 44-60%.
BROKEN_SHARE = .3
# Below these numbers of tracks a share is noise, so say so instead.
MIN_TRACKS, MIN_LINE_TRACKS = 10, 5
MAX_ACTIVE = 2048


@dataclass
class _Track:
    seen: int
    # line name -> (distance, scaled height) at the closest approach
    nearest: dict[str, tuple[float, float | None]] = field(default_factory=dict)
    # lines the track is at now, and lines where it has already begun or ended
    at: set[str] = field(default_factory=set)
    broken: set[str] = field(default_factory=set)


class SetupMonitor:
    """Notice, from tracks alone, a setup that cannot give a trustworthy count.

    It needs no labels, so it can warn before anyone spends time labelling.
    Memory is bounded: finished tracks become small totals, and only recent
    tracks are held. It sees only what the detector found, so objects too small
    to be detected at all are invisible to it and quiet is not proof of quality.
    """

    def __init__(self, config: Config, width: int, height: int, *, input_size: int = 640):
        if width <= 0 or height <= 0 or input_size <= 0:
            raise ValueError("frame and detector sizes must be positive")
        self.lines = tuple(gate.geometry() for gate in config.gates)
        self.scale, self.input_size = input_size/max(width, height), input_size
        self.default_reach = .02*height
        # The trackers hold a lost track for about one second of updates and the
        # relinker for three. Until then a silent track has not ended.
        self.patience = ceil(config.fps*(3 if config.relink else 1))+1
        # Objects already in view when tracking (re)starts did not begin there.
        self.grace = max(3, ceil(config.fps/2))
        self.samples = self.since_start = self.tracks = 0
        self.active: dict[int, _Track] = {}
        self.reached, self.broken = Tally(), Tally()
        self.sized, self.small = Tally(), Tally()
        self.heights = {line.name: Tally() for line in self.lines}
        self.people, self.crowded = Tally(), 0
        self.person_frames = self.overlapped = 0

    def observe(self, step: Step) -> None:
        # A gap resets the trackers even on an unsampled frame, and ids restart.
        if not step.continuous:
            for track in self.active.values():
                self._close(track, ended=False)
            self.active.clear()
            self.since_start = 0
        if not step.sample:
            return
        self.samples += 1
        self.since_start += 1
        for identifier in [key for key, track in self.active.items()
                           if self.samples-track.seen > self.patience]:
            self._close(self.active.pop(identifier), ended=True)
        for observation in step.tracks:
            self._follow(observation, step.boxes.get(observation.track))
        self._crowd([step.boxes[o.track] for o in step.tracks if o.category == 0 and o.track in step.boxes])

    def _follow(self, observation, box) -> None:
        track, new = self.active.get(observation.track), False
        if track is None:
            if len(self.active) >= MAX_ACTIVE:
                return
            track = self.active[observation.track] = _Track(self.samples)
            self.tracks += 1
            new = self.since_start > self.grace
        track.seen = self.samples
        track.at = set()
        height = box[3]-box[1] if box is not None else None
        reach = REACH*height if height is not None else self.default_reach
        for line in self.lines:
            distance, along = line.project(observation.point)
            if abs(distance) > max(reach, line.deadband) or not 0 <= along <= 1:
                continue
            track.at.add(line.name)
            previous = track.nearest.get(line.name)
            if previous is None:
                self.reached[line.name] += 1
            if previous is None or abs(distance) < previous[0]:
                track.nearest[line.name] = abs(distance), None if height is None else height*self.scale
        if new:
            self._break(track)

    def _break(self, track: _Track) -> None:
        """Count a track once per line, however often it starts or stops there."""
        self.broken.update(track.at-track.broken)
        track.broken |= track.at

    def _close(self, track: _Track, *, ended: bool) -> None:
        if ended:
            self._break(track)
        for name, (_, height) in track.nearest.items():
            if height is not None:
                self._size(name, height, self.sized, self.small, self.heights[name])

    def _size(self, name, height, sized, small, heights) -> None:
        sized[name] += 1
        small[name] += height < SMALL_PX
        heights[min(int(height), self.input_size)] += 1

    def _crowd(self, boxes) -> None:
        count = len(boxes)
        self.people[min(count, MAX_ACTIVE)] += 1
        self.person_frames += count
        if count < 2:
            return
        b = np.asarray(boxes, dtype=float)
        size = (np.minimum(b[:, None, 2:], b[:, 2:])-np.maximum(b[:, None, :2], b[:, :2])).clip(0)
        shared = size.prod(axis=2)
        np.fill_diagonal(shared, 0)
        area = (b[:, 2:]-b[:, :2]).prod(axis=1).clip(1e-9)
        covered = int((shared.max(axis=1)/area >= OVERLAP).sum())
        self.overlapped += covered
        self.crowded += count >= CROWD_PEOPLE and covered/count >= CROWD_OVERLAP_SHARE

    def measurements(self) -> dict:
        """The numbers behind the warnings, also when nothing is wrong."""
        lines = {}
        for line in self.lines:
            name = line.name
            sized, small, heights = Tally(self.sized), Tally(self.small), Tally(self.heights[name])
            for track in self.active.values():
                if name in track.nearest and track.nearest[name][1] is not None:
                    self._size(name, track.nearest[name][1], sized, small, heights)
            reached = self.reached[name]
            lines[name] = dict(
                tracks_reaching=reached, tracks_measured=sized[name],
                median_height_px=_middle(heights),
                small_share=small[name]/sized[name] if sized[name] else None,
                tracks_broken=self.broken[name],
                broken_share=self.broken[name]/reached if reached else None)
        return dict(sampled_frames=self.samples, tracks=self.tracks,
                    median_people=_middle(self.people), peak_people=max(self.people, default=None),
                    overlap_share=self.overlapped/self.person_frames if self.person_frames else None,
                    crowded_share=self.crowded/self.samples if self.samples else None, lines=lines)

    def warnings(self) -> list[dict]:
        found, measured = [], self.measurements()

        def warn(code, severity, place, message, **evidence):
            found.append(dict(code=code, severity=severity, place=place, message=message, evidence=evidence))

        quiet = self.tracks < MIN_TRACKS
        if quiet:
            warn("little_traffic", "medium", "camera",
                 f"Only {self.tracks} moving object{' was' if self.tracks == 1 else 's were'} seen, too few to "
                 "judge this setup. Use a longer or busier sample, and check that the camera sees the walkway "
                 "or road.", tracks=self.tracks, sampled_frames=self.samples, min_tracks=MIN_TRACKS)
        if self.samples and measured["crowded_share"] >= CROWD_FRAMES:
            warn("dense_crowd", "high", "camera",
                 f"This view is crowded: up to {measured['peak_people']} people at once, often hiding each "
                 "other, so many crossings will be missed. Mount the camera higher and looking down, or cover "
                 "a narrower entrance.", median_people=measured["median_people"],
                 peak_people=measured["peak_people"], overlap_share=measured["overlap_share"],
                 crowded_share=measured["crowded_share"], people_threshold=CROWD_PEOPLE,
                 overlap_share_threshold=CROWD_OVERLAP_SHARE, crowded_share_threshold=CROWD_FRAMES)
        for name, row in measured["lines"].items():
            if row["tracks_reaching"] < MIN_LINE_TRACKS:
                if not quiet:
                    warn("little_traffic", "low", name,
                         f"Only {row['tracks_reaching']} of {self.tracks} tracked objects came near line '{name}', "
                         "too few to judge it. Move the line across the path people or vehicles take, or use a "
                         "longer sample.", tracks_reaching=row["tracks_reaching"], tracks=self.tracks,
                         min_tracks=MIN_LINE_TRACKS)
                continue
            if row["tracks_measured"] >= MIN_LINE_TRACKS and row["small_share"] >= SMALL_SHARE:
                warn("small_at_line", "high" if row["small_share"] >= SMALL_SHARE_HIGH else "medium", name,
                     f"{row['small_share']:.0%} of the objects reaching line '{name}' are too small to detect "
                     "reliably there. Move the line closer to the camera, away from the horizon, or zoom in.",
                     small_share=row["small_share"], median_height_px=row["median_height_px"],
                     tracks_measured=row["tracks_measured"], small_px_threshold=SMALL_PX,
                     share_threshold=SMALL_SHARE, detector_input_px=self.input_size)
            if row["broken_share"] >= BROKEN_SHARE:
                warn("tracks_break_at_line", "high", name,
                     f"{row['tracks_broken']} of {row['tracks_reaching']} objects reaching line '{name}' appear or "
                     "vanish right at it, so their crossings cannot be confirmed. Move the line away from doors, "
                     "pillars, the horizon and the edge of the picture, so that objects are visible on both sides.",
                     tracks_broken=row["tracks_broken"], tracks_reaching=row["tracks_reaching"],
                     broken_share=row["broken_share"], share_threshold=BROKEN_SHARE)
        return found


def _middle(histogram: Tally) -> int | None:
    """Lower median of a value histogram."""
    rank = (sum(histogram.values())+1)//2
    for value in sorted(histogram):
        rank -= histogram[value]
        if rank <= 0:
            return value
    return None
