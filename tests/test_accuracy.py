import json
import random

import numpy as np
import pytest

from tools.track_mot import match_events
from visionflow import accuracy
from visionflow.accuracy import (CAUTION, INSUFFICIENT, RELIABLE, UNRELIABLE, SetupMonitor,
                                 accuracy_report, match_crossings, wilson)
from visionflow.box_tracking import BoxTracker
from visionflow.cache import Box
from visionflow.config import Config
from visionflow.core import Observation
from visionflow.engine import Engine, Step

IN, OUT = "negative_to_positive", "positive_to_negative"


def crossings(*times, line="door", direction=IN):
    return [dict(line=line, direction=direction, time=float(t)) for t in times]


def report(truth, predicted, **options):
    return accuracy_report(truth, predicted, **dict(reviewed_seconds=600, reviewer="person") | options)


# Matching

def test_match_links_misses_and_extras_to_the_input_rows():
    truth = crossings(9, 1, 5)
    predicted = crossings(1.2, 30)+crossings(5, direction=OUT)+crossings(9, line="gate")
    result = match_crossings(truth, predicted, 1.0)
    pair, = result["matched"]
    assert (pair["truth"], pair["predicted"]) == (1, 0) and pair["offset_s"] == pytest.approx(.2)
    assert [(row["index"], row["time"]) for row in result["missed"]] == [(2, 5), (0, 9)]
    assert [row["index"] for row in result["extra"]] == [2, 3, 1]


def test_match_prefers_more_pairs_and_then_closer_ones():
    # Pairing 1.0 with its nearest event (1.9) would strand 2.5.
    result = match_crossings(crossings(1, 2.5), crossings(.1, 1.9), 1.0)
    assert [(p["truth"], p["predicted"]) for p in result["matched"]] == [(0, 0), (1, 1)]
    result = match_crossings(crossings(1, 1.5), crossings(1.45), 1.0)
    assert [p["truth"] for p in result["matched"]] == [1]


def test_match_boundary_empty_and_invalid():
    assert len(match_crossings(crossings(1), crossings(2), 1.0)["matched"]) == 1
    assert not match_crossings(crossings(1), crossings(2.01), 1.0)["matched"]
    assert match_crossings([], [], 1.0) == dict(matched=[], missed=[], extra=[])
    for tolerance in (-1, float("nan")):
        with pytest.raises(ValueError):
            match_crossings([], [], tolerance)
    with pytest.raises(ValueError):
        match_crossings(crossings(float("nan")), [], 1.0)


def test_match_agrees_with_the_evaluation_matcher():
    rng = random.Random(7)
    for _ in range(300):
        tolerance = rng.choice([0, .3, 1.0, 2.0])

        def sample():
            # A coarse grid makes ties and exact-tolerance pairs common.
            return [dict(line=rng.choice("ab"), direction=rng.choice([IN, OUT]),
                         time=rng.randrange(40)/4) for _ in range(rng.randrange(25))]
        truth, predicted = sample(), sample()
        result, expected = match_crossings(truth, predicted, tolerance), match_events(truth, predicted, tolerance)
        for key, row in expected.items():
            line, direction = key.split("/")
            for kind in ("matched", "missed", "extra"):
                assert sum((r["line"], r["direction"]) == (line, direction) for r in result[kind]) == row[kind]
        assert len({p["truth"] for p in result["matched"]}) == len(result["matched"])
        assert len({p["predicted"] for p in result["matched"]}) == len(result["matched"])
        for p in result["matched"]:
            a, b = truth[p["truth"]], predicted[p["predicted"]]
            assert (a["line"], a["direction"]) == (b["line"], b["direction"])
            assert abs(a["time"]-b["time"]) <= tolerance


# Report

def test_wilson_known_values():
    # Newcombe (1998), table I.
    assert wilson(81, 263) == pytest.approx((.2553, .3662), abs=1e-4)
    assert wilson(15, 148) == pytest.approx((.0624, .1605), abs=1e-4)
    assert wilson(0, 20) == pytest.approx((0, .1611), abs=1e-4)
    assert wilson(1, 29) == pytest.approx((.0061, .1718), abs=1e-4)
    assert wilson(5, 5)[1] == 1 and wilson(0, 0) is None
    with pytest.raises(ValueError):
        wilson(3, 2)


def test_zero_denominators_are_unknown_not_perfect():
    empty = report([], [])
    assert empty["verdict"] == INSUFFICIENT and empty["overall"]["median_offset_s"] is None
    for rate in ("recall", "precision"):
        assert empty["overall"][rate] == dict(value=None, low=None, high=None, events=0)
    assert "0 crossings" in empty["summary"]
    extras = report([], crossings(*range(30)))["overall"]
    assert extras["recall"]["value"] is None and extras["precision"]["value"] == 0
    silent = report(crossings(*range(0, 90, 3)), [])
    assert silent["overall"]["precision"]["value"] is None and silent["verdict"] == UNRELIABLE


@pytest.mark.parametrize("total,missed,verdict", [
    (5, 0, INSUFFICIENT), (19, 0, INSUFFICIENT), (20, 0, RELIABLE), (20, 1, CAUTION),
    (100, 5, RELIABLE), (100, 25, CAUTION), (100, 35, UNRELIABLE)])
def test_verdict_uses_interval_floors(total, missed, verdict):
    times = [10*i for i in range(total)]
    result = report(crossings(*times), crossings(*times[missed:]))
    assert result["verdict"] == result["overall"]["verdict"] == verdict
    assert f"{total} crossings" in result["summary"]


def test_extras_alone_lower_the_verdict():
    times = [10*i for i in range(40)]
    result = report(crossings(*times), crossings(*times, *[t+5 for t in times]))
    assert result["overall"]["count_error"] == 40 and result["verdict"] == UNRELIABLE


def test_busy_direction_cannot_hide_a_failing_one():
    times = [10*i for i in range(300)]
    result = report(crossings(*times)+crossings(*range(6), direction=OUT), crossings(*times))
    assert result["overall"]["recall"]["low"] > .9 and result["verdict"] == CAUTION
    assert "door (positive to negative)" in result["summary"]


def test_report_offsets_provenance_and_setup():
    setup = [dict(code="dense_crowd")]
    result = report(crossings(1, 5, 9), crossings(1.1, 4.8, 9.3), reviewer="ai", setup=setup)
    assert result["schema"] == "visionflow.accuracy/v1" and result["setup"] == setup
    assert result["overall"]["median_offset_s"] == pytest.approx(.1)
    assert result["overall"]["p95_abs_offset_s"] == pytest.approx(.29)
    assert result["reviewer"] == "ai" and "AI reviewer (not checked by a person)" in result["summary"]
    assert "1 warning." in result["summary"]
    json.dumps(result, allow_nan=False)
    for bad in (dict(reviewer="human"), dict(reviewed_seconds=0)):
        with pytest.raises(ValueError):
            report([], [], **bad)


# Setup checks

def config(**options):
    return Config(**dict(camera="cam", method="bytetrack", fps=10, anchor="bottom",
                         gates=[dict(name="door", start=(500, 0), end=(500, 1000))]) | options)


def step(boxes, *, sample=True, continuous=True, category=0):
    tracks = tuple(Observation(i, ((b[0]+b[2])/2, b[3]), 1.0, category) for i, b in boxes.items())
    return Step([], (), tracks if sample else (), boxes if sample and tracks else {}, None, sample,
                "fixed", continuous, (0, 0, 0, 0))


def walkers(count=20, height=200, start=100, stop=900, stride=1):
    """People crossing one after another, two in view at a time."""
    walk, gap = 40, 20
    for frame in range(count*gap+walk):
        boxes = {}
        for i in range(count):
            age = frame-i*gap
            if 0 <= age < walk:
                x = start+(stop-start)*age/(walk-1)
                boxes[i] = (x-height/5, 600.0-height, x+height/5, 600.0)
        yield step(boxes, sample=frame % stride == 0)
    for frame in range(40):
        yield step({}, sample=frame % stride == 0)


def watch(steps, width=1000, height=1000, **options):
    monitor = SetupMonitor(config(**options), width, height)
    for item in steps:
        monitor.observe(item)
    return monitor


def codes(monitor):
    return [(w["code"], w["place"]) for w in monitor.warnings()]


def test_good_setup_is_quiet_at_full_cadence_and_strided():
    for stride in (1, 2, 4):
        monitor = watch(walkers(stride=stride), detect_every=stride)
        assert monitor.warnings() == []
        row = monitor.measurements()["lines"]["door"]
        assert row["tracks_reaching"] == row["tracks_measured"] == 20 and row["tracks_broken"] == 0
        assert row["median_height_px"] == 128


def test_small_objects_at_the_line():
    warning, = watch(walkers(height=30)).warnings()
    assert (warning["code"], warning["severity"], warning["place"]) == ("small_at_line", "high", "door")
    assert warning["evidence"]["median_height_px"] == 19
    assert warning["evidence"]["small_px_threshold"] == accuracy.SMALL_PX
    # The same boxes are large enough when the detector sees more pixels.
    monitor = SetupMonitor(config(), 1000, 1000, input_size=960)
    for item in walkers(height=30):
        monitor.observe(item)
    assert monitor.warnings() == []


def test_size_is_judged_at_the_line_not_elsewhere():
    def approaching():
        for i in range(12):
            for frame in range(20):
                x, h = 100+42*frame, 20+12*frame
                yield step({i: (x-5, 600-h, x+5, 600)})
    assert ("small_at_line", "door") not in codes(watch(approaching()))


def test_tracks_ending_and_beginning_at_the_line():
    for start, stop in ((100, 495), (505, 900)):
        monitor = watch(walkers(start=start, stop=stop))
        warning, = monitor.warnings()
        assert warning["code"] == "tracks_break_at_line"
        # The first walker is in view when tracking starts, so its beginning is unknown.
        assert warning["evidence"]["tracks_broken"] == (20 if stop == 495 else 19)


def test_restart_does_not_look_like_tracks_breaking():
    monitor = SetupMonitor(config(), 1000, 1000)
    at_line = (480, 400, 520, 600)
    for _ in range(12):
        # The gap can fall on an unsampled frame, and ids then restart from zero.
        monitor.observe(step({}, sample=False, continuous=False))
        for _ in range(5):
            monitor.observe(step({0: at_line}))
    row = monitor.measurements()["lines"]["door"]
    assert row["tracks_reaching"] == 12 and row["tracks_broken"] == 0


def test_short_occlusion_is_not_an_ending():
    monitor = SetupMonitor(config(), 1000, 1000)
    for frame in range(30):
        monitor.observe(step({} if 10 <= frame < 18 else {0: (480, 400, 520, 600)}))
    assert monitor.tracks == 1 and monitor.measurements()["lines"]["door"]["tracks_broken"] == 0


def crowd(people, spacing, category=0):
    for _ in range(50):
        yield step({i: (i*spacing, 100, i*spacing+40, 200) for i in range(people)}, category=category)


def test_dense_crowd_needs_people_who_are_many_and_overlapping():
    warning = next(w for w in watch(crowd(20, 20)).warnings() if w["code"] == "dense_crowd")
    assert warning["evidence"]["median_people"] == 20 and warning["evidence"]["overlap_share"] == 1
    for quiet in (crowd(20, 45), crowd(10, 20), crowd(20, 20, category=2)):
        assert ("dense_crowd", "camera") not in codes(watch(quiet))


def test_little_traffic_for_camera_and_line():
    assert codes(SetupMonitor(config(), 1000, 1000)) == [("little_traffic", "camera")]
    assert codes(watch(walkers(count=3))) == [("little_traffic", "camera")]
    assert codes(watch(walkers(stop=300))) == [("little_traffic", "door")]


def test_memory_is_bounded():
    monitor = SetupMonitor(config(), 1000, 1000)
    for index in range(3000):
        monitor.observe(step({index: (480, 400, 520, 600)}))
    assert len(monitor.active) <= monitor.patience+1 and monitor.tracks == 3000
    monitor = SetupMonitor(config(), 1000, 1000)
    monitor.observe(step({i: (0, 0, 1, 1) for i in range(accuracy.MAX_ACTIVE+10)}))
    assert len(monitor.active) == accuracy.MAX_ACTIVE


def test_monitor_follows_real_engine_steps():
    settings = config(detect_every=2, classes={0})
    frame = {"n": 0}

    def detect(_):
        n, boxes = frame["n"], []
        for i in range(12):
            age = n-i*30
            if 0 <= age < 80:
                boxes.append(Box(100+10*age-40, 400, 80, 200, .9, 0))
        return tuple(boxes)
    engine, monitor = Engine(settings, detect), SetupMonitor(settings, 1000, 1000)
    assert isinstance(engine.tracker, BoxTracker)
    image, counted = np.zeros((8, 8, 3), np.uint8), 0
    for n in range(460):
        frame["n"] = n
        result = engine.step(n, n/10, image)
        counted += len(result.events)
        monitor.observe(result)
    row = monitor.measurements()["lines"]["door"]
    assert counted == row["tracks_reaching"] == 12 and row["tracks_broken"] == 0
    assert monitor.warnings() == []


def test_motion_method_has_no_sizes_but_still_reports():
    monitor = SetupMonitor(config(method="motion"), 1000, 1000)
    for i in range(12):
        for x in range(400, 600, 10):
            monitor.observe(Step([], (), (Observation(i, (x, 500)),), {}, None, True, "fixed", True, (0, 0, 0, 0)))
    row = monitor.measurements()["lines"]["door"]
    assert row["tracks_reaching"] == 12 and row["small_share"] is None
    assert monitor.warnings() == []
