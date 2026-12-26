"""Recorded and live paths must report identical events for identical frames."""
from dataclasses import asdict
import io
import json

import cv2
import numpy as np
import pytest

from visionflow.cache import Box
from visionflow.config import Config
from visionflow.live import Frame
from visionflow.outbox import EventOutbox
from visionflow.pipeline import process
from visionflow.sample import SAMPLE, generate
from visionflow.stream_analytics import StreamAnalytics
from visionflow.video import frames


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("parity") / "sample.avi"
    generate(path)
    return path


class Colours:
    """Deterministic detector: finds the fixture's two moving blocks by colour."""

    def detect(self, image):
        boxes = []
        for colour, category in (((121, 205, 247), 0), ((211, 222, 129), 2)):
            mask = cv2.inRange(image, np.array(colour)-30, np.array(colour)+30)
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            if count > 1:
                x, y, w, h, area = stats[1:][stats[1:, 4].argmax()]
                if area > 100:
                    boxes.append(Box(float(x), float(y), float(w), float(h), .9, category))
        return tuple(boxes)


BOXES = dict(camera="cam", method="bytetrack", fps=20,
             gates=[dict(name="middle", start=(288, 45), end=(288, 278)),
                    dict(name="low edge", start=(0, 109), end=(576, 109))],
             zones=[dict(name="aisle", vertices=[(200, 60), (380, 60), (380, 270), (200, 270)],
                         initially_empty=True)])

# The scheduler's 0.4 s heartbeat needs an object that overlaps itself between samples.
SLOW = BOXES | {"detector_budget_hz": 10, "adaptive_measurement_clock": True, "zones": [],
                "gates": [dict(name="middle", start=(100, 0), end=(100, 200))]}


def slow_frames():
    for index in range(100):
        image = np.full((200, 200, 3), 30, np.uint8)
        x = 10+index*2
        cv2.rectangle(image, (x, 80), (min(199, x+60), 120), (121, 205, 247), -1)
        yield index, index/20, image


CASES = {
    "motion": {k: v for k, v in SAMPLE.items() if k != "expected_frames"},
    "centre": BOXES,
    "bottom": BOXES | {"anchor": "bottom"},
    "sort-confirmed": BOXES | {"method": "sort", "confirm_crossing": 3},
    "stride-confirmed": BOXES | {"detect_every": 2, "confirm_crossing": 2, "adaptive_measurement_clock": True},
    "relink": BOXES | {"relink": True, "anchor": "bottom"},
    "occupancy": BOXES | {"initial_occupancy": 0, "gates": [
        BOXES["gates"][0] | {"entry": "negative_to_positive"}]},
}


@pytest.mark.parametrize("name", CASES)
def test_live_and_recorded_events_match(name, clip, tmp_path):
    config = Config.model_validate(CASES[name])
    relinker = None
    if config.relink:
        from visionflow.models import build_relinker
        relinker = build_relinker(config.fps, None)
    detector = None if config.method == "motion" else Colours()
    zones = io.StringIO()
    recorded = process(clip, config, box_detector=detector, zone_sink=zones, relinker=relinker)
    outbox = EventOutbox(tmp_path / "live.sqlite3")
    live = StreamAnalytics("cam", config, outbox, detector and detector.detect, relinker=relinker)
    for index, stamp, image in frames(clip):
        live.accept(Frame("cam", 0, index, stamp, 0, image, discontinuity=index == 0))
    rows = [row["event"] for row in outbox.events("cam", limit=250)]
    crossings = [{k: v for k, v in event.items() if k != "occupancy"} for event in recorded["events"]]
    assert crossings, "the clip must exercise at least one crossing"
    assert [row for row in rows if "line" in row] == json.loads(json.dumps(crossings))
    zone_rows = [{k: v for k, v in json.loads(line).items() if k != "camera"}
                 for line in zones.getvalue().splitlines()]
    assert [row for row in rows if "zone" in row] == zone_rows
    assert live.engine.occupancy.value == recorded["occupancy"]
    assert live.regions.occupancy() == recorded["zone_occupancy"]


def test_budgeted_sampling_matches(monkeypatch, tmp_path):
    from visionflow import pipeline
    monkeypatch.setattr(pipeline, "open_frames", lambda *_: slow_frames())
    config = Config.model_validate(SLOW)
    recorded = process(tmp_path / "unused", config, box_detector=Colours())
    outbox = EventOutbox(tmp_path / "live.sqlite3")
    live = StreamAnalytics("cam", config, outbox, Colours().detect)
    for index, stamp, image in slow_frames():
        live.accept(Frame("cam", 0, index, stamp, 0, image))
    assert len(recorded["events"]) == 1 and recorded["detection_frames"] < 60
    assert live.inferences == recorded["detection_frames"]
    assert [row["event"]["frame"] for row in outbox.events("cam")] == [recorded["events"][0]["frame"]]


def test_anchor_changes_live_events(clip, tmp_path):
    """Regression: the live path used to ignore the configured anchor."""
    def crossed(anchor):
        outbox = EventOutbox(tmp_path / f"{anchor}.sqlite3")
        config = Config.model_validate(BOXES | {
            "anchor": anchor, "gates": [], "zones": [
                dict(name="strip", vertices=[(200, 104), (380, 104), (380, 125), (200, 125)])]})
        live = StreamAnalytics("cam", config, outbox, Colours().detect)
        for index, stamp, image in frames(clip):
            live.accept(Frame("cam", 0, index, stamp, 0, image))
        return len(outbox.events("cam"))
    assert crossed("center") == 0 and crossed("bottom") > 0


def test_stride_keeps_pending_confirmation(clip):
    """Skipped frames carry no evidence, so they must not cancel a crossing."""
    config = Config.model_validate(CASES["stride-confirmed"] | {"adaptive_measurement_clock": False, "zones": []})
    events = process(clip, config, box_detector=Colours())["events"]
    assert {event["line"] for event in events} == {"middle"}
    assert len(events) == 2


def test_step_record_is_serializable(clip):
    config = Config.model_validate(BOXES)
    events = process(clip, config, box_detector=Colours())["events"]
    assert json.dumps([asdict(e) if not isinstance(e, dict) else e for e in events])
