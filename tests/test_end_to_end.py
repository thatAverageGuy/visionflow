import asyncio
import json

from fastapi.testclient import TestClient
import pytest

from visionflow.box_tracking import BoxTracker
from visionflow.cache import Box
from visionflow.core import Event
from evaluate import fixture
from visionflow.pipeline import Config, Occupancy, process
from score_real import match, summarize
from server import create_app, replay
from visionflow.video import frames


@pytest.mark.parametrize("method", ["sort", "bytetrack"])
def test_classes_isolated_and_stale_frames_ignored(method):
    tracker = BoxTracker(method, 10)
    for i in range(5):
        observations = tracker.update(i, (Box(i, 1, 12, 16, .95, 0),
                                          Box(i, 1, 12, 16, .95, 2)))
    assert {o.category for o in observations} == {0, 2}
    assert len({o.track for o in observations}) == 2
    assert tracker.update(4, ()) == ()
    assert tracker.update(5, ()) == ()


def test_occupancy_invalidates_and_nets_simultaneous_events():
    status = Occupancy(0, {"gate": "negative_to_positive"})
    def event(direction):
        return Event("cam", 0, 1, "gate", direction, 0, 0., 1.)
    assert status.update([event("positive_to_negative"), event("negative_to_positive")], True) == 0
    assert status.update([event("negative_to_positive")], True) == 1
    assert status.update([], False) is None
    assert status.update([event("negative_to_positive")], True) is None
    other = Occupancy(0, status.entries)
    assert other.update([event("positive_to_negative")], True) is None


def config(**changes):
    fields = dict(camera="demo", method="motion", fps=20, expected_frames=33,
                  gates=[dict(name="gate", start=[80, 10], end=[80, 90])])
    return Config.model_validate(fields | changes)


def test_bad_config():
    with pytest.raises(ValueError):
        config(initial_occupancy=0)
    with pytest.raises(ValueError):
        config(fps=float("inf"))
    with pytest.raises(ValueError):
        config(gates=[dict(name="gate", start=[80, 10], end=[80, 10])])


def test_annotated_run(tmp_path):
    source = tmp_path / "input.avi"
    annotated = tmp_path / "annotated.mp4"
    fixture(source, "opposite")
    with (tmp_path / "events.jsonl").open("w") as sink:
        report = process(source, config(), annotated=annotated, sink=sink)
    assert report["dropped_frames"] == 0
    assert len(list(frames(annotated))) == 33
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2
    assert report["occupancy"] is None


def test_mismatched_cache(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text('{"video_sha256":"bad"}')
    with pytest.raises(ValueError, match="hash mismatch"):
        process(cache, config(method="sort"), cache=cache)


def test_score_matching_and_count_error():
    assert match([1., 2.], [.8, .9, 2.6], .3) == (1, 2, 1)
    assert summarize([(1, 2, 1), (0, 0, 1)])["mae"] == 1


def test_websocket_resume_and_bad_cursor(tmp_path):
    (tmp_path / "events.jsonl").write_text('{"frame":10}\n{"frame":20}\n')
    api = TestClient(create_app(tmp_path))
    assert api.get("/").status_code == 200
    with api.websocket_connect("/stream") as first:
        assert first.receive_json()["sequence"] == 0
    with api.websocket_connect("/stream?after=0") as second:
        assert second.receive_json() == {"sequence": 1, "event": {"frame": 20}}
        assert second.receive_json() == {"done": True}
    with api.websocket_connect("/stream?after=-5") as bad:
        assert bad.receive()["code"] == 1008


def test_cancel_blocked_replay(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"frame": 10})+"\n")

    async def scenario():
        entered = asyncio.Event()
        class Socket:
            async def send_json(self, message):
                entered.set()
                await asyncio.Future()

        task = asyncio.create_task(replay(Socket(), path, -1))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


def test_detector_maps_boxes_and_filters_classes(monkeypatch):
    import cv2
    import numpy as np
    from visionflow.detection import YoloX

    class Network:
        def setPreferableBackend(self, value):
            assert value == cv2.dnn.DNN_BACKEND_OPENCV

        def setPreferableTarget(self, value):
            assert value == cv2.dnn.DNN_TARGET_CPU

        def setInput(self, value):
            assert value.shape == (1, 3, 640, 640)

        def forward(self):
            rows = np.zeros((1, 8400, 85), dtype=np.float32)
            rows[0, 0, :6] = [4, 4, np.log(2), np.log(2), 1, .9]
            rows[0, 1, :5] = [3, 4, np.log(2), np.log(2), 1]
            rows[0, 1, 5+16] = .95
            return rows

    monkeypatch.setattr(cv2.dnn, "readNet", lambda path: Network())
    box, = YoloX("unused").detect(np.zeros((160, 320, 3), dtype=np.uint8))
    assert (box.x, box.y, box.width, box.height) == pytest.approx((12, 12, 8, 8))
    assert box.category == 0


def test_follow_up_rejects_one_frame_reversal_and_vehicle_duplicate():
    from visionflow.core import Counter, Line, Observation
    from visionflow.pipeline import suppress_duplicates

    counter = Counter("cam", (Line("g", (0, 0), (0, 10)),), confirm_crossing=2)
    for frame, x in enumerate((-5, 4, -5, 4)):
        assert not counter.update(frame, frame/10, (Observation(1, (x, 5)),))
    assert counter.update(4, .4, (Observation(1, (4, 5)),))[0].direction == "positive_to_negative"
    car, truck = Box(1, 2, 30, 40, .8, 2), Box(1, 2, 30, 40, .9, 7)
    person = Box(1, 2, 30, 40, .9, 0)
    assert suppress_duplicates((car, truck, person)) == (person, truck)


def test_confirmation_outlives_old_side_after_valid_intersection():
    from visionflow.core import Counter, Line, Observation

    counter = Counter("cam", (Line("g", (0, 0), (0, 10)),), confirm_crossing=2)
    assert not counter.update(0, 0, (Observation(1, (-5, 5)),))
    assert not counter.update(1, .2, (Observation(1, (0, 5)),))
    assert not counter.update(2, .4, (Observation(1, (5, 5)),))
    event, = counter.update(3, .6, (Observation(1, (6, 5)),))
    assert event.frame == 3


def test_vehicle_id_survives_label_flip_and_other_classes_are_preserved():
    from visionflow.vehicle_tracking import ENCLOSED_VEHICLE, group_enclosed_vehicles

    tracker = BoxTracker("sort", 5)
    for frame, category in enumerate((2, 7, 5, 2)):
        b = Box(10+frame, 20, 30, 40, .9, category)
        duplicate = Box(b.x, b.y, b.width, b.height, .7, 7)
        bike = Box(b.x, b.y, b.width, b.height, .8, 1)
        boxes = group_enclosed_vehicles((duplicate, b, bike))
        assert [(box.category, box.score) for box in boxes] == [(1, .8), (ENCLOSED_VEHICLE, .9)]
        observations = tracker.update(frame, boxes)
        if frame == 2:
            original = next(obs.track for obs in observations if obs.category == ENCLOSED_VEHICLE)
    assert next(obs.track for obs in observations if obs.category == ENCLOSED_VEHICLE) == original


def test_crossing_time_uses_source_interval_and_keeps_confirmation_time():
    from visionflow.core import Counter, Line, Observation

    counter = Counter("cam", (Line("g", (0, 0), (0, 10)),), confirm_crossing=2)
    assert not counter.update(0, 1.0, (Observation(1, (-6, 5)),))
    assert not counter.update(1, 1.4, (Observation(1, (3, 5)),))
    event, = counter.update(2, 1.45, (Observation(1, (4, 5)),))
    assert event.time == 1.45
    assert event.crossing_time == pytest.approx(1+0.4*2/3)


@pytest.mark.parametrize("method", ["sort", "bytetrack"])
def test_box_ids_are_deterministic_between_independent_runs(method):
    def run():
        tracker = BoxTracker(method, 5)
        return [tracker.update(frame, (Box(frame, 10, 20, 30, .9, 2),))
                for frame in range(6)]
    first = run()
    assert first[-1] and first == run()
