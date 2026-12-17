import cv2
import pytest

from visionflow.core import Counter, Line, Observation
from evaluate import CLIPS, fixture, run, scores
from visionflow.tracking import Centroids, Detection


def counter():
    return Counter("cam", (Line("gate", (0, 0), (0, 10), 1),))


def feed(c, index, x, y=5, track=1, time=None):
    return c.update(index, index / 10 if time is None else time, (Observation(track, (x, y)),))


def test_jitter_reversal_and_replay():
    c = counter()
    for index, x in enumerate((-4, -1, 1, 0, -1)):
        assert feed(c, index, x) == []
    event, = feed(c, 5, 4)
    assert event.direction == "positive_to_negative"
    assert feed(c, 5, -9) == []
    assert feed(c, 4, -9) == []
    assert feed(c, 6, -4)[0].direction == "negative_to_positive"


@pytest.mark.parametrize("y,expected", [(-1, 0), (0, 1), (10, 1), (11, 0)])
def test_segment_endpoints(y, expected):
    c = counter()
    feed(c, 0, -4, y)
    assert len(feed(c, 1, 4, y)) == expected


def test_variable_time_gap_and_missing_frames():
    c = counter()
    feed(c, 0, -4, time=0)
    assert feed(c, 9, 4, time=0.49)
    assert feed(c, 10, -4, time=1.0) == []
    assert len(c.history) == 1


def test_reconnect_and_id_switch():
    c = counter()
    feed(c, 0, -4)
    assert feed(c, 1, 4, track=2) == []
    c.reset()
    assert feed(c, 0, 4) == []
    event, = feed(c, 1, -4)
    assert event.epoch == 1


def test_multiple_tracks_and_lines():
    c = Counter("cam", (Line("a", (0, 0), (0, 10)), Line("b", (5, 0), (5, 10))))
    c.update(0, 0, (Observation(2, (-4, 5)), Observation(1, (10, 5))))
    events = c.update(1, 0.1, (Observation(2, (10, 5)), Observation(1, (-4, 5))))
    assert [(e.track, e.line) for e in events] == [(1, "a"), (1, "b"), (2, "a"), (2, "b")]


def test_invalid_input_does_not_advance_frame():
    c = counter()
    assert feed(c, 0, -4) == []
    with pytest.raises(ValueError):
        feed(c, 1, 4, time=0)
    with pytest.raises(ValueError):
        c.update(1, 0.1, (Observation(1, (4, 5)), Observation(1, (4, 5))))
    assert feed(c, 1, 4)


def test_tracker_confirmation_occlusion_and_expiry():
    tracker = Centroids(max_missing=2)
    assert tracker.update(0, (Detection((0, 0)),)) == ()
    first, = tracker.update(1, (Detection((4, 0)),))
    assert tracker.update(2, ()) == ()
    second, = tracker.update(4, (Detection((13, 0)),))
    assert first.track == second.track
    assert tracker.update(8, (Detection((14, 0)),)) == ()
    third, = tracker.update(9, (Detection((15, 0)),))
    assert first.track != third.track


@pytest.mark.parametrize("name", CLIPS)
def test_encoded_fixtures(name, tmp_path):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    path = tmp_path / f"{name}.avi"
    fixture(path, name)
    baseline = run(path, name, False, False)
    candidate = run(path, name, True, True)
    assert baseline["frames"] == candidate["frames"] == 33
    assert all(row["fp"] == row["fn"] == 0 for row in candidate["scores"].values())


def test_matching_is_one_to_one():
    c = counter()
    feed(c, 0, -4)
    events = feed(c, 1, 4)
    row = scores([(1, "positive_to_negative")], events * 2)["positive_to_negative"]
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 0)


def test_centroid_prediction_recovers_crossing_on_identical_inputs(tmp_path):
    path = tmp_path / "occluded.avi"
    fixture(path, "occluded")
    baseline = run(path, "occluded", True, False)
    candidate = run(path, "occluded", True, True)
    assert baseline["scores"]["positive_to_negative"]["fn"] == 1
    assert candidate["scores"]["positive_to_negative"]["tp"] == 1


def test_mot_cache_keeps_boxes_scores_and_source_indices(tmp_path):
    from visionflow.cache import load_mot_detections

    path = tmp_path / "det.txt"
    path.write_text("3,-1,1,2,10,8,.7,-1,-1,-1\n1,-1,5,6,2,2,.9,-1,-1,-1\n")
    cached = load_mot_detections(path)
    assert set(cached) == {0, 2}
    assert cached[2][0].centroid() == Detection((5, 5), 0.7)


@pytest.mark.parametrize("row", ["invalid", "1,4,1,2,10,8,.7,-1,-1,-1",
                                 "1,-1,1,2,-2,8,.7,-1,-1,-1",
                                 "1,-1,1,2,10,8,nan,-1,-1,-1"])
def test_mot_cache_rejects_invalid_input(tmp_path, row):
    from visionflow.cache import load_mot_detections

    path = tmp_path / "det.txt"
    path.write_text(row)
    with pytest.raises(ValueError, match="det.txt:1"):
        load_mot_detections(path)
