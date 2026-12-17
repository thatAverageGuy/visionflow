import pytest

from visionflow.core import Line
from visionflow.trajectory_truth import TrajectorySample, derive_crossings


GATE = Line("gate", (0, 0), (10, 0))


def sample(frame, x, y, *, time=None, track="a"):
    return TrajectorySample(track, 0, frame, frame / 10 if time is None else time, (x, y))


def test_interpolates_native_timestamps_and_reports_both_directions():
    samples = [sample(2, 4, -2, time=0.39), sample(0, 4, -1, time=0.10),
               sample(1, 4, 3, time=0.30)]
    enter, leave = derive_crossings(samples, GATE, max_gap_seconds=0.25)
    assert enter.crossing_time == pytest.approx(0.15)
    assert leave.crossing_time == pytest.approx(0.354)
    assert (enter.direction, leave.direction) == ("negative_to_positive", "positive_to_negative")
    assert (enter.first_frame, enter.last_frame) == (0, 1)
    assert enter.annotation_provenance == "trajectory_derived"


@pytest.mark.parametrize("samples", [
    [sample(0, 11, -1), sample(1, 11, 1)],
    [sample(0, 5, -1), sample(2, 5, 1)],
    [sample(0, 5, -1), sample(1, 5, 1, time=0.5)],
    [sample(0, 5, -1), sample(1, 5, 0), sample(2, 5, -1)],
    [sample(0, 5, -1), sample(1, 5, 0), sample(2, 5, 0), sample(3, 5, 1)],
    [sample(0, 5, -1), sample(1, 5, 1, track="b")],
])
def test_excludes_out_of_segment_gap_tangency_plateau_and_distinct_tracks(samples):
    assert derive_crossings(samples, GATE, max_gap_seconds=0.25) == []


def test_exact_vertex_is_counted_once():
    samples = [sample(0, 4, -1), sample(1, 3, 0), sample(2, 2, 1)]
    [event] = derive_crossings(samples, GATE, max_gap_seconds=0.25)
    assert event.crossing_time == 0.1


def test_rejects_duplicate_annotations():
    with pytest.raises(ValueError, match="duplicate"):
        derive_crossings([sample(0, 5, 0), sample(0, 5, 1)], GATE, max_gap_seconds=0.25)
