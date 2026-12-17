import pytest

from visionflow.mot_metrics import clear_mot, evaluate, hota, identity


def boxes(n, ids, offset=0):
    return {f: [(i, (10*k+offset, 0, 10*k+8+offset, 8)) for k, i in enumerate(ids)] for f in range(n)}


def test_perfect_tracking_scores_one():
    truth = boxes(10, (1, 2))
    result = evaluate(truth, boxes(10, (7, 9)))
    for key in ("MOTA", "IDF1", "HOTA", "DetA", "AssA", "recall", "precision"):
        assert result[key] == pytest.approx(1)
    assert result["IDSW"] == 0


def test_identity_switch_halfway():
    truth = {f: [(1, (0, 0, 8, 8))] for f in range(10)}
    predicted = {f: [(5 if f < 5 else 6, (0, 0, 8, 8))] for f in range(10)}
    mot = clear_mot(truth, predicted)
    assert mot["IDSW"] == 1 and mot["MOTA"] == pytest.approx(1-1/10)
    assert identity(truth, predicted)["IDF1"] == pytest.approx(.5)
    # HOTA: DetA 1; AssA = 5/10 for each of two equal matches.
    h = hota(truth, predicted)
    assert h["DetA"] == pytest.approx(1) and h["AssA"] == pytest.approx(.5)
    assert h["HOTA"] == pytest.approx(.5**.5)


def test_misses_and_false_positives():
    truth = {f: [(1, (0, 0, 8, 8))] for f in range(4)}
    predicted = {0: [(3, (0, 0, 8, 8))], 1: [(3, (50, 50, 58, 58))]}
    mot = clear_mot(truth, predicted)
    assert (mot["TP"], mot["FN"], mot["FP"]) == (1, 3, 1)
    assert mot["MOTA"] == pytest.approx(1-(3+1)/4)


def test_fragmentation_counts_resumed_track():
    truth = {f: [(1, (0, 0, 8, 8))] for f in range(5)}
    predicted = {f: [(2, (0, 0, 8, 8))] for f in (0, 1, 3, 4)}
    assert clear_mot(truth, predicted)["Frag"] == 1
