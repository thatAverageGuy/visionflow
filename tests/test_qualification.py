import numpy as np
import pytest

from visionflow.core import Counter, Line, Observation
from visionflow.qualification import evaluate, validate_corpus
from visionflow.scheduling import BudgetScheduler
from visionflow.zones import Zone, ZoneAnalytics


def test_group_split_and_hash_cannot_leak():
    row = dict(clip="a", camera_group="group", split="development", source_sha256="ab"*32,
               source_url="https://example.invalid", author="A", license="example",
               source_file="a.avi", rights="pending", annotation_provenance="human")
    doc = dict(schema="visionflow.corpus/v1", clips=[row])
    assert validate_corpus(doc)["development"] == 1
    doc["clips"].append(row | dict(clip="b", split="test"))
    with pytest.raises(ValueError, match="crosses splits"):
        validate_corpus(doc)
    doc["clips"][1]["camera_group"] = "other"
    with pytest.raises(ValueError, match="more than one"):
        validate_corpus(doc)


def test_scores_separate_class_duplicates_and_unlabeled_direction():
    channel = ("a","gate","positive_to_negative","vehicle")
    reverse = ("a","gate","negative_to_positive","vehicle")
    wrong = ("a","gate","positive_to_negative","person")
    report = evaluate([{"clip":"a","camera_group":"A","admitted":True}],
                      [(channel,1)],[(channel,1.02),(channel,1.1),(reverse,1),(wrong,1)])
    assert report["overall"]["tp"] == 1
    assert report["normalized_directional_count_error"] == 3
    assert report["duplicate_events"] == 1
    assert report["by_class"]["person"]["fp"] == 1
    assert report["camera_bootstrap_f1_95"] is None


def test_time_based_admission_and_observed_confirmation():
    scheduler=BudgetScheduler(2.5,())
    frames=np.zeros((48,64,3),dtype=np.uint8)
    assert [scheduler.visit(i/5,frames)[0] for i in range(8)] == [True,False]*4
    counter=Counter("cam",(Line("gate",(5,0),(5,10),1),),confirm_crossing=2)
    assert not counter.update(0,0,(Observation(1,(2,5)),))
    assert not counter.update(1,.1,(Observation(1,(8,5)),))
    assert not counter.update(2,.2,(),observed_frame=False)
    assert counter.update(3,.3,(Observation(1,(8,5)),))[0].crossing_time == pytest.approx(.05)


def test_zone_dwell_and_gap_unknown():
    zone=Zone("entry",((0,0),(10,0),(10,10),(0,10)),1)
    engine=ZoneAnalytics((zone,))
    person=lambda x: (Observation(1,(x,5)),)
    assert engine.update(0,person(-3)) == []
    engine.reconcile("entry",set(),0)
    assert engine.occupancy()=={"entry":0}
    assert engine.update(.2,person(4))[0].kind=="enter"
    assert engine.update(.4,person(10))==[]
    assert engine.update(.6,person(13))[0].dwell_s==pytest.approx(.4)
    engine.update(.8,person(4))
    assert engine.update(1.5,(),continuous=False)[0].kind=="censored"
    assert engine.occupancy()=={"entry":None}
    with pytest.raises(ValueError):
        Zone("bowtie",((0,0),(10,10),(0,10),(10,0)))
