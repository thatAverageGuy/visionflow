"""Object records, filtered search, trends, heatmaps and text ranking."""
from time import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from visionflow.api import Settings, create_app
from visionflow.core import Event, Observation
from visionflow.engine import Step
from visionflow.objects import GRID_HEIGHT, GRID_WIDTH, ObjectLog
from visionflow.store import Store
from visionflow.textsearch import Indexer, rank
from visionflow.zones import Zone, ZoneEvent

YARD = Zone("Yard", ((0, 0), (100, 0), (100, 100), (0, 100)))


class Sink:
    def __init__(self):
        self.objects, self.cells = {}, {}

    def object(self, record):
        self.objects[record["id"]] = dict(record)

    def heat(self, hour, cells):
        self.cells[hour] = self.cells.get(hour, 0)+cells


def step(tracks, category=2, events=(), continuous=True):
    return Step(list(events), (), tuple(Observation(t, p, .9, category) for t, p in tracks.items()),
                {t: (p[0]-20, p[1]-40, p[0]+20, p[1]) for t, p in tracks.items()}, None, True, "test",
                continuous, (0, 0, 0, 0))


def run(log, frames, *, start=0.0, epoch=0):
    image = np.full((200, 200, 3), 90, np.uint8)
    for index, item in enumerate(frames):
        stamp = start+index/10
        log.observe(epoch, stamp, 7200+stamp, item if isinstance(item, Step) else step(item), image)


def test_one_record_per_object_with_its_places_class_and_picture(tmp_path):
    sink = Sink()
    log = ObjectLog(tmp_path, 200, 200, (YARD,), sink)
    crossing = Event("cam", 0, 1, "Door", "negative_to_positive", 5, .5, .9, 2)
    run(log, [{1: (50.0, 60.0)}]*5+[step({1: (150.0, 60.0)}, events=[crossing])]+[{1: (150.0, 60.0)}]*4
        + [{2: (150.0, 150.0)}]*2+[{}]*30)
    record, = sink.objects.values()  # track 2 was seen twice: flicker
    assert record["places"] == ["Door", "Yard"] and record["category"] == 2 and record["thumb"]
    assert (record["first"], record["last"]) == (0, .9)
    assert (tmp_path / f"{record['id']}.jpg").is_file()
    assert sum(int(c.sum()) for c in sink.cells.values()) >= 1


def test_a_tracker_restart_starts_a_new_record(tmp_path):
    sink = Sink()
    log = ObjectLog(tmp_path, 200, 200, (), sink)
    run(log, [{0: (50.0, 60.0)}]*4)
    run(log, [{0: (50.0, 60.0)}]*4, start=100, epoch=1)
    log.close()
    assert sorted(r["epoch"] for r in sink.objects.values()) == [0, 1]


def record(number, **fields):
    return {"id": f"{number:032x}", "epoch": 0, "track": number, "category": 2, "first": 0.0, "last": 10.0,
            "first_wall": time()-30, "last_wall": time()-20, "places": ["Yard"], "thumb": True} | fields


@pytest.fixture
def store(tmp_path):
    result = Store(tmp_path)
    result.prepare()
    return result


def test_filtered_events_match_the_stored_events_exactly(store):
    generator = np.random.default_rng(3)
    stored = []
    for track in range(60):
        camera, category = f"cam{track % 2}", int(generator.choice([0, 2, 7]))
        store.save_object(camera, record(track, category=category))
        crossing = Event(camera, 0, track, str(generator.choice(["Door", "Gate"])),
                         str(generator.choice(["negative_to_positive", "positive_to_negative"])),
                         track, 1.0, .9, category)
        area = ZoneEvent(str(generator.choice(["Yard", "Dock"])), track,
                         str(generator.choice(["enter", "exit"])), 2.0, None)
        store.outbox.append_frame(camera, 0, track, (crossing,), (area,))
        stored.append((camera, "crossing", crossing.line, category, crossing.direction))
        stored.append((camera, area.kind, area.zone, category, None))
    names = ("camera", "kind", "place", "category", "direction")
    for _ in range(200):
        row = stored[generator.integers(len(stored))]
        chosen = {name: value for name, value in zip(names, row) if value is not None and generator.random() < .4}
        expected = [s for s in stored if all(s[names.index(k)] == v for k, v in chosen.items())]
        if "category" in chosen:
            chosen["categories"] = [chosen.pop("category")]
        found = store.search_events(**chosen, limit=1000)
        assert sorted((r["camera"], r["kind"], r["place"], r["category"], r["direction"] or "") for r in found) \
            == sorted((*s[:4], s[4] or "") for s in expected)


def test_events_are_filtered_by_time_and_paged(store):
    for frame in range(5):
        store.outbox.append_frame("cam", 0, frame, zones=(ZoneEvent("Yard", frame, "enter", 1.0, None),))
    now = time()
    assert store.search_events(since=now+60) == [] and len(store.search_events(until=now+60)) == 5
    first = store.search_events(limit=3)
    rest = store.search_events(before=first[-1]["cursor"], limit=3)
    assert [r["event"]["track"] for r in first+rest] == [4, 3, 2, 1, 0]


def test_objects_heat_trends_and_retention(store):
    camera = store.add_camera("Gate", "rtsp://127.0.0.1/x", 200, 200, 25)["id"]
    store.save_object(camera, record(1))
    store.save_object(camera, record(2, category=7, places=["Dock"], first_wall=1000.0, last_wall=1001.0))
    assert [r["category"] for r in store.objects(place="Dock")] == [7]
    assert [r["category"] for r in store.objects(since=time()-100)] == [2]
    cells = np.zeros((GRID_HEIGHT, GRID_WIDTH), np.uint32)
    cells[1, 2] = 4
    store.add_heat(camera, int(time()//3600), cells)
    store.add_heat(camera, int(time()//3600), cells)
    assert store.heatmap(camera, time()-60, time(), cells.shape)[1, 2] == 8
    assert sum(r["count"] for r in store.trends(camera, time()-86400)) == 1
    assert [key for _, key in store.expire_objects()] == [f"{2:032x}"]
    assert [r["category"] for r in store.objects()] == [2]
    later = time()+20*86400  # past evidence retention, within event retention
    assert [key for _, key in store.expire_objects(later)] == [f"{1:032x}"]
    assert [r["thumb"] for r in store.objects()] == [False]
    store.delete_camera(camera)
    assert store.objects() == []


class FakeModel:
    def images(self, pictures):
        return np.array([[picture[..., 2].mean(), picture[..., 0].mean()] for picture in pictures],
                        np.float32)/255

    def query(self, text):
        return np.array([1, 0] if "red" in text else [0, 1], np.float32)


def test_indexer_and_ranking(store, tmp_path):
    import cv2
    folder = tmp_path / "cameras" / "cam" / "objects"
    folder.mkdir(parents=True)
    for number, colour in ((1, (0, 0, 250)), (2, (250, 0, 0))):
        cv2.imwrite(str(folder / f"{number:032x}.jpg"), np.full((32, 32, 3), colour, np.uint8))
    for number in (1, 2, 3):  # the third picture is missing
        store.save_object("cam", record(number))
    indexer = Indexer(store, FakeModel(), tmp_path / "cameras")
    assert indexer.step() == 3 and indexer.step() == 0
    rows = store.objects(with_embedding=True)
    assert [r["id"] for r in rank(FakeModel().query("red car"), rows, 5)] == [f"{1:032x}", f"{2:032x}"]


def test_search_api(tmp_path):
    app = create_app(Settings(tmp_path / "ws"), start_worker=False)
    with TestClient(app, base_url="http://127.0.0.1") as api:
        assert api.get("/api/v1/search/events").json() == []
        assert api.get("/api/v1/search/objects?category=2&since=0").json() == []
        assert api.get("/api/v1/search/text?q=red+car").status_code == 422
        assert api.get("/api/v1/objects/"+"0"*32+".jpg").status_code == 404
        assert api.get("/api/v1/session").json()["text_search"] is False
