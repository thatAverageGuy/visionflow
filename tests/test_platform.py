"""Store, access control, camera API, retention, evidence and supervision."""
import json
import sys
from time import sleep, time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from visionflow import platform_api, supervisor as supervision
from visionflow.api import Settings, create_app
from visionflow.config import Config
from visionflow.core import Event
from visionflow.evidence import Recorder
from visionflow.store import Store
from visionflow.supervisor import Supervisor

URL = "rtsp://operator:hunter2secret@127.0.0.1:8554/gate"
PASSWORD = "test-only-password"
CONFIG = {"camera": "Gate", "method": "motion", "fps": 25,
          "gates": [{"name": "Door", "start": [100, 0], "end": [100, 200]}],
          "zones": [{"name": "Yard", "vertices": [[10, 10], [90, 10], [90, 90], [10, 90]]}]}
RULE = {"id": "a"*32, "name": "Yard is off limits", "kind": "restricted_area", "zone": "Yard"}


@pytest.fixture
def store(tmp_path):
    result = Store(tmp_path)
    result.prepare()
    return result


@pytest.fixture
def client(tmp_path, monkeypatch):
    def probed(request, _timeout):
        cv2.imwrite(request["snapshot"], np.zeros((200, 200, 3), np.uint8))
        return {"width": 200, "height": 200, "fps": 25.0}
    monkeypatch.setattr(platform_api, "request_once", probed)
    app = create_app(Settings(tmp_path / "ws", camera_hosts=("127.0.0.1",), alert_hosts=("hooks.example.com",)),
                     start_worker=False)
    with TestClient(app, base_url="http://127.0.0.1") as api:
        api.store = app.state.platform.store
        yield api


def add(api, name="Gate"):
    response = api.post("/api/v1/cameras", json={"name": name, "url": URL})
    assert response.status_code == 201, response.text
    return response.json()


def test_camera_setup_never_reveals_credentials(client):
    camera = add(client)
    assert camera["source"] == "rtsp://127.0.0.1:8554/…" and camera["status"]["state"] == "needs setup"
    key = f"/api/v1/cameras/{camera['id']}"
    assert client.patch(key, json={"revision": 1, "enabled": True}).status_code == 422
    assert client.patch(key, json={"revision": 1, "rules": [RULE]}).status_code == 422
    saved = client.patch(key, json={"revision": 1, "config": CONFIG, "rules": [RULE], "enabled": True})
    assert saved.status_code == 200 and saved.json()["revision"] == 2
    assert client.patch(key, json={"revision": 1, "enabled": False}).status_code == 409
    for path in ("/api/v1/cameras", key, "/api/v1/audit"):
        assert "hunter2" not in client.get(path).text
    assert client.get(key+"/snapshot.jpg").headers["content-type"] == "image/jpeg"
    assert client.store.path.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("url", ["rtsp://10.0.0.9/x", "http://127.0.0.1/x", "file:///etc/passwd"])
def test_camera_address_must_be_allowed(client, url):
    assert client.post("/api/v1/cameras", json={"name": "x", "url": url}).status_code == 422


def test_rules_must_name_existing_places_and_geometry_stays_in_frame(client):
    key = f"/api/v1/cameras/{add(client)['id']}"
    outside = CONFIG | {"gates": [{"name": "Door", "start": [500, 0], "end": [100, 200]}]}
    assert client.patch(key, json={"revision": 1, "config": outside}).status_code == 422
    assert client.patch(key, json={"revision": 1, "config": CONFIG,
                                   "rules": [RULE | {"zone": "Nowhere"}]}).status_code == 422
    assert client.patch(key, json={"revision": 1, "config": CONFIG, "rules": [RULE]}).status_code == 200
    # Removing the area later must not leave a rule pointing at nothing.
    assert client.patch(key, json={"revision": 2, "config": CONFIG | {"zones": []}}).status_code == 422


def test_sign_in_roles_and_lockout(client):
    client.store.set_user("owner", PASSWORD, "admin")
    client.store.set_user("guard", PASSWORD, "viewer")
    assert client.get("/api/v1/cameras").status_code == 401
    assert client.get("/api/v1/jobs").status_code == 401
    assert client.get("/openapi.json").status_code == 401
    assert client.get("/healthz").status_code == 200

    def sign_in(name, password=PASSWORD):
        return client.post("/api/v1/session", json={"name": name, "password": password})

    response = sign_in("guard")
    assert "HttpOnly" in response.headers["set-cookie"] and "samesite=strict" in response.headers["set-cookie"].lower()
    assert client.get("/api/v1/cameras").status_code == 200
    assert client.post("/api/v1/cameras", json={"name": "x", "url": URL}).status_code == 403
    client.delete("/api/v1/session")
    assert client.get("/api/v1/cameras").status_code == 401
    assert sign_in("owner").status_code == 200
    add(client)
    assert [row["user"] for row in client.get("/api/v1/audit").json()][:1] == ["owner"]
    client.store.set_user("owner", PASSWORD+"2", "admin")
    assert client.get("/api/v1/cameras").status_code == 401, "a new password must end old sessions"
    assert [sign_in("owner", "wrong").status_code for _ in range(6)] == [401]*5+[429]
    assert sign_in("nobody", "wrong").status_code == 401


def test_cross_origin_writes_are_refused(client):
    response = client.post("/api/v1/cameras", json={"name": "x", "url": URL}, headers={"origin": "http://evil.test"})
    assert response.status_code == 403


def test_destination_errors_do_not_echo_secrets(client):
    bad = {"name": "ops", "kind": "webhook", "url": "http://user:hunter2@hooks.example.com/x", "secret": "topsecret"}
    response = client.post("/api/v1/destinations", json=bad)
    assert response.status_code == 422 and "hunter2" not in response.text and "topsecret" not in response.text
    elsewhere = client.post("/api/v1/destinations", json={"name": "o", "kind": "webhook", "url": "http://other.example/x"})
    assert elsewhere.status_code == 422
    good = {"name": "ops", "kind": "webhook", "url": "https://hooks.example.com/T0/token", "secret": "topsecret"}
    assert client.post("/api/v1/destinations", json=good).status_code == 201
    listed = client.get("/api/v1/destinations")
    assert listed.json()[0]["target"] == "hooks.example.com" and "token" not in listed.text and "topsecret" not in listed.text
    assert client.store.destinations()[0].secret.get_secret_value() == "topsecret"


def alert(frame=5, track=1):
    return dict(rule_id="a"*32, rule_name="r", kind="restricted_area", stamp=frame/25, wall_time=time(),
                track=track, category=0, place="Yard", detail={}, frame=frame)


def test_alerts_are_stored_once_reviewed_and_queued(store):
    camera = store.add_camera("Gate", URL, 200, 200, 25)["id"]
    destination = "d"*32
    key = store.add_alert(camera, 0, alert(), [destination])
    assert key and store.add_alert(camera, 0, alert(), [destination]) is None
    assert [row["alert_id"] for row in store.deliveries.deliveries(10)] == [key]
    assert store.review_alert(key, "false_alarm", "a cat", "owner")["reviewer"] == "owner"
    assert store.alerts(state="open") == [] and store.alerts(state="false_alarm")[0]["note"] == "a cat"


def test_retention_expires_evidence_but_never_reuses_cursors(store):
    camera = store.add_camera("Gate", URL, 200, 200, 25)["id"]
    for frame in range(3):
        store.outbox.append(camera, Event("Gate", 0, 1, "Door", "positive_to_negative", frame, float(frame), .9))
    store.open_clip("c"*32, camera, 0, 0, 5, time())
    store.update_clip("c"*32, 5, "ready")
    last = store.recent_events(camera)[0]["cursor"]
    assert store.expire() == []
    assert store.expire(time()+15*86400) == [(camera, "c"*32)]
    store.expire(time()+91*86400)
    added = store.outbox.append(camera, Event("Gate", 1, 1, "Door", "positive_to_negative", 0, .1, .9))
    assert added > last


def test_counts_follow_local_hours(store):
    camera = store.add_camera("Gate", URL, 200, 200, 25)["id"]
    store.outbox.append(camera, Event("Gate", 0, 1, "Door", "positive_to_negative", 0, .0, .9))
    now, india = time(), 19800
    row, = store.counts(camera, now-60, now+60, shift=india)
    assert (row["bucket"]+india) % 3600 == 0 and 0 <= now-row["bucket"] < 3601 and row["count"] == 1
    day, = store.counts(camera, now-60, now+60, 86400, india)
    assert (day["bucket"]+india) % 86400 == 0


def test_evidence_covers_the_seconds_before_and_after(store):
    camera = store.add_camera("Gate", URL, 200, 200, 25)["id"]
    directory = store.root
    recorder = Recorder(store, camera, directory, before=2, after=2)
    picture = cv2.imencode(".jpg", np.full((90, 160, 3), 90, np.uint8))[1].tobytes()
    for index in range(25*12):
        stamp = index/25
        if recorder.due(stamp):
            recorder.add(0, stamp, 1000+stamp, picture)
        if index in (125, 150):
            recorder.request(0, stamp)
    recorder.close()
    row, = store.rows("SELECT * FROM clips")
    assert row["state"] == "ready" and recorder.dropped == 0
    assert row["start"] == pytest.approx(3, abs=.2) and row["finish"] == pytest.approx(8, abs=.2)
    capture = cv2.VideoCapture(str(directory / f"{row['id']}.mp4"))
    assert 38 <= capture.get(cv2.CAP_PROP_FRAME_COUNT) <= 43
    assert store.clip_for(camera, 0, 5)["offset"] == pytest.approx(2, abs=.2)
    assert store.clip_for(camera, 0, 1) is None and store.clip_for(camera, 1, 5) is None


def test_evidence_time_survives_dropped_frames(store):
    recorder = Recorder(store, "cam", store.root, before=2, after=2)
    for index in [*range(0, 30), *range(80, 200)]:
        stamp = index/25
        if recorder.due(stamp):
            recorder.add(0, stamp, stamp, cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1].tobytes())
        if index == 29:
            recorder.request(0, stamp)
    recorder.close()
    row, = store.rows("SELECT * FROM clips")
    frames = cv2.VideoCapture(str(store.root / f"{row['id']}.mp4")).get(cv2.CAP_PROP_FRAME_COUNT)
    assert frames/8 == pytest.approx(row["finish"]-row["start"], abs=.3)


def test_supervisor_restarts_a_crashed_camera_and_stops_a_disabled_one(store, monkeypatch):
    camera = store.add_camera("Gate", URL, 200, 200, 25)
    data = Config.model_validate(CONFIG).model_dump(mode="json")
    camera = store.update_camera(camera["id"], 1, config=data, enabled=True)
    launched = []

    def launch(self, row):
        process = supervision.subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                               start_new_session=True)
        launched.append(process)
        self.running[row["id"]] = supervision.Running(process, row["revision"], supervision.monotonic())
        self.store.set_status(row["id"], "online", {})
    monkeypatch.setattr(Supervisor, "launch", launch)
    boss = Supervisor(store, ("127.0.0.1",))
    boss.reconcile()
    launched[0].kill()
    launched[0].wait()
    boss.reconcile()  # notices the exit and relaunches at once
    assert len(launched) == 2 and store.status(camera["id"])["state"] == "online"
    launched[1].kill()
    launched[1].wait()
    boss.reconcile()
    assert len(launched) == 2, "a second quick crash must wait"
    assert store.status(camera["id"])["state"] == "restarting"
    sleep(1.1)
    boss.reconcile()
    assert len(launched) == 3
    store.update_camera(camera["id"], camera["revision"], enabled=False)
    boss.reconcile()
    assert not boss.running and launched[2].poll() is not None


def test_silent_camera_process_is_replaced(store, monkeypatch):
    camera = store.add_camera("Gate", URL, 200, 200, 25)
    store.update_camera(camera["id"], 1, config=Config.model_validate(CONFIG).model_dump(mode="json"), enabled=True)

    def launch(self, row):
        process = supervision.subprocess.Popen(["sleep", "60"], start_new_session=True)
        self.running[row["id"]] = supervision.Running(process, row["revision"], supervision.monotonic()-30)
    monkeypatch.setattr(Supervisor, "launch", launch)
    boss = Supervisor(store, ("127.0.0.1",))
    boss.reconcile()
    stuck = boss.running[camera["id"]].process
    path = store.root / "cameras" / camera["id"] / "status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"state": "online", "heartbeat": time()-20}))
    boss.reconcile()
    assert stuck.poll() is not None
    for running in boss.running.values():
        running.process.kill()
        running.process.wait()


def test_sample_run_can_be_checked_against_blind_labels(tmp_path):
    app = create_app(Settings(tmp_path / "ws"))
    with TestClient(app, base_url="http://127.0.0.1") as api:
        sample = api.post("/api/v1/sample").json()
        job = api.post("/api/v1/jobs", json={"video_id": sample["asset"]["id"], "config": sample["config"]}).json()
        for _ in range(300):
            job = api.get(f"/api/v1/jobs/{job['id']}").json()
            if job["status"] not in ("queued", "running"):
                break
            sleep(.1)
        assert job["status"] == "succeeded", job["error"]
        assert "setup_warnings" in job["summary"]
        assert api.get(f"/api/v1/assets/{sample['asset']['id']}/review.mp4").content[4:8] == b"ftyp"
        events = [row["event"] for row in api.get(f"/api/v1/jobs/{job['id']}/events").json()]
        labels = [{"line": e["line"], "direction": e["direction"], "time": e["crossing_time"]} for e in events]
        path = f"/api/v1/jobs/{job['id']}/assessments"
        missed = {"line": "Loading lane", "direction": "negative_to_positive", "time": 0.2}
        report = api.post(path, json={"reviewer": "ai", "end": 3.9, "labels": labels+[missed]}).json()["report"]
        assert report["overall"]["matched"] == 2 and report["overall"]["missed"] == 1
        assert report["verdict"] == "insufficient evidence" and report["reviewer"] == "ai"
        assert api.post(path, json={"reviewer": "ai", "end": 3.9, "labels": [missed | {"line": "x"}]}).status_code == 422
        assert len(api.get(f"/api/v1/assessments?job={job['id']}").json()) == 1
