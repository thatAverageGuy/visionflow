from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
from time import monotonic, sleep

from fastapi.testclient import TestClient
import pytest

from visionflow.api import Settings, create_app
from visionflow.fingerprint import digest
from visionflow.pipeline import Config, process
from visionflow.sample import SAMPLE, generate
from visionflow.workspace import Workspace


@pytest.fixture
def source(tmp_path):
    video = tmp_path / "sample.avi"
    generate(video)
    return video


def wait_for(client, key, statuses, timeout=15):
    deadline = monotonic()+timeout
    while monotonic()<deadline:
        row = client.get(f"/api/v1/jobs/{key}").json()
        if row["status"] in statuses:
            return row
        sleep(.05)
    pytest.fail(f"run stuck in state {row}")


def sample_job(client, **extra):
    sample = client.post("/api/v1/sample")
    assert sample.status_code == 201, sample.text
    data = sample.json()
    response = client.post("/api/v1/jobs",
                           json={"video_id":data["asset"]["id"], "config":data["config"], **extra})
    assert response.status_code == 202, response.text
    return response.json()


def settings(path, **kwargs):
    return Settings(path, allowed_hosts=("testserver",), **kwargs)


def test_operator_workflow_and_reopen(tmp_path):
    config = settings(tmp_path/"workspace")
    with TestClient(create_app(config)) as client:
        assert "Video analytics workspace" in client.get("/").text
        assert client.get("/app.js").status_code == 200
        assert client.get("/healthz").json()["status"] == "ok"
        job = sample_job(client, request_id="a"*32)
        key = job["id"]
        job = wait_for(client, key, {"succeeded","failed"})
        assert job["status"] == "succeeded", job
        summary=job["summary"]
        assert (summary["frames"],summary["events_count"],summary["dropped_frames"]) == (78,2,0)
        assert summary["stage_latency"]["decode"]["p95_ms"] > 0
        assert client.get(f"/api/v1/assets/{job['video_id']}/poster").headers["content-type"] == "image/jpeg"
        root=f"/api/v1/jobs/{key}"
        manifest=client.get(root+"/artifacts/manifest.json").json()
        raw=client.get(root+"/artifacts/events.jsonl").content
        assert manifest["artifacts"]["events.jsonl"]["sha256"] == sha256(raw).hexdigest()
        video=client.get(root+"/artifacts/annotated.mp4",headers={"Range":"bytes=0-63"})
        assert video.status_code == 206 and b"ftyp" in video.content
        a, b = client.get(root+"/events").json()
        assert client.get(root+"/events?after=0&limit=1").json() == [b]
        assert client.get(root+"/events?gate=unassigned").json() == []
        changed = client.put(root+"/events/0/review",json={"revision":0,"decision":"accepted","note":"Checked"})
        assert changed.json()["revision"] == 1
        assert client.put(root+"/events/0/review",json={"revision":0,"decision":"rejected"}).status_code == 409
        assert client.get(root+"/events/0/review").json()[0]["note"] == "Checked"
        assert client.get(root+"/events").json()[0]["event"] == a["event"]
        assert client.post(root+"/cancel").status_code == 409
        repeated=client.post("/api/v1/jobs",json={"video_id":job["video_id"],"config":job["config"],"request_id":"a"*32})
        assert repeated.json()["id"] == key
    with TestClient(create_app(config, start_worker=False)) as reopened:
        assert reopened.get(root).json()["status"] == "succeeded"
        assert reopened.get(root+"/events").json()[0]["review"]["decision"] == "accepted"


def test_upload_dedup_and_invalid_inputs(tmp_path, source):
    with TestClient(create_app(settings(tmp_path/"workspace", max_bytes=source.stat().st_size+1),
                               start_worker=False)) as client:
        endpoint="/api/v1/assets/video"
        content=source.read_bytes()
        a=client.post(endpoint,content=content,headers={"X-Filename":"first.avi"})
        b=client.post(endpoint,content=content,headers={"X-Filename":"duplicate.avi"})
        assert a.status_code == b.status_code == 201, (a.text,b.text)
        assert a.json()["id"] == b.json()["id"]
        assert client.post(endpoint,content=content+b"12",headers={"X-Filename":"large.avi"}).status_code == 413
        assert client.post(endpoint,content=b"pretend",headers={"X-Filename":"bad.avi"}).status_code == 422
        assert client.post(endpoint,content=content,headers={"X-Filename":"file.exe"}).status_code == 415
        assert client.post(endpoint,content=content,headers={"X-Filename":"bad.avi","Origin":"https://other.invalid"}).status_code == 403
        job = {"video_id":a.json()["id"],"config":SAMPLE}
        invalid=job | {"config":SAMPLE | {"gates":[{"name":"g","start":[0,1],"end":[900,1]}]}}
        assert client.post("/api/v1/jobs",json=invalid).status_code == 422
        assert len(client.get("/api/v1/assets").json()) == 1


def test_cancel_queue_limit_and_retry_lineage(tmp_path):
    with TestClient(create_app(settings(tmp_path/"workspace",max_active=1),start_worker=False)) as client:
        job=sample_job(client)
        key=job["id"]
        endpoint=f"/api/v1/jobs/{key}"
        assert client.post("/api/v1/jobs",json={"video_id":job["video_id"],"config":job["config"]}).status_code == 429
        assert client.post(endpoint+"/cancel").json()["status"] == "canceled"
        retry=client.post(endpoint+"/retry").json()
        assert retry["parent"] == key and retry["status"] == "queued"
        assert client.get("/api/v1/jobs",params={"before":retry["id"],"limit":1}).json()[0]["id"] == key


def test_worker_failure_keeps_artifacts_private(tmp_path):
    with TestClient(create_app(settings(tmp_path/"workspace",max_frames=4))) as client:
        job=sample_job(client)
        result=wait_for(client,job["id"],{"failed","succeeded"})
        assert result["status"] == "failed"
        assert "frame limit" in result["error"]
        assert client.get(f"/api/v1/jobs/{job['id']}/artifacts/events.jsonl").status_code == 404


def test_concurrent_idempotency_and_recovery(tmp_path, source):
    work=Workspace(tmp_path/"workspace")
    work.prepare()
    temp=tmp_path/"temporary.avi"
    temp.write_bytes(source.read_bytes())
    video=work.register(temp,kind="video",name="fixture.avi",suffix=".avi",
                        digest=digest(source),size=source.stat().st_size,metadata={})
    with ThreadPoolExecutor(max_workers=5) as threads:
        jobs=list(threads.map(lambda _:work.submit(video["id"],None,SAMPLE,"shared-id"), range(12)))
    assert len({job["id"] for job in jobs}) == 1
    key=work.claim()["id"]
    assert work.claim() is None
    work.recover()
    assert work.job(key)["status"] == "failed"
    assert work.job(key)["error"] == "Worker interrupted"


def test_streamed_cache_and_bounded_capture(tmp_path, source):
    from visionflow.video import frames
    cache=tmp_path/"replay.jsonl"
    with cache.open("w") as sink:
        sink.write(json.dumps({"schema":"visionflow.detections/v1","video_sha256":digest(source)})+"\n")
        for index,timestamp,_ in frames(source):
            sink.write(json.dumps({"frame":index,"time":timestamp,"boxes":[]})+"\n")
    events,timing=io.StringIO(),io.StringIO()
    report=process(source,Config.model_validate(SAMPLE | {"method":"sort"}),
                   cache=cache,sink=events,timing_sink=timing,collect=False)
    assert report["frames"] == len(timing.getvalue().splitlines()) == 78
    assert report["events"] == report["stages_ns"] == []
    with cache.open("a") as sink:
        sink.write("{}\n")
    with pytest.raises(ValueError,match="extra rows"):
        process(source,Config.model_validate(SAMPLE | {"method":"sort"}),cache=cache,collect=False)


def test_inflight_cancel_and_review_export(tmp_path):
    with TestClient(create_app(settings(tmp_path/"workspace"))) as client:
        sample=client.post("/api/v1/sample").json()
        payload={"video_id":sample["asset"]["id"],"config":sample["config"]}
        initial=client.post("/api/v1/jobs",json=payload).json()
        waited=wait_for(client,initial["id"],{"running","succeeded","failed"})
        assert waited["status"] == "running"
        key=initial["id"]
        assert client.post(f"/api/v1/jobs/{key}/cancel").status_code == 200
        assert wait_for(client,key,{"canceled","failed","succeeded"})["status"] == "canceled"
        assert client.get(f"/api/v1/jobs/{key}/artifacts/manifest.json").status_code == 404
        first,second=[client.post("/api/v1/jobs",json=payload).json()["id"] for _ in range(2)]
        for job in (first,second):
            assert wait_for(client,job,{"succeeded","failed"})["status"] == "succeeded"
        comparison=client.get("/api/v1/compare",params={"baseline":first,"candidate":second})
        assert comparison.status_code==200 and [row["delta"] for row in comparison.json()["counts"]]==[0,0]
        review=client.put(f"/api/v1/jobs/{second}/events/0/review",
                          json={"revision":0,"decision":"rejected","note":"Review audit"})
        assert review.status_code == 200
        exported=client.get(f"/api/v1/jobs/{second}/reviews.jsonl")
        row=json.loads(exported.content)
        assert row["sequence"]==0 and row["review"]["decision"]=="rejected"


def test_conflicting_idempotent_request(tmp_path):
    with TestClient(create_app(settings(tmp_path/"workspace"),start_worker=False)) as client:
        job=sample_job(client,request_id="b"*32)
        response=client.post("/api/v1/jobs",json={
            "video_id":job["video_id"],"request_id":"b"*32,
            "config":job["config"] | {"camera":"different"},
        })
        assert response.status_code == 409


def test_sample_snapshot_uses_actual_transcode(tmp_path):
    with TestClient(create_app(settings(tmp_path/"workspace"),start_worker=False)) as client:
        asset=client.post("/api/v1/sample").json()["asset"]
        assert asset["metadata"]["width"]==576 and asset["metadata"]["fps"]==20
        blob=client.get(f"/api/v1/assets/{asset['id']}/poster")
        assert blob.content.startswith(b"\xff\xd8")


def test_frame_sampling_calls_detector_only_on_configured_frames(source):
    class EmptyDetector:
        calls = 0
        def detect(self, image):
            self.calls += 1
            return ()
    detector=EmptyDetector()
    config=Config.model_validate(SAMPLE | {"method":"sort","detect_every":3})
    result=process(source,config,box_detector=detector,collect=False)
    assert result["frames"]==78 and detector.calls==result["detection_frames"]==26
    assert result["events_count"]==0
    with pytest.raises(ValueError,match="sampling"):
        Config.model_validate(SAMPLE | {"method":"sort","fps":5,"detect_every":3})


def test_independent_assessment_preserves_missing_direction_and_rejects_bad_labels(tmp_path):
    from visionflow.metrics import assess

    labels=tmp_path/"labels.jsonl"
    predictions=tmp_path/"predictions.jsonl"
    labels.write_text('{"line":"gate","direction":"negative_to_positive","time":1}\n')
    predictions.write_text('{"line":"gate","direction":"negative_to_positive","time":1.4,"crossing_time":1.1}\n')
    assert assess(labels,predictions,.15)["overall"]["f1"]==0
    scored=assess(labels,predictions,.15,"crossing_time")
    assert scored["overall"]["f1"]==1 and len(scored["by_line_and_direction"])==2
    labels.write_text('{"line":"gate","direction":"negative_to_positive","time":NaN}\n')
    with pytest.raises(ValueError,match="labels.jsonl:1"):
        assess(labels,predictions,.15)


def test_run_refuses_modified_asset(tmp_path, source):
    from visionflow.execute import execute

    out=tmp_path/"out"
    out.mkdir()
    request={"video":str(source),"output":str(out),"config":SAMPLE,"cache":None,
             "weights":None,"max_frames":100,"job_id":"modified","inputs":{"video":"0"*64}}
    with pytest.raises(ValueError, match="fingerprint changed"):
        execute(request)
    assert not list(out.iterdir())


def test_packaged_headless_pipeline(tmp_path, source, monkeypatch):
    from visionflow.__main__ import main
    import sys
    config=tmp_path/"config.json"
    config.write_text(json.dumps(SAMPLE))
    output=tmp_path/"headless"
    monkeypatch.setattr(sys,"argv",["visionflow","analyze",str(source),str(config),str(output)])
    main()
    result=json.loads((output/"manifest.json").read_text())
    assert result["inputs"]["video"]==digest(source)
    assert result["summary"]["events_count"]==2
    with pytest.raises(SystemExit):
        main()


def test_publication_rolls_back_event_index_when_artifact_rename_hits_enospc(tmp_path, source, monkeypatch):
    import errno
    import sqlite3
    from visionflow.workspace import Workspace

    work=Workspace(tmp_path/"space")
    work.prepare()
    first=tmp_path/"source-copy.avi"
    first.write_bytes(source.read_bytes())
    asset=work.register(first,kind="video",name="clip.avi",suffix=".avi",digest=digest(source),
                        size=source.stat().st_size,metadata={})
    job=work.submit(asset["id"],None,SAMPLE)
    work.claim()
    staging=tmp_path/"staging"
    staging.mkdir()
    (staging/"events.jsonl").write_text(json.dumps(
        {"line":"gate","direction":"negative_to_positive","category":2})+"\n")
    def exhaust(_path,_destination):
        raise OSError(errno.ENOSPC,"simulated full filesystem")
    monkeypatch.setattr(Path,"rename",exhaust)
    with pytest.raises(OSError) as error:
        work.publish(job["id"],staging,{})
    assert error.value.errno==errno.ENOSPC
    with sqlite3.connect(work.root/"workspace.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM events").fetchone()[0]==0
    assert not (work.root/"runs"/job["id"]).exists()


def test_zone_only_analysis_streams_zone_events(tmp_path, source):
    import io

    zones=io.StringIO()
    config=Config.model_validate(SAMPLE | dict(gates=[],zones=[
        dict(name="lane",vertices=[(200,70),(380,70),(380,240),(200,240)],initially_empty=True)
    ]))
    result=process(source,config,zone_sink=zones,collect=False)
    rows=list(map(json.loads,zones.getvalue().splitlines()))
    assert result["events_count"]==0
    assert {row["kind"] for row in rows} >= {"enter","exit"}
    assert result["zone_occupancy"]=={"lane":0}


def test_trajectory_sink_writes_track_points_and_boxes(source):
    import io, json
    from visionflow.detection import Box

    class Walker:
        frame = 0
        def detect(self, image):
            self.frame += 1
            return (Box(10+4*self.frame, 40, 20, 30, .9, 0),)
    config=Config.model_validate(SAMPLE | {"method":"bytetrack","classes":[0]})
    sink=io.StringIO()
    process(source,config,box_detector=Walker(),collect=False,track_sink=sink)
    rows=[json.loads(line) for line in sink.getvalue().splitlines()]
    assert rows and all(len(row["tracks"])==1 for row in rows)
    ids={row["tracks"][0]["id"] for row in rows}
    assert len(ids)==1
    xs=[row["tracks"][0]["point"][0] for row in rows]
    assert xs==sorted(xs) and rows[0]["tracks"][0]["box"][2]-rows[0]["tracks"][0]["box"][0]>0
    assert [row["frame"] for row in rows]==sorted(row["frame"] for row in rows)


def test_bottom_anchor_uses_box_bottom(source):
    import io, json
    from visionflow.detection import Box

    class Still:
        def detect(self, image):
            return (Box(20, 10, 20, 30, .9, 0),)
    for anchor, y in (("center", 25), ("bottom", 40)):
        config=Config.model_validate(SAMPLE | {"method":"bytetrack","classes":[0],"anchor":anchor})
        sink=io.StringIO()
        process(source,config,box_detector=Still(),collect=False,track_sink=sink)
        row=json.loads(sink.getvalue().splitlines()[-1])
        assert abs(row["tracks"][0]["point"][1]-y) < 1.5
