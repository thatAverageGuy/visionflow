"""Live camera, alert, evidence, accuracy and access endpoints."""
from collections import deque
from pathlib import Path
import shutil
from threading import BoundedSemaphore, Lock
from time import monotonic, time
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

import anyio
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .accuracy import accuracy_report
from .config import Config
from .delivery import DeliveryError, Destination, Dispatcher, check_destination
from .fingerprint import digest
from .live import check_source
from .objects import GRID_HEIGHT, GRID_WIDTH
from .rules import Rule, check_rules
from .store import SESSION_SECONDS, Store
from .supervisor import Supervisor, request_once
from .textsearch import Indexer, TextSearch, rank
from .workspace import Conflict, Missing

COOKIE = "visionflow_session"
OPEN_PATHS = {"/", "/app.css", "/app.js", "/healthz", "/api/v1/session"}
KEY = r"^[0-9a-f]{32}$"
MAX_CAMERAS = 16


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SignIn(Strict):
    name: str = Field(max_length=60)
    password: str = Field(max_length=200)


class NewCamera(Strict):
    name: str = Field(min_length=1, max_length=100)
    url: str = Field(min_length=8, max_length=500)


class CameraUpdate(Strict):
    revision: int = Field(ge=1)
    config: Config | None = None
    rules: list[Rule] | None = None
    enabled: bool | None = None
    event_days: int | None = Field(default=None, ge=1, le=3650)
    evidence_days: int | None = Field(default=None, ge=1, le=365)


class SampleRequest(Strict):
    seconds: int = Field(ge=10, le=600)


class AlertReview(Strict):
    state: Literal["open", "confirmed", "false_alarm"]
    note: str = Field(default="", max_length=2000)


class Label(Strict):
    line: str = Field(min_length=1, max_length=100)
    direction: Literal["negative_to_positive", "positive_to_negative"]
    time: float = Field(ge=0, allow_inf_nan=False)


class Assessment(Strict):
    reviewer: Literal["person", "ai"]
    start: float = Field(default=0, ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    tolerance: float = Field(default=1.0, gt=0, le=5)
    labels: list[Label] = Field(max_length=5000)


class Throttle:
    """Slow down password guessing.

    Five attempts per name and client address are allowed a minute. An attempt
    is counted before the password is checked, so parallel guesses count too.
    Each check needs 32 MiB, so only two run at once.
    """

    def __init__(self):
        self.attempts: dict[tuple[str, str], deque] = {}
        self.lock = Lock()
        self.hashing = BoundedSemaphore(2)

    def admit(self, key):
        with self.lock:
            now = monotonic()
            recent = self.attempts.pop(key, None) or deque()
            while recent and now-recent[0] > 60:
                recent.popleft()
            allowed = len(recent) < 5
            if allowed:
                recent.append(now)
            self.attempts[key] = recent  # most recently used last
            while len(self.attempts) > 1000:
                del self.attempts[next(iter(self.attempts))]
            return allowed

    def succeeded(self, key):
        with self.lock:
            self.attempts.pop(key, None)


def public_camera(camera, status=None):
    """Hide stream credentials and paths from every API response."""
    source = urlsplit(camera["url"])
    port = f":{source.port}" if source.port else ""
    record = {k: v for k, v in camera.items() if k != "url"}
    record["source"] = f"rtsp://{source.hostname}{port}/…"
    if not camera["config"]:
        record["status"] = {"state": "needs setup"}
    elif not camera["enabled"]:
        record["status"] = {"state": "off"}
    else:
        record["status"] = status or {"state": "starting"}
    return record


def check_geometry(config, width, height):
    points = [p for gate in config.gates for p in (gate.start, gate.end)]
    points += [p for zone in config.zones for p in zone.vertices]
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in points):
        raise HTTPException(422, "lines and areas must be inside the camera frame")


class Platform:
    """Background services that run beside the API."""

    def __init__(self, store, supervisor, alert_hosts, search=None):
        self.store, self.supervisor, self.alert_hosts = store, supervisor, alert_hosts
        self.dispatcher = self.indexer = None
        self.search = search

    def start(self):
        self.supervisor.start()
        self.dispatcher = Dispatcher(self.store.deliveries, self.store.destination, self.alert_hosts)
        self.dispatcher.start()
        if self.search is not None:
            self.indexer = Indexer(self.store, self.search, self.store.root / "cameras")
            self.indexer.start()

    def close(self):
        self.supervisor.close()
        if self.indexer is not None:
            self.indexer.close()
        if self.dispatcher is not None:
            self.dispatcher.close()


def install(app: FastAPI, settings, workspace, worker) -> "Platform":
    store = Store(settings.root.resolve())
    model = settings.profile()
    supervisor = Supervisor(store, settings.camera_hosts, model)
    throttle = Throttle()
    probes = anyio.CapacityLimiter(2)
    directory = store.root / "cameras"
    search = TextSearch(settings.search_model) if settings.search_model else None

    @app.middleware("http")
    async def access(request: Request, call_next):
        path = request.url.path
        request.state.user = "local operator"
        if path not in OPEN_PATHS and await anyio.to_thread.run_sync(store.has_users):
            user = await anyio.to_thread.run_sync(store.session, request.cookies.get(COOKIE, ""))
            if user is None:
                return JSONResponse({"detail": "sign in to continue"}, 401)
            if request.method not in ("GET", "HEAD") and user["role"] != "admin":
                return JSONResponse({"detail": "this account can view but not change things"}, 403)
            request.state.user = user["name"]
        response = await call_next(request)
        if path not in OPEN_PATHS and request.method not in ("GET", "HEAD") and response.status_code < 400:
            await anyio.to_thread.run_sync(store.log, request.state.user, request.method, path)
        return response

    @app.get("/api/v1/session")
    def session(request: Request):
        required = store.has_users()
        user = store.session(request.cookies.get(COOKIE, "")) if required else None
        return {"sign_in_required": required, "user": user,
                "role": user["role"] if user else None if required else "admin",
                "camera_hosts": [] if required and user is None else list(settings.camera_hosts), "detector": model is not None,
                "text_search": search is not None}

    @app.post("/api/v1/session")
    def sign_in(payload: SignIn, request: Request):
        key = payload.name, request.client.host if request.client else ""
        if not throttle.admit(key):
            raise HTTPException(429, "too many attempts; wait a minute")
        with throttle.hashing:
            token = store.sign_in(payload.name, payload.password)
        if token is None:
            raise HTTPException(401, "wrong name or password")
        throttle.succeeded(key)
        store.log(payload.name, "SIGN IN")
        response = JSONResponse({"user": store.session(token)})
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https")
        return response

    @app.delete("/api/v1/session")
    def sign_out(request: Request):
        store.sign_out(request.cookies.get(COOKIE, ""))
        response = JSONResponse({"user": None})
        response.delete_cookie(COOKIE)
        return response

    @app.get("/api/v1/cameras")
    def cameras():
        return [public_camera(c, store.status(c["id"])) for c in store.cameras()]

    @app.post("/api/v1/cameras", status_code=201)
    async def add_camera(payload: NewCamera):
        if not settings.camera_hosts:
            raise HTTPException(422, "start the service with --camera-host to allow camera addresses")
        try:
            check_source(payload.url, frozenset(settings.camera_hosts))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if len(store.cameras()) >= MAX_CAMERAS:
            raise Conflict("camera limit reached")
        directory.mkdir(exist_ok=True)
        temporary = directory / f"probe-{uuid4().hex}.jpg"
        try:
            found = await anyio.to_thread.run_sync(lambda: request_once(
                {"mode": "probe", "url": payload.url, "hosts": list(settings.camera_hosts),
                 "snapshot": str(temporary)}, 15), limiter=probes)
            camera = store.add_camera(payload.name.strip(), payload.url, found["width"], found["height"], found["fps"])
            (directory / camera["id"]).mkdir()
            temporary.replace(directory / camera["id"] / "snapshot.jpg")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        finally:
            temporary.unlink(missing_ok=True)
        return public_camera(camera)

    @app.get("/api/v1/cameras/{key}")
    def camera(key: str):
        return public_camera(store.camera(key), store.status(key))

    @app.patch("/api/v1/cameras/{key}")
    def update(key: str, payload: CameraUpdate):
        current = store.camera(key)
        config = payload.config or (Config.model_validate(current["config"]) if current["config"] else None)
        fields = {k: getattr(payload, k) for k in ("enabled", "event_days", "evidence_days")
                  if getattr(payload, k) is not None}
        if payload.config:
            check_geometry(payload.config, current["width"], current["height"])
            if payload.config.method != "motion" and model is None:
                raise HTTPException(422, "box tracking needs the service to be started with --weights")
            data = payload.config.model_dump(mode="json")
            data["classes"] = sorted(payload.config.classes)
            fields["config"] = data
        rules = payload.rules if payload.rules is not None else [Rule.model_validate(r) for r in current["rules"]]
        if rules:
            if config is None:
                raise HTTPException(422, "draw a line or area before adding rules")
            try:
                check_rules(rules, config)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
        if payload.rules is not None:
            fields["rules"] = [rule.model_dump(mode="json") for rule in rules]
        if payload.enabled and config is None:
            raise HTTPException(422, "draw a line or area before turning the camera on")
        if not fields:
            raise HTTPException(422, "nothing to update")
        camera = store.update_camera(key, payload.revision, **fields)
        supervisor.wake.set()
        return public_camera(camera, store.status(key))

    @app.delete("/api/v1/cameras/{key}")
    async def remove(key: str):
        current = store.camera(key)
        if current["enabled"]:
            store.update_camera(key, current["revision"], enabled=False)
        supervisor.wake.set()
        with anyio.move_on_after(25):
            while key in supervisor.running:
                await anyio.sleep(.1)
        if key in supervisor.running:
            raise Conflict("camera is still stopping; try again")
        store.delete_camera(key)
        await anyio.to_thread.run_sync(lambda: shutil.rmtree(directory / key, ignore_errors=True))
        return {"deleted": key}

    def restart_cameras():
        """Camera processes read their destinations at start; a new revision reloads them."""
        for row in store.cameras():
            if row["enabled"]:
                store.update_camera(row["id"], row["revision"], enabled=True)
        supervisor.wake.set()

    def picture(key, name):
        store.camera(key)
        path = directory / key / name
        if not path.is_file():
            raise Missing("no picture from this camera yet")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/cameras/{key}/snapshot.jpg")
    def snapshot(key: str):
        return picture(key, "snapshot.jpg")

    @app.get("/api/v1/cameras/{key}/frame.jpg")
    def frame(key: str):
        response = picture(key, "latest.jpg")
        # Tells the camera process someone is watching, so it refreshes faster.
        (directory / key / "viewer").touch()
        return response

    @app.get("/api/v1/cameras/{key}/counts")
    def counts(key: str, hours: Annotated[int, Query(ge=1, le=24*90)] = 24,
               shift: Annotated[int, Query(ge=-50400, le=50400)] = 0):
        store.camera(key)
        now = time()
        return store.counts(key, now-hours*3600, now+1, 3600 if hours <= 72 else 86400, shift)

    @app.get("/api/v1/cameras/{key}/events")
    def events(key: str, before: int | None = None, limit: Annotated[int, Query(ge=1, le=200)] = 50):
        store.camera(key)
        return store.recent_events(key, before, limit)

    # Search and trends. Times are Unix seconds.
    Moment = Annotated[float | None, Query(ge=0, le=1e11, allow_inf_nan=False)]
    Classes = Annotated[list[int] | None, Query(max_length=10)]
    Text = Annotated[str | None, Query(max_length=100)]

    @app.get("/api/v1/search/events")
    def search_events(camera: Text = None, kind: Literal["crossing", "enter", "exit", "censored"] | None = None,
                      place: Text = None, category: Classes = None,
                      direction: Literal["negative_to_positive", "positive_to_negative"] | None = None,
                      since: Moment = None, until: Moment = None, before: int | None = None,
                      limit: Annotated[int, Query(ge=1, le=200)] = 50):
        return store.search_events(camera=camera, kind=kind, place=place, categories=category,
                                   direction=direction, since=since, until=until, before=before, limit=limit)

    def with_clips(rows):
        """Attach the evidence clip that shows each object, where one was kept."""
        for row in rows:
            row["clip"] = (store.clip_for(row["camera"], row["epoch"], row["first"])
                           or store.clip_for(row["camera"], row["epoch"], row["last"]))
        return rows

    @app.get("/api/v1/search/objects")
    def search_objects(camera: Text = None, place: Text = None, category: Classes = None,
                       since: Moment = None, until: Moment = None, before: int | None = None,
                       limit: Annotated[int, Query(ge=1, le=200)] = 50):
        return with_clips(store.objects(camera=camera, place=place, categories=category, since=since,
                                        until=until, before=before, limit=limit))

    @app.get("/api/v1/search/text")
    def search_text(q: Annotated[str, Query(min_length=2, max_length=200)], camera: Text = None,
                    place: Text = None, since: Moment = None, until: Moment = None,
                    limit: Annotated[int, Query(ge=1, le=100)] = 24):
        if search is None:
            raise HTTPException(422, "start the service with --search-model to search by description")
        # The newest 20,000 matches of the filters are ranked.
        rows = store.objects(camera=camera, place=place, since=since, until=until, limit=20_000,
                             with_embedding=True)
        return with_clips(rank(search.query(q), rows, limit))

    @app.get("/api/v1/objects/{key}.jpg")
    def object_picture(key: str):
        rows = store.objects(key=key, limit=1)
        path = directory / rows[0]["camera"] / "objects" / f"{rows[0]['id']}.jpg" if rows else None
        if path is None or not rows[0]["thumb"] or not path.is_file():
            raise Missing("no picture of this object")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/v1/cameras/{key}/heatmap")
    def heatmap(key: str, hours: Annotated[int, Query(ge=1, le=24*90)] = 24):
        store.camera(key)
        now = time()
        cells = store.heatmap(key, now-hours*3600, now, (GRID_HEIGHT, GRID_WIDTH))
        return {"width": GRID_WIDTH, "height": GRID_HEIGHT, "peak": int(cells.max()), "cells": cells.tolist()}

    @app.get("/api/v1/cameras/{key}/trends")
    def trends(key: str, days: Annotated[int, Query(ge=1, le=90)] = 7,
               shift: Annotated[int, Query(ge=-50400, le=50400)] = 0):
        store.camera(key)
        return store.trends(key, time()-days*86400, shift)

    @app.post("/api/v1/cameras/{key}/samples", status_code=202)
    async def record_sample(key: str, payload: SampleRequest):
        """Record the camera and analyze it with the camera's own settings."""
        camera = store.camera(key)
        if not camera["config"]:
            raise HTTPException(422, "draw a line or area first")
        output = workspace.root / "staging" / f"camera-{uuid4().hex}.mkv"
        poster = output.with_suffix(".jpg")
        try:
            from .api import probe
            try:
                await anyio.to_thread.run_sync(lambda: request_once(
                    {"mode": "sample", "url": camera["url"], "hosts": list(settings.camera_hosts),
                     "seconds": payload.seconds, "output": str(output)}, payload.seconds+30), limiter=probes)
                metadata = await anyio.to_thread.run_sync(probe, output, ".mkv", poster)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            asset = workspace.register(output, kind="video", name=f"{camera['name']} sample.mkv", suffix=".mkv",
                                       digest=digest(output), size=output.stat().st_size, metadata=metadata)
            poster.replace(workspace.root / "assets" / (asset["id"]+".jpg"))
        finally:
            output.unlink(missing_ok=True)
            poster.unlink(missing_ok=True)
        job = workspace.submit(asset["id"], None, camera["config"] | {"expected_frames": None})
        worker.wake.set()
        return job

    @app.get("/api/v1/alerts")
    def alerts(camera: str | None = None, state: Literal["open", "confirmed", "false_alarm"] | None = None,
               before: int | None = None, limit: Annotated[int, Query(ge=1, le=200)] = 50):
        return store.alerts(camera=camera, state=state, before=before, limit=limit)

    @app.put("/api/v1/alerts/{key}")
    def review(key: str, payload: AlertReview, request: Request):
        return store.review_alert(key, payload.state, payload.note, request.state.user)

    @app.get("/api/v1/destinations")
    def destinations():
        """Where alerts are sent. Webhook addresses can be secrets, so only the host is shown."""
        return [{"id": d.id, "name": d.name, "kind": d.kind, "enabled": d.enabled,
                 "target": urlsplit(d.url).hostname if d.url else f"{d.host}:{d.port}/{d.topic}",
                 "signed": d.secret is not None} for d in store.destinations()]

    @app.post("/api/v1/destinations", status_code=201)
    async def add_destination(request: Request):
        # Validated by hand: the framework's own 422 body would echo a rejected secret.
        try:
            destination = Destination.model_validate({**await request.json(), "id": uuid4().hex})
            check_destination(destination, settings.alert_hosts)
        except ValidationError as exc:
            detail = ". ".join(item["msg"] for item in exc.errors(include_input=False, include_url=False))
            raise HTTPException(422, detail) from None
        except (ValueError, TypeError, DeliveryError) as exc:
            detail = str(exc) if isinstance(exc, DeliveryError) else "invalid destination"
            raise HTTPException(422, detail) from None
        await anyio.to_thread.run_sync(store.add_destination, destination)
        restart_cameras()
        return {"id": destination.id, "name": destination.name}

    @app.delete("/api/v1/destinations/{key}")
    def remove_destination(key: str):
        store.delete_destination(key)
        restart_cameras()
        return {"deleted": key}

    @app.get("/api/v1/deliveries")
    def deliveries(limit: Annotated[int, Query(ge=1, le=200)] = 50):
        return store.deliveries.deliveries(limit)

    @app.get("/api/v1/clips/{key}.mp4")
    def clip(key: str):
        record = store.clip(key)
        path = directory / record["camera"] / "evidence" / f"{record['id']}.mp4"
        if not path.is_file():
            if record["state"] == "recording":
                raise Conflict("this clip is still being recorded")
            raise Missing("evidence clip has expired")
        return FileResponse(path, media_type="video/mp4")

    @app.post("/api/v1/jobs/{key}/assessments", status_code=201)
    def assess(key: str, payload: Assessment):
        """Score a finished run against labels made without seeing its events."""
        job = workspace.job(key)
        if job["status"] != "succeeded":
            raise Conflict("only completed runs can be checked")
        if payload.end <= payload.start:
            raise HTTPException(422, "the labelled section must have a length")
        names = {gate["name"] for gate in job["config"]["gates"]}
        if any(label.line not in names or not payload.start <= label.time <= payload.end
               for label in payload.labels):
            raise HTTPException(422, "labels must use this run's lines and fall inside the labelled section")
        predicted, after = [], -1
        while page := workspace.events(key, after, 250):
            after = page[-1]["sequence"]
            for row in page:
                event = row["event"]
                at = event["crossing_time"] if event["crossing_time"] is not None else event["time"]
                if payload.start <= at <= payload.end:
                    predicted.append({"line": event["line"], "direction": event["direction"], "time": at,
                                      "category": event["category"]})
        truth = [label.model_dump() for label in payload.labels]
        report = accuracy_report(truth, predicted, tolerance=payload.tolerance,
                                 reviewed_seconds=payload.end-payload.start, reviewer=payload.reviewer,
                                 setup=(job["summary"] or {}).get("setup_warnings"))
        return store.add_assessment(key, job["config"]["camera"], payload.reviewer, truth, report)

    @app.get("/api/v1/assessments")
    def assessments(job: str | None = None, camera: str | None = None):
        return store.assessments(job, camera)

    @app.get("/api/v1/audit")
    def audit(limit: Annotated[int, Query(ge=1, le=500)] = 100):
        return store.rows("SELECT * FROM audit ORDER BY seq DESC LIMIT ?", limit)

    return Platform(store, supervisor, settings.alert_hosts, search)
