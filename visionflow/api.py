"""Versioned API and operator workspace for local recorded-video jobs."""
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from importlib.resources import files
import json
from math import isfinite
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from urllib.parse import unquote, urlsplit

import anyio
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__
from .fingerprint import digest
from .limits import BodyLimit
from .pipeline import Config
from .platform_api import install
from .sample import SAMPLE, generate
from .worker import Worker
from .workspace import ARTIFACTS, Conflict, Missing, QueueFull, Workspace

MEDIA_FORMATS = {".avi": "avi", ".mkv": "matroska", ".mov": "mov", ".mp4": "mov", ".webm": "matroska"}
ASSET_ID = r"^[0-9a-f]{32}$"
Direction = Literal["negative_to_positive", "positive_to_negative"]


@dataclass(frozen=True)
class Settings:
    root: Path
    weights: Path | None = None
    max_bytes: int = 1024**3
    max_active: int = 16
    max_frames: int = 216_000
    timeout: int = 3600
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]")
    camera_hosts: tuple[str, ...] = ()
    alert_hosts: tuple[str, ...] = ()
    runtime: str = "auto"
    input_size: int = 640
    threshold: float = .1
    model: str = "yolox"
    reid: Path | None = None
    search_model: Path | None = None

    def profile(self) -> dict | None:
        """The one model setup that recorded jobs and live cameras both use."""
        if self.weights is None:
            return None
        return {"weights": str(self.weights), "runtime": self.runtime, "model": self.model,
                "input_size": self.input_size, "threshold": self.threshold,
                "reid": str(self.reid) if self.reid else None}


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video_id: str = Field(pattern=ASSET_ID)
    cache_id: str | None = Field(default=None, pattern=ASSET_ID)
    config: Config
    request_id: str | None = Field(default=None, pattern=ASSET_ID)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=0)
    decision: Literal["open", "accepted", "rejected"]
    note: str = Field(default="", max_length=2000)


def probe(path, suffix, poster):
    if suffix not in MEDIA_FORMATS:
        raise ValueError("supported video formats are AVI, MKV, MOV, MP4 and WebM")
    with path.open("rb") as source:
        header = source.read(16)
    signatures = {
        "avi": len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI ",
        "matroska": header.startswith(b"\x1a\x45\xdf\xa3"),
        "mov": header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free"),
    }
    format_name = MEDIA_FORMATS[suffix]
    if not signatures[format_name]:
        raise ValueError("video container does not match its extension")
    options = ["-v", "error", "-protocol_whitelist", "file", "-f", format_name]
    try:
        result = subprocess.run(
            ["ffprobe", *options, "-select_streams", "v:0", "-show_entries",
             "stream=width,height,avg_frame_rate,nb_frames:format=duration", "-of", "json", str(path)],
            check=True, capture_output=True, timeout=10)
        metadata = json.loads(result.stdout)
        stream = metadata["streams"][0]
        w, h = stream["width"], stream["height"]
        a, b = map(int, stream["avg_frame_rate"].split("/"))
        fps = a/b if b else None
        if not (1 <= w <= 4096 and 1 <= h <= 4096 and w*h <= 4096*2160):
            raise ValueError("video exceeds the supported frame dimensions")
        duration = float(metadata["format"].get("duration", 0))
        reported = str(stream.get("nb_frames", ""))
        frame_count = int(reported) if reported.isdigit() and int(reported) > 0 else None
        subprocess.run(["ffmpeg", "-nostdin", *options, "-threads", "1", "-filter_threads", "1",
                        "-noautorotate", "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
                        "-vf", "scale='min(960,iw)':-2", "-threads", "1", str(poster)],
                       check=True, capture_output=True, timeout=10)
        if not poster.is_file():
            raise ValueError("no decodable source frame")
        return dict(width=w, height=h, fps=fps if fps and 0 < fps <= 120 else None,
                    duration=duration if isfinite(duration) and duration > 0 else None,
                    frames=frame_count)
    except (subprocess.SubprocessError, KeyError, IndexError) as exc:
        raise ValueError("source video could not be decoded") from exc


def make_review_copy(source, target):
    temporary = target.with_suffix(".tmp")
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-protocol_whitelist", "file", "-i", str(source),
                        "-map", "0:v:0", "-an", "-vf", "scale='min(960,iw)':-2", "-fps_mode", "passthrough",
                        "-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-pix_fmt", "yuv420p",
                        "-g", "15", "-movflags", "+faststart", "-f", "mp4", str(temporary)],
                       check=True, capture_output=True, timeout=900)
        temporary.replace(target)
    except subprocess.SubprocessError as exc:
        raise Conflict("this recording could not be converted for review") from exc
    finally:
        temporary.unlink(missing_ok=True)


def create_app(settings: Settings, *, start_worker=True):
    workspace = Workspace(settings.root.resolve(), settings.max_active)
    worker = Worker(workspace, settings.weights, settings.max_frames, settings.timeout, settings.profile())
    assets_limit = anyio.CapacityLimiter(2)
    copies_limit = anyio.CapacityLimiter(1)

    @asynccontextmanager
    async def lifespan(_app):
        workspace.prepare()
        with (workspace.root / ".service.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("this workspace already has a service process") from exc
            if not which("ffmpeg") or not which("ffprobe"):
                raise RuntimeError("ffmpeg and ffprobe must be available on PATH")
            if settings.weights and not settings.weights.is_file():
                raise RuntimeError("configured weights file is missing")
            workspace.recover()
            platform.store.prepare()
            if start_worker:
                worker.start()
                platform.start()
            try:
                yield
            finally:
                if start_worker:
                    await anyio.to_thread.run_sync(platform.close)
                    await anyio.to_thread.run_sync(worker.close)

    app = FastAPI(title="VisionFlow", version=__version__, lifespan=lifespan)
    platform = app.state.platform = install(app, settings, workspace, worker)
    app.add_middleware(BodyLimit)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))

    @app.middleware("http")
    async def local_origin(request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-origin writes are disabled"}, 403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; media-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        return response

    async def missing(_request, exc):
        return JSONResponse({"detail": str(exc)}, 404)

    async def conflict(_request, exc):
        return JSONResponse({"detail": str(exc)}, 409)

    async def full(_request, exc):
        return JSONResponse({"detail": str(exc)}, 429)

    app.add_exception_handler(Missing, missing)
    app.add_exception_handler(Conflict, conflict)
    app.add_exception_handler(QueueFull, full)

    @app.get("/", include_in_schema=False)
    def index():
        return Response(files("visionflow").joinpath("web/index.html").read_bytes(), media_type="text/html")

    @app.get("/app.css", include_in_schema=False)
    def css():
        return Response(files("visionflow").joinpath("web/app.css").read_bytes(), media_type="text/css")

    @app.get("/app.js", include_in_schema=False)
    def js():
        return Response(files("visionflow").joinpath("web/app.js").read_bytes(), media_type="text/javascript")

    @app.get("/healthz")
    def health():
        with closing(workspace.connect()) as db:
            db.execute("SELECT 1").fetchone()
        return {"status": "ok", "version": __version__, "weights_available": settings.weights is not None,
                "max_upload_bytes": settings.max_bytes}

    @app.get("/api/v1/assets")
    def list_assets(limit: Annotated[int, Query(ge=1, le=200)] = 100):
        return workspace.assets(limit)

    @app.post("/api/v1/assets/{kind}", status_code=201)
    async def upload(kind: Literal["video", "cache"], request: Request):
        name = unquote(request.headers.get("x-filename", ""))
        name = Path(name.replace("\\", "/")).name
        if not name or len(name) > 160 or any(ord(char) < 32 for char in name):
            raise HTTPException(400, "send a valid X-Filename header")
        suffix = Path(name).suffix.lower()
        if (kind == "video" and suffix not in MEDIA_FORMATS
                or kind == "cache" and suffix not in {".json", ".jsonl"}):
            raise HTTPException(415, "unsupported asset extension")
        cap = min(settings.max_bytes, 32*1024**2) if suffix == ".json" else settings.max_bytes
        size = 0
        checksum = sha256()
        async with assets_limit:
            with TemporaryDirectory(prefix="upload-", dir=workspace.root / "staging") as directory:
                temporary = Path(directory) / ("input"+suffix)
                poster = Path(directory) / "poster.jpg"
                async with await anyio.open_file(temporary, "xb") as target:
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > cap:
                            raise HTTPException(413, "upload exceeds the size limit")
                        checksum.update(chunk)
                        await target.write(chunk)
                if not size:
                    raise HTTPException(400, "empty upload")
                try:
                    meta = await anyio.to_thread.run_sync(probe, temporary, suffix, poster) if kind == "video" else {}
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                asset = workspace.register(temporary, kind=kind, name=name, suffix=suffix,
                                           digest=checksum.hexdigest(), size=size, metadata=meta)
                if poster.is_file():
                    poster.replace(workspace.root / "assets" / (asset["id"]+".jpg"))
                return asset

    @app.post("/api/v1/sample", status_code=201)
    def sample():
        with TemporaryDirectory(prefix="sample-", dir=workspace.root / "staging") as directory:
            temporary = Path(directory) / "sample.avi"
            preview = Path(directory) / "poster.jpg"
            generate(temporary)
            asset = workspace.register(temporary, kind="video", name="Loading lane sample.avi",
                                       suffix=".avi", digest=digest(temporary), size=temporary.stat().st_size,
                                       metadata=probe(temporary, ".avi", preview))
            preview.replace(workspace.root / "assets" / (asset["id"]+".jpg"))
        return {"asset": asset, "config": SAMPLE}

    @app.get("/api/v1/assets/{key}/poster")
    def poster(key: str):
        asset = workspace.asset(key)
        path = workspace.root / "assets" / (asset["id"]+".jpg")
        if not path.is_file():
            raise Missing("poster is unavailable")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/v1/assets/{key}/review.mp4")
    async def review_copy(key: str):
        """A plain browser-playable copy, so labels are made without seeing results."""
        asset = workspace.asset(key)
        if asset["kind"] != "video":
            raise Missing("review copy is unavailable")
        path = workspace.root / "assets" / (asset["id"]+".review.mp4")
        async with copies_limit:
            if not path.is_file():
                await anyio.to_thread.run_sync(make_review_copy, workspace.asset_path(asset), path)
        return FileResponse(path, media_type="video/mp4")

    def submit(payload, parent=None):
        config = payload.config
        if config.method == "motion" and payload.cache_id:
            raise HTTPException(422, "motion jobs use the video without a detection cache")
        if config.method != "motion" and not (payload.cache_id or settings.weights):
            raise HTTPException(422, "box tracking needs a cache or configured YOLOX weights")
        asset = workspace.asset(payload.video_id)
        w, h = asset["metadata"].get("width", 0), asset["metadata"].get("height", 0)
        for gate in config.gates:
            if any(not (0 <= x < w and 0 <= y < h) for x, y in (gate.start, gate.end)):
                raise HTTPException(422, "gate endpoints must be inside the source frame")
        for zone in config.zones:
            if any(not (0 <= x < w and 0 <= y < h) for x, y in zone.vertices):
                raise HTTPException(422, "zone vertices must be inside the source frame")
        config_data = config.model_dump(mode="json")
        config_data["classes"] = sorted(config.classes)
        job = workspace.submit(payload.video_id, payload.cache_id, config_data, payload.request_id, parent)
        worker.wake.set()
        return job

    @app.post("/api/v1/jobs", status_code=202)
    def create_job(payload: Submission):
        return submit(payload)

    @app.get("/api/v1/jobs")
    def list_jobs(limit: Annotated[int, Query(ge=1, le=100)] = 50, before: str | None = None):
        return workspace.jobs(limit, before)

    @app.get("/api/v1/compare")
    def compare(baseline: str, candidate: str):
        return workspace.compare(baseline, candidate)

    @app.get("/api/v1/jobs/{key}/reviews.jsonl")
    def reviews(key: str):
        if workspace.job(key)["status"] != "succeeded":
            raise Missing("review export is unavailable")
        return StreamingResponse(workspace.export_review(key), media_type="application/x-ndjson",
                                 headers={"Content-Disposition": 'attachment; filename="reviews.jsonl"'})

    @app.get("/api/v1/jobs/{key}")
    def get_job(key: str):
        return workspace.job(key)

    @app.post("/api/v1/jobs/{key}/cancel")
    def cancel(key: str):
        return workspace.cancel(key)

    @app.post("/api/v1/jobs/{key}/retry", status_code=202)
    def retry(key: str):
        job = workspace.job(key)
        if job["status"] not in {"failed", "canceled"}:
            raise Conflict("only failed or canceled jobs can be retried")
        return submit(Submission(video_id=job["video_id"], cache_id=job["cache_id"], config=job["config"]), key)

    @app.get("/api/v1/jobs/{key}/artifacts/{name}")
    def artifact(key: str, name: str):
        path = workspace.artifact(key, name)
        return FileResponse(path, media_type=ARTIFACTS[name],
                            filename=name if name != "annotated.mp4" else None)

    @app.get("/api/v1/jobs/{key}/events")
    def events(key: str, after: Annotated[int, Query(ge=-1)] = -1,
               limit: Annotated[int, Query(ge=1, le=250)] = 100,
               gate: str | None = None, direction: Direction | None = None):
        return workspace.events(key, after, limit, gate, direction)

    @app.put("/api/v1/jobs/{key}/events/{seq}/review")
    def review(key: str, seq: int, payload: Review):
        return workspace.review(key, seq, payload.revision, payload.decision, payload.note)

    @app.get("/api/v1/jobs/{key}/events/{seq}/review")
    def history(key: str, seq: int):
        return workspace.review_history(key, seq)

    return app
