"""Bounded single-worker supervisor with durable process state."""
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic

from .fingerprint import digest
from .workspace import Conflict, Workspace, encode

log = logging.getLogger(__name__)


@dataclass
class Worker:
    workspace: Workspace
    weights: Path | None
    max_frames: int = 216_000
    deadline: int = 3600
    profile: dict | None = None
    stop: Event = field(default_factory=Event)
    wake: Event = field(default_factory=Event)
    thread: Thread | None = field(default=None, init=False)

    def start(self):
        self.thread = Thread(target=self.loop, name="visionflow-worker", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                log.error("worker did not stop within the shutdown budget")

    def loop(self):
        while not self.stop.is_set():
            self.wake.clear()
            try:
                job = self.workspace.claim()
                if job is not None:
                    self.run(job)
                    continue
            except Exception:
                log.exception("Worker loop could not advance")
            self.wake.wait(.3)

    @staticmethod
    def terminate(process):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def run(self, job):
        key = job["id"]
        try:
            with TemporaryDirectory(prefix=key+"-", dir=self.workspace.root / "staging") as path:
                work = Path(path)
                output = work / "result"
                output.mkdir()
                asset = self.workspace.asset(job["video_id"])
                cache = self.workspace.asset(job["cache_id"]) if job["cache_id"] else None
                weights = self.weights if not cache and job["config"]["method"] != "motion" else None
                request = dict(job_id=key, video=str(self.workspace.asset_path(asset)),
                               cache=str(self.workspace.asset_path(cache)) if cache else None,
                               weights=str(weights) if weights else None, config=job["config"],
                               output=str(output), max_frames=self.max_frames, deadline=self.deadline,
                               profile=self.profile if weights else None,
                               trajectories=job["config"]["method"] != "motion",
                               inputs={"video": asset["sha256"], "cache": cache and cache["sha256"],
                                       "weights": digest(weights) if weights else None})
                spec = work / "request.json"
                spec.write_text(encode(request))
                last_progress = None
                with (work / "worker.log").open("w") as output_log:
                    process = subprocess.Popen([sys.executable, "-m", "visionflow.execute",
                                                str(spec), str(os.getpid())],
                                               stdout=output_log, stderr=output_log, start_new_session=True)
                    started = monotonic()
                    try:
                        while process.poll() is None:
                            if self.stop.is_set():
                                raise RuntimeError("Worker shutdown interrupted the run")
                            if self.workspace.job(key)["cancel"]:
                                raise Conflict("Run canceled")
                            if monotonic()-started > self.deadline:
                                raise TimeoutError("Run exceeded its time budget")
                            progress = output / "progress.json"
                            if progress.is_file():
                                current = progress.read_text()
                                if current != last_progress:
                                    self.workspace.update_progress(key, json.loads(current))
                                    last_progress = current
                            self.stop.wait(.15)
                    finally:
                        if process.poll() is None:
                            self.terminate(process)
                if process.returncode != 0:
                    detail = output / "error.json"
                    if detail.is_file():
                        raise ValueError(json.loads(detail.read_text())["error"])
                    trace = work / "worker.log"
                    with trace.open("rb") as stream:
                        stream.seek(max(0, trace.stat().st_size-2048))
                        log.warning("Analysis process %s exited with code %s: %s", key,
                                    process.returncode, stream.read().decode(errors="replace").strip())
                    raise RuntimeError("Analysis process failed")
                summary = json.loads((output / "manifest.json").read_text())["summary"]
                self.workspace.publish(key, output, summary)
        except (Conflict, TimeoutError, ValueError, RuntimeError) as exc:
            self.workspace.fail(key, str(exc))
        except Exception:
            log.exception("Job failed: %s", key)
            self.workspace.fail(key, "Worker could not complete this run")
