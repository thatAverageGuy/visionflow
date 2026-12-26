"""Keep one healthy process per enabled camera, and apply retention."""
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, time

from .store import Store
from .worker import Worker

log = logging.getLogger(__name__)


def request_once(request, timeout):
    """Run a short probe or sample request in its own process."""
    process = subprocess.Popen([sys.executable, "-m", "visionflow.camera_worker", str(os.getpid())],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               text=True, start_new_session=True)
    try:
        output, _ = process.communicate(json.dumps(request)+"\n", timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ValueError("camera did not respond in time") from None
    finally:
        if process.poll() is None:
            Worker.terminate(process)
    lines = output.strip().splitlines()
    result = json.loads(lines[-1]) if lines else {"error": "camera request failed"}
    if "error" in result:
        raise ValueError(f"camera could not be read ({result['error']})")
    return result


@dataclass
class Running:
    process: subprocess.Popen
    revision: int
    started: float


@dataclass
class Supervisor:
    store: Store
    hosts: tuple[str, ...]
    model: dict | None = None
    stale_after: float = 10
    start_grace: float = 60
    stop: Event = field(default_factory=Event)
    wake: Event = field(default_factory=Event)
    running: dict[str, Running] = field(default_factory=dict)
    retry: dict[str, tuple[int, float]] = field(default_factory=dict)
    thread: Thread | None = None

    def start(self):
        self.thread = Thread(target=self.loop, name="camera-supervisor", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.thread is not None:
            self.thread.join(30)

    def loop(self):
        swept = -1e9
        while not self.stop.is_set():
            self.wake.clear()
            try:
                self.reconcile()
                if monotonic()-swept >= 600:
                    self.sweep()
                    swept = monotonic()
            except Exception:
                log.exception("Camera supervision step failed")
            self.wake.wait(.5)
        for running in self.running.values():
            running.process.terminate()
        for key in list(self.running):
            self.halt(key)

    def reconcile(self):
        cameras = {c["id"]: c for c in self.store.cameras() if c["enabled"] and c["config"]}
        statuses = {key: self.store.status(key) for key in self.running}
        for key, running in list(self.running.items()):
            camera = cameras.get(key)
            code = running.process.poll()
            age = monotonic()-running.started
            beat = statuses.get(key, {}).get("heartbeat", 0)
            silent = time()-max(beat, time()-age)
            if camera is None or camera["revision"] != running.revision:
                self.halt(key)
                self.retry.pop(key, None)
                if camera is None:
                    continue
            elif code is not None:
                log.warning("Camera %s exited with code %s", key, code)
                del self.running[key]
                self.back_off(key, age)
            elif silent > (self.start_grace if statuses.get(key, {}).get("state") == "starting"
                           else self.stale_after):
                log.warning("Camera %s stopped responding", key)
                running.process.kill()
                self.halt(key)
                self.back_off(key, age)
        for key, camera in cameras.items():
            if key not in self.running and monotonic() >= self.retry.get(key, (0, 0))[1]:
                self.launch(camera)

    def back_off(self, key, age):
        failures = 0 if age > 60 else self.retry.get(key, (0, 0))[0]
        # The first restart is immediate so a one-off crash costs little video.
        delay = min(30, 2**(failures-1)) if failures else 0
        self.retry[key] = failures+1, monotonic()+delay
        previous = self.store.status(key)
        self.store.set_status(key, "restarting", {"message": previous.get("message") or "Camera process stopped",
                                                  "restarts": failures+1})

    def launch(self, camera):
        process = subprocess.Popen([sys.executable, "-m", "visionflow.camera_worker", str(os.getpid())],
                                   stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True,
                                   text=True)
        process.stdin.write(json.dumps({"mode": "run", "root": str(self.store.root), "camera": camera["id"],
                                        "hosts": list(self.hosts), "model": self.model})+"\n")
        process.stdin.close()
        self.running[camera["id"]] = Running(process, camera["revision"], monotonic())

    def halt(self, key):
        running = self.running.pop(key, None)
        if running is None:
            return
        running.process.terminate()
        try:
            running.process.wait(20)  # lets an open evidence clip finish
        except subprocess.TimeoutExpired:
            Worker.terminate(running.process)

    def sweep(self):
        self.store.deliveries.prune(time()-30*86400)
        for camera, clip in self.store.expire():
            (Path(self.store.root) / "cameras" / camera / "evidence" / f"{clip}.mp4").unlink(missing_ok=True)
        for camera, key in self.store.expire_objects():
            (Path(self.store.root) / "cameras" / camera / "objects" / f"{key}.jpg").unlink(missing_ok=True)
