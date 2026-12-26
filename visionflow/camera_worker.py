"""One camera, one process: ingest, analyze, persist, and report health.

The supervisor sends a JSON request on stdin, so camera credentials never
appear in the process list or on disk outside the ledger. Modes: ``run`` until
stopped, ``probe`` for a first frame, ``sample`` to copy a short recording.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import sys
from threading import Event, Thread
from time import monotonic, monotonic_ns, time

import cv2

from .config import Config
from .evidence import Recorder, draw
from .live import FrameQueue, check_source, read_rtsp
from .objects import ObjectLog
from .process import exit_with_parent
from .store import Store

VIEW_INTERVAL, IDLE_INTERVAL = .2, 10.0
QUEUE_FRAMES = 4


def write_jpeg(path: Path, image, quality=80):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data.tobytes())
        temporary.replace(path)


class Latency:
    """Receipt-to-commit times for the last few hundred event frames."""

    def __init__(self):
        self.values = []

    def add(self, milliseconds):
        self.values = (self.values+[milliseconds])[-500:]

    def p95(self):
        ordered = sorted(self.values)
        return round(ordered[(95*len(ordered)+99)//100-1], 1) if ordered else None


class Committer:
    """Commit events and alerts off the analysis thread, in order.

    A durable commit waits for the disk, which can take longer than a frame
    lasts. Whatever queued up during one commit goes into the next together.
    It stands in for the outbox that StreamAnalytics writes to.
    """

    def __init__(self, store: Store, camera: str):
        self.store, self.camera = store, camera
        self.latency, self.committed, self.alerts = Latency(), 0, 0
        self.received = 0
        self.destinations = [d.id for d in store.destinations() if d.enabled]
        self.failed: Exception | None = None
        self.work = Queue(maxsize=2000)
        self.thread = Thread(target=self._loop, name="commit", daemon=True)
        self.thread.start()

    def append_frame(self, stream, epoch, frame, crossings=(), zones=()):
        if not crossings and not zones:
            return []
        if self.failed is not None:
            raise self.failed
        self.work.put(("events", self.received, (stream, epoch, frame, crossings, zones)))
        return [frame]

    def alert(self, epoch, alert):
        self.work.put(("alert", self.received, (epoch, asdict(alert))))

    def object(self, record):
        self.work.put(("object", self.received, record))

    def heat(self, hour, cells):
        self.work.put(("heat", self.received, (hour, cells)))

    def _loop(self):
        while True:
            batch = [self.work.get()]
            while len(batch) < 200:
                try:
                    batch.append(self.work.get_nowait())
                except Empty:
                    break
            try:
                events = [item for item in batch if item and item[0] == "events"]
                if events:
                    written = self.store.outbox.append_batch([item[2] for item in events])
                    now = monotonic_ns()
                    self.committed += sum(map(len, written))
                    for _, received, _ in events:
                        self.latency.add((now-received)/1e6)
                # Search records share one commit that does not wait for the disk.
                records = [item[2] for item in batch if item and item[0] == "object"]
                heat = [item[2] for item in batch if item and item[0] == "heat"]
                if records or heat:
                    self.store.save_observations(self.camera, records, heat)
                for item in batch:
                    if item and item[0] == "alert":
                        self.alerts += bool(self.store.add_alert(self.camera, *item[2], self.destinations))
            except Exception as exc:  # surfaced on the analysis thread, which then restarts
                self.failed = exc
                return
            if None in batch:
                return

    def close(self):
        if self.thread.is_alive():
            self.work.put(None)
            self.thread.join(20)
        if self.failed is not None:
            raise self.failed


def run(request, stop: Event):
    # Loaded here so connection checks and samples start quickly.
    from .accuracy import SetupMonitor
    from .models import build_detector, build_relinker, read_profile
    from .rules import Rule, RuleEngine
    from .stream_analytics import StreamAnalytics

    root = Path(request["root"])
    store = Store(root)
    store.prepare()
    camera = store.camera(request["camera"])
    key = camera["id"]
    directory = root / "cameras" / key
    evidence_dir = directory / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    config = Config.model_validate(camera["config"])
    store.recover_clips(key)

    def report(state, **detail):
        store.set_status(key, state, {"revision": camera["revision"], "pid": os.getpid(), **detail})

    report("starting", message="Loading the detector")
    detector, runtime, relinker = None, "motion", None
    if config.method != "motion":
        profile = read_profile(request["model"])
        detector, runtime = build_detector(profile)
        # The first call compiles kernels; do it before frames start arriving.
        import numpy
        detector.detect(numpy.zeros((camera["height"], camera["width"], 3), numpy.uint8))
        if config.relink:
            relinker = build_relinker(config.fps, profile.reid)
    committer = Committer(store, key)
    engine = StreamAnalytics(key, config, committer, detector and detector.detect, relinker=relinker)
    rules = None
    if camera["rules"]:
        rules = RuleEngine([Rule.model_validate(rule) for rule in camera["rules"]], config)
    monitor = SetupMonitor(config, camera["width"], camera["height"],
                           input_size=request["model"]["input_size"] if request["model"] else 640)
    recorder = Recorder(store, key, evidence_dir)
    seen_objects = ObjectLog(directory / "objects", camera["width"], camera["height"],
                             engine.regions.zones, committer)
    queue = FrameQueue(live=True, capacity=QUEUE_FRAMES)
    link = {"state": "connecting", "failure": None, "reconnects": 0}

    def connection(value):
        if value == "connected":
            link.update(state="online", failure=None)
        elif value == "reconnecting":
            link.update(state="reconnecting", reconnects=link["reconnects"]+1)
        else:
            link["failure"] = value

    failure = []

    def ingest():
        try:
            read_rtsp(camera["url"], key, lambda: store.outbox.next_epoch(key), queue, stop,
                      allowed_hosts=request["hosts"], on_status=connection)
        except Exception as exc:
            failure.append(type(exc).__name__)
        finally:
            queue.close()

    reader = Thread(target=ingest, name="ingest", daemon=True)
    reader.start()
    viewer = directory / "viewer"
    lines, zones = engine.engine.counter.lines, engine.regions.zones
    last_view = last_status = last_snapshot = -1e9
    window = (monotonic(), 0)
    rate = 0.0
    epoch, slowest = None, 0.0
    seen = {zone.name: None for zone in zones}  # objects visible in each area, a direct observation
    try:
        while not stop.is_set() and reader.is_alive():
            frame = queue.get(.25)
            now = monotonic()
            if frame is not None:
                if frame.epoch != epoch:
                    if epoch is not None:
                        recorder.reset()
                        if rules is not None:
                            rules.restart()
                    epoch = frame.epoch
                committer.received = frame.received_ns
                cursors = engine.accept(frame)
                step = engine.last_step
                if step is not None:
                    wall = time()
                    monitor.observe(step)
                    if step.sample:
                        seen = {zone.name: sum(zone.locate(track.point) is True for track in step.tracks)
                                for zone in zones}
                    seen_objects.observe(frame.epoch, frame.pts_s, wall, step, frame.image)
                    fired = rules.evaluate(frame.pts_s, wall, step, frame=frame.sequence) if rules is not None else ()
                    try:
                        watching = time()-viewer.stat().st_mtime < 10
                    except OSError:
                        watching = False
                    show = now-last_view >= (VIEW_INTERVAL if watching else IDLE_INTERVAL)
                    if recorder.due(frame.pts_s) or show:
                        picture = draw(frame.image, step, lines, zones)
                        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok:
                            recorder.add(frame.epoch, frame.pts_s, wall, data.tobytes())
                        if show:
                            write_jpeg(directory / "latest.jpg", picture)
                            last_view = now
                    if cursors or fired:
                        recorder.request(frame.epoch, frame.pts_s)
                    for alert in fired:
                        committer.alert(frame.epoch, alert)
                    if now-last_snapshot >= 60:
                        write_jpeg(directory / "snapshot.jpg", frame.image, 90)
                        last_snapshot = now
                slowest = max(slowest, monotonic()-now)
            if now-last_status >= 1:
                elapsed = now-window[0]
                if elapsed >= 5:
                    rate = (engine.frames-window[1])/elapsed
                    window = (now, engine.frames)
                offered = engine.frames+queue.dropped
                report(link["state"], failure=link["failure"], reconnects=link["reconnects"], runtime=runtime,
                       frames=engine.frames, dropped=queue.dropped, fps=round(rate, 1),
                       processed=round(engine.frames/offered, 4) if offered else None,
                       detector_calls=engine.inferences, events=committer.committed, alerts=committer.alerts,
                       commit_p95_ms=committer.latency.p95(), evidence_dropped=recorder.dropped,
                       slowest_frame_ms=round(slowest*1000, 1),
                       occupancy=engine.regions.occupancy(), inside=seen, net=engine.engine.occupancy.value,
                       suppressed=dict(rules.suppressed) if rules is not None else {},
                       warnings=monitor.warnings())
                last_status, slowest = now, 0.0
    finally:
        stop.set()
        queue.close()
        reader.join(6)
        if committer.failed is None:
            engine.end_observation()
        recorder.close()
        if committer.failed is None:
            seen_objects.close()
        committer.close()
    if failure:
        report("error", message=f"Camera reader stopped ({failure[0]})")
        return 1
    report("stopped")
    return 0


def connect(request):
    """Open the allowlisted camera with the same transport limits as live ingest."""
    import av
    check_source(request["url"], frozenset(request["hosts"]))
    return av.open(request["url"], mode="r", format="rtsp", timeout=(5.0, 5.0),
                   options={"rtsp_transport": "tcp", "protocol_whitelist": "tcp,rtsp"})


def probe(request, stop):
    """Decode a second of video to learn size and rate, and save a still."""
    with connect(request) as container:
        stream = container.streams.video[0]
        stamps, image = [], None
        deadline = monotonic()+6
        for decoded in container.decode(stream):
            if decoded.width*decoded.height > 4096*2160:
                raise ValueError("camera exceeds the supported frame dimensions")
            if decoded.pts is not None:
                stamps.append(float(decoded.pts*decoded.time_base))
            image = decoded.to_ndarray(format="bgr24")
            if len(stamps) >= 25 or monotonic() > deadline or stop.is_set():
                break
    if image is None:
        raise ValueError("camera sent no decodable video")
    span = stamps[-1]-stamps[0] if len(stamps) > 1 else 0
    measured = (len(stamps)-1)/span if span > 0 else 0
    fps = min(120, max(1, round(measured, 2))) if measured else 25
    write_jpeg(Path(request["snapshot"]), image, 90)
    return {"width": image.shape[1], "height": image.shape[0], "fps": fps}


def sample(request, stop):
    """Copy the camera's own video, without re-encoding, for labelling."""
    import av
    with connect(request) as source, av.open(request["output"], "w", format="matroska") as target:
        stream = source.streams.video[0]
        copy = target.add_stream_from_template(stream)
        start, end, count = None, None, 0
        for packet in source.demux(stream):
            if packet.dts is None or packet.pts is None:
                continue
            if start is None:
                if not packet.is_keyframe:
                    continue
                start = packet.dts
            end = float((packet.dts-start)*packet.time_base)
            packet.pts -= start
            packet.dts -= start
            packet.stream = copy
            target.mux(packet)
            count += 1
            if end >= request["seconds"] or stop.is_set():
                break
    if not count:
        raise ValueError("camera sent no recordable video")
    return {"seconds": end, "packets": count}


def main():
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    if not exit_with_parent(int(sys.argv[1])):
        return 2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    request = json.loads(sys.stdin.readline())
    mode = request["mode"]
    try:
        if mode == "run":
            return run(request, stop)
        print(json.dumps({"probe": probe, "sample": sample}[mode](request, stop)), flush=True)
        return 0
    except Exception as exc:
        # Library messages can contain the camera URL, so only our own text gets out.
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        if mode == "run":
            Store(Path(request["root"])).set_status(request["camera"], "error", {"message": message[:200]})
        else:
            print(json.dumps({"error": message[:200]}), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
