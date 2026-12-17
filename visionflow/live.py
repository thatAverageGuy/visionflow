"""CPU stream primitives with explicit session epochs and bounded backpressure."""
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from threading import Condition, Event
from time import monotonic_ns
from urllib.parse import urlsplit

from numpy import ndarray


@dataclass(frozen=True)
class Frame:
    stream_id: str
    epoch: int
    sequence: int
    pts_s: float
    received_ns: int
    image: ndarray
    discontinuity: bool = False


class FrameQueue:
    """Recorded mode blocks producers. Live mode retains the newest frames."""

    def __init__(self, *, live: bool, capacity: int = 2):
        if capacity < 1:
            raise ValueError("frame capacity must be positive")
        self.capacity, self.live = capacity, live
        self.ready = Condition()
        self.frames = deque()
        self.dropped = 0
        self.closed = False

    def put(self, frame: Frame):
        with self.ready:
            if not self.live:
                self.ready.wait_for(lambda: len(self.frames)<self.capacity or self.closed)
            if self.closed:
                return False
            if len(self.frames) == self.capacity:
                self.frames.popleft()
                self.dropped += 1
            self.frames.append(frame)
            self.ready.notify_all()
            return True

    def get(self, timeout: float | None = None):
        with self.ready:
            self.ready.wait_for(lambda: bool(self.frames) or self.closed, timeout)
            if not self.frames:
                return None
            frame = self.frames.popleft()
            self.ready.notify_all()
            return frame

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify_all()


def check_source(url: str, allowed_hosts: frozenset[str]):
    """Only operator-configured hosts are accepted by the local RTSP adapter."""
    try:
        source = urlsplit(url)
        valid_port = source.port is None or 1 <= source.port <= 65535
    except ValueError:
        raise ValueError("invalid RTSP endpoint") from None
    if source.scheme != "rtsp" or source.hostname not in allowed_hosts or not valid_port or source.fragment:
        raise ValueError("RTSP endpoint is outside the configured allowlist")


def video_frames(container, stream_id, epoch, *, receive=monotonic_ns):
    first = previous = None
    sequence = 0
    stream = container.streams.video[0]
    stream.codec_context.thread_count = 1
    for decoded in container.decode(stream):
        if decoded.pts is None or decoded.time_base is None:
            continue
        if decoded.width*decoded.height > 4096*2160:
            raise OSError("RTSP frame exceeds the configured pixel limit")
        current = decoded.pts * Fraction(decoded.time_base)
        if previous is not None and current <= previous:
            continue
        if first is None:
            first = current
        pts = float(current-first)
        if not isfinite(pts):
            continue
        previous = current
        arrived = receive()
        yield Frame(stream_id, epoch, sequence, pts, arrived, decoded.to_ndarray(format="bgr24"),
                    discontinuity=sequence == 0)
        sequence += 1


def read_rtsp(url, stream_id, allocate_epoch, output: FrameQueue, stop: Event, *,
              allowed_hosts, connect_timeout=3.0, read_timeout=2.0, on_status=lambda _: None):
    """Decode TCP RTSP and reconnect with interruptible bounded backoff."""
    check_source(url, frozenset(allowed_hosts))
    import av

    backoff = .25
    try:
        while not stop.is_set():
            try:
                with av.open(url, mode="r", format="rtsp",
                             timeout=(connect_timeout,read_timeout),
                             options={"rtsp_transport":"tcp","protocol_whitelist":"tcp,rtsp"}) as container:
                    epoch = allocate_epoch()
                    on_status("connected")
                    for frame in video_frames(container,stream_id,epoch):
                        if stop.is_set() or not output.put(frame):
                            return
                        backoff = .25
            except (av.FFmpegError, OSError, IndexError) as exc:
                # Backend exception text can contain credentials.
                on_status(type(exc).__name__)
            on_status("reconnecting")
            stop.wait(backoff)
            backoff = min(4.0,backoff*2)
    finally:
        output.close()
