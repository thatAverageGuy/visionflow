"""Short annotated clips around events, without recording continuously.

A ring of small JPEG frames covers the seconds before an event. When something
happens the ring is flushed to an encoder, which keeps running until the
post-roll ends. Overlapping events share one clip.
"""
from collections import deque
from pathlib import Path
from queue import Full, Queue
import subprocess
from threading import Thread
from uuid import uuid4

import cv2

WIDTH = 640


def draw(image, step, gates, zones):
    """Return a small annotated copy; the source frame is left untouched."""
    scale = min(1, WIDTH/image.shape[1])
    size = (int(image.shape[1]*scale)//2*2, int(image.shape[0]*scale)//2*2)
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def at(point):
        return round(point[0]*scale), round(point[1]*scale)

    for zone in zones:
        for a, b in zone.edges:
            cv2.line(small, at(a), at(b), (255, 180, 0), 1, cv2.LINE_AA)
    for gate in gates:
        cv2.line(small, at(gate.start), at(gate.end), (0, 220, 255), 2, cv2.LINE_AA)
    if step is not None:
        for obs in step.tracks:
            box = step.boxes.get(obs.track)
            if box is not None:
                cv2.rectangle(small, at(box[:2]), at(box[2:]), (120, 220, 90), 1)
                cv2.putText(small, str(obs.track), at((box[0], box[1]-4)), 0, .4, (120, 220, 90), 1, cv2.LINE_AA)
            cv2.circle(small, at(obs.point), 3, (90, 90, 255), -1)
    return small


class Recorder:
    def __init__(self, store, camera: str, directory: Path, *, rate: float = 8, before: float = 4,
                 after: float = 4, longest: float = 30):
        self.store, self.camera, self.directory = store, camera, directory
        self.rate, self.before, self.after, self.longest = rate, before, after, longest
        self.ring = deque(maxlen=round(rate*before)+1)
        self.clip = None
        self.next_stamp = None
        self.dropped = 0
        # Encoding runs beside analytics; a slow disk may cost evidence frames, never counts.
        self.work = Queue(maxsize=256)
        self.thread = Thread(target=self._encode, name="evidence", daemon=True)
        self.thread.start()

    def due(self, stamp):
        return self.next_stamp is None or stamp >= self.next_stamp-1e-6

    def add(self, epoch, stamp, wall, jpeg: bytes):
        # Step along a fixed grid; stepping from the late frame would lower the rate.
        self.next_stamp = (self.next_stamp if self.next_stamp is not None else stamp)+1/self.rate
        if self.next_stamp <= stamp:
            self.next_stamp = stamp+1/self.rate
        self.ring.append((stamp, wall, jpeg))
        if self.clip is not None:
            self._send("frame", self.clip["id"], stamp, jpeg)
            if stamp >= self.clip["until"] or stamp-self.clip["start"] >= self.longest:
                self.finish()

    def request(self, epoch, stamp):
        """Keep the seconds around an event as evidence."""
        if self.clip is not None:
            self.clip["until"] = stamp+self.after
            return
        if not self.ring:
            return
        frames = list(self.ring)
        start, wall, _ = frames[0]
        key = uuid4().hex
        self.clip = {"id": key, "start": start, "until": stamp+self.after}
        self._send("open", key, start, (epoch, max(stamp, frames[-1][0]), wall))
        for at, _, jpeg in frames:
            self._send("frame", key, at, jpeg)

    def finish(self):
        if self.clip is not None:
            self._send("close", self.clip["id"], None, None, wait=True)
            self.clip = None

    def reset(self):
        """A reconnect restarts source time, so evidence cannot span it."""
        self.finish()
        self.ring.clear()
        self.next_stamp = None

    def close(self):
        self.finish()
        self.work.put(None)
        self.thread.join(15)

    def _send(self, *item, wait=False):
        try:
            self.work.put(item, timeout=10 if wait else None, block=wait)
        except Full:
            self.dropped += 1

    def _encode(self):
        process, finish, saved, begin, written = None, None, 0.0, 0.0, 0
        while (item := self.work.get()) is not None:
            kind, key, stamp, jpeg = item  # "open" carries (epoch, end, wall) instead of a picture
            if kind == "open":
                epoch, known, wall = jpeg
                self.store.open_clip(key, self.camera, epoch, stamp, known, wall)
                saved, begin, written = known, stamp, 0
                process = subprocess.Popen(
                    ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "image2pipe", "-c:v", "mjpeg",
                     "-r", str(self.rate), "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "1",
                     "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p", "-g", str(round(self.rate)),
                     # Fragments keep the clip playable if this process is killed.
                     "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                     str(self.directory / f"{key}.mp4")], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
            elif kind == "frame" and process is not None:
                try:
                    # Repeat pictures across gaps so clip time stays equal to camera time.
                    due = round((stamp-begin)*self.rate)+1
                    for _ in range(due-written):
                        process.stdin.write(jpeg)
                    written = max(written, due)
                    finish = stamp
                    if stamp-saved >= 1:
                        self.store.update_clip(key, stamp, "recording")
                        saved = stamp
                except (BrokenPipeError, OSError):
                    self.dropped += 1
            elif kind == "close" and process is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
                try:
                    ok = process.wait(10) == 0
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    ok = False
                self.store.update_clip(key, finish if finish is not None else saved,
                                       "ready" if ok else "interrupted")
                process = None
