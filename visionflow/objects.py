"""What each camera saw: one record per tracked object, and where objects stood.

Events say that something crossed a line. These records say what it was, when it
was in view, which places it touched, and keep one small picture of it, so that
past footage can be searched without keeping the footage.
"""
from collections import Counter
from uuid import uuid4

import cv2
import numpy as np

GRID_WIDTH, GRID_HEIGHT = 48, 27
THUMBNAIL = 224
# A track seen fewer times than this is detector flicker.
MIN_SIGHTINGS = 3


class ObjectLog:
    """Follow the engine's tracks and hand finished and changed records to ``sink``.

    ``sink.object(record)`` and ``sink.heat(hour, cells)`` must not block long.
    """

    def __init__(self, directory, width, height, zones, sink, *, forget=2.0, save_every=2.0):
        self.directory, self.width, self.height = directory, width, height
        self.zones, self.sink, self.forget, self.save_every = zones, sink, forget, save_every
        directory.mkdir(parents=True, exist_ok=True)
        self.live: dict[int, dict] = {}
        self.cells: dict[int, np.ndarray] = {}
        self.saved = self.sampled = None

    def observe(self, epoch, stamp, wall, step, image):
        if not step.sample:
            return
        if not step.continuous or any(r["epoch"] != epoch for r in self.live.values()):
            self.close()  # the tracker restarted, so its numbers start again
        warm = self.sampled is None or stamp-self.sampled >= 1
        if warm:
            self.sampled = stamp
        crossed = {(e.track, e.line) for e in step.events}
        for obs in step.tracks:
            record = self.live.get(obs.track)
            if record is None:
                record = self.live[obs.track] = {
                    "id": uuid4().hex, "epoch": epoch, "track": obs.track, "first": stamp, "first_wall": wall,
                    "seen": 0, "votes": Counter(), "places": set(), "best": 0.0, "thumb": False}
            record["seen"] += 1
            record["votes"][obs.category] += 1
            record["last"], record["last_wall"], record["dirty"] = stamp, wall, True
            record["places"] |= {zone.name for zone in self.zones if zone.locate(obs.point) is True}
            record["places"] |= {line for track, line in crossed if track == obs.track}
            box = step.boxes.get(obs.track)
            if box is not None and record["seen"] >= MIN_SIGHTINGS:
                self._picture(record, box, obs.confidence, image)
            if warm:
                self._warm(wall, obs.point)
        if self.saved is None:
            self.saved = stamp
        gone = [track for track, r in self.live.items() if stamp-r["last"] > self.forget]
        for track in gone:
            self._emit(self.live.pop(track))
        if stamp-self.saved >= self.save_every:
            self.flush()
            self.saved = stamp

    def flush(self):
        for record in self.live.values():
            self._emit(record)
        for hour, cells in self.cells.items():
            self.sink.heat(hour, cells)
        self.cells = {}

    def close(self):
        self.flush()
        self.live.clear()

    def _emit(self, record):
        if record["seen"] < MIN_SIGHTINGS or not record.pop("dirty", False):
            return
        self.sink.object({k: record[k] for k in ("id", "epoch", "track", "first", "last",
                                                 "first_wall", "last_wall", "thumb")}
                         | {"category": record["votes"].most_common(1)[0][0],
                            "places": sorted(record["places"])})

    def _warm(self, wall, point):
        hour = int(wall//3600)
        cells = self.cells.get(hour)
        if cells is None:
            cells = self.cells[hour] = np.zeros((GRID_HEIGHT, GRID_WIDTH), np.uint32)
        column = min(GRID_WIDTH-1, max(0, int(point[0]*GRID_WIDTH/self.width)))
        row = min(GRID_HEIGHT-1, max(0, int(point[1]*GRID_HEIGHT/self.height)))
        cells[row, column] += 1

    def _picture(self, record, box, confidence, image):
        x1, y1, x2, y2 = box
        worth = max(0, x2-x1)*max(0, y2-y1)*confidence
        # Rewrite only for a clearly better view; this runs beside analytics.
        if worth <= record["best"]*1.3:
            return
        margin = .08*max(x2-x1, y2-y1)
        crop = image[max(0, int(y1-margin)):int(y2+margin), max(0, int(x1-margin)):int(x2+margin)]
        if min(crop.shape[:2], default=0) < 16:
            return
        scale = min(1, THUMBNAIL/max(crop.shape[:2]))
        if scale < 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            temporary = self.directory / f"{record['id']}.tmp"
            temporary.write_bytes(data.tobytes())
            temporary.replace(self.directory / f"{record['id']}.jpg")
            record["best"], record["thumb"] = worth, True
