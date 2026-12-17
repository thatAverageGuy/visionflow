"""Online re-association of tracks lost behind occlusion, by appearance.

A tracker's id dies when an object is hidden longer than its motion buffer.
When a new id appears, compare it with recently lost ids of the same class:
time gap, distance relative to box size, and a colour-histogram appearance
signature. A close match inherits the old id. The decision uses only past
frames and the new track's first sightings, so it works online.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


def signature(image, xyxy):
    """L1-normalised hue/saturation histogram of the box interior."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    # Trim borders: box edges mostly contain background.
    dx, dy = (x2-x1)//6, (y2-y1)//8
    x1, x2 = max(0, x1+dx), min(w, x2-dx)
    y1, y2 = max(0, y1+dy), min(h, y2-dy)
    if x2-x1 < 4 or y2-y1 < 4:
        return None
    hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    total = hist.sum()
    return hist/total if total else None


def distance(a, b):
    """Bhattacharyya distance between normalised histograms (0 same, 1 disjoint)."""
    return float(np.sqrt(max(0.0, 1-np.sum(np.sqrt(a*b)))))


@dataclass
class _Track:
    category: int
    last_frame: int
    box: tuple
    signatures: list = field(default_factory=list)

    def appearance(self):
        return np.mean(self.signatures, axis=0) if self.signatures else None


class Relinker:
    def __init__(self, *, max_gap: int = 90, max_distance: float = 4.0,
                 max_appearance: float = .35, samples: int = 8,
                 embed=signature, compare=distance):
        self.max_gap, self.max_distance = max_gap, max_distance
        self.max_appearance, self.samples = max_appearance, samples
        self.tracks: dict[int, _Track] = {}
        self.alias: dict[int, int] = {}
        self.pending: dict[int, _Track] = {}
        self.relinks = 0
        # embed(image, xyxy) -> vector or None; compare(a, b) -> distance.
        self.embed, self.compare = embed, compare

    def _candidates(self, frame, new):
        x1, y1, x2, y2 = new.box
        size = max(x2-x1, y2-y1, 1.0)
        cx, cy = (x1+x2)/2, (y1+y2)/2
        live = {i for i, t in self.tracks.items() if t.last_frame == frame}
        for old_id, old in self.tracks.items():
            gap = frame-old.last_frame
            if old_id in live or old.category != new.category or not 1 < gap <= self.max_gap:
                continue
            ox1, oy1, ox2, oy2 = old.box
            reach = self.max_distance*max(size, ox2-ox1, oy2-oy1)*(1+gap/30)
            if np.hypot((ox1+ox2)/2-cx, (oy1+oy2)/2-cy) <= reach:
                yield old_id, old

    def update(self, frame, image, rows):
        """rows: (id, xyxy, score, category). Returns rows with stable ids."""
        out, used = [], set()
        # Known ids first, so a lost id that the tracker itself re-acquires in
        # this frame counts as live before any new id may claim it.
        # Order: original ids, then aliased ids, then new ids, so an original
        # id always keeps its identity over an alias pointing at it.
        rows = sorted(rows, key=lambda r: 0 if r[0] in self.tracks and r[0] not in self.alias
                      else 1 if r[0] in self.alias else 2)
        for identifier, xyxy, score, category in rows:
            if identifier in self.alias:
                stable = self.alias[identifier]
            elif identifier in self.tracks:
                stable = identifier
            else:
                # First sighting of a tracker id: try to inherit a lost id.
                new = _Track(category, frame, tuple(xyxy))
                sig = self.embed(image, xyxy)
                best = None
                if sig is not None:
                    for old_id, old in self._candidates(frame, new):
                        app = old.appearance()
                        if app is None:
                            continue
                        d = self.compare(sig, app)
                        if d <= self.max_appearance and (best is None or d < best[0]):
                            best = (d, old_id)
                stable = identifier
                if best is not None:
                    stable = best[1]
                    self.alias[identifier] = stable
                    self.relinks += 1
                else:
                    self.tracks[identifier] = new
            if stable in used:
                # Both the original and an aliased tracker id are live: the
                # relink was wrong, so give the newcomer its own id back.
                self.alias.pop(identifier, None)
                stable = identifier
            if stable not in self.tracks:
                self.tracks[stable] = _Track(category, frame, tuple(xyxy))
            used.add(stable)
            track = self.tracks[stable]
            track.last_frame, track.box = frame, tuple(xyxy)
            if len(track.signatures) < self.samples or frame % 10 == 0:
                sig = self.embed(image, xyxy)
                if sig is not None:
                    track.signatures = (track.signatures+[sig])[-self.samples:]
            out.append((stable, xyxy, score, category))
        horizon = frame-self.max_gap
        self.tracks = {i: t for i, t in self.tracks.items() if t.last_frame >= horizon}
        self.alias = {k: v for k, v in self.alias.items() if v in self.tracks}
        return tuple(out)



class SplitRelinker:
    """Route people (COCO 0) and everything else to separate relinkers.

    Tracker ids are unique per category, so the two id spaces cannot collide
    as long as the tracker keeps categories apart (BoxTracker does).
    """

    def __init__(self, people: Relinker, others: Relinker):
        self.people, self.others = people, others

    @property
    def relinks(self):
        return self.people.relinks+self.others.relinks

    def update(self, frame, image, rows):
        return (self.people.update(frame, image, tuple(r for r in rows if r[3] == 0))
                + self.others.update(frame, image, tuple(r for r in rows if r[3] != 0)))
