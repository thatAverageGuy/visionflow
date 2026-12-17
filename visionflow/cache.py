"""Replay detector boxes from a headerless MOTChallenge-format CSV file."""
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .tracking import Detection


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float
    score: float
    category: int = -1

    def centroid(self) -> Detection:
        return Detection((self.x + self.width / 2, self.y + self.height / 2), self.score)


def load_mot_detections(path: Path) -> dict[int, tuple[Box, ...]]:
    """Read frame,id,left,top,width,height,score,x,y,z detector rows.

    MOT frames and box origins are one-based. IDs and world coordinates are
    unused. Validate probabilities so MOT ground truth is not silently read as
    detection noise if its format differs from the expected detector format.
    """
    frames: dict[int, list[Box]] = {}
    with path.open(newline="") as source:
        for number, row in enumerate(csv.reader(source), 1):
            try:
                if len(row) != 10 or int(row[1]) != -1:
                    raise ValueError
                frame = int(row[0]) - 1
                x, y, width, height, score = map(float, row[2:7])
                if (frame < 0 or not all(map(isfinite, (x, y, width, height, score)))
                        or width <= 0 or height <= 0 or not 0 <= score <= 1):
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"{path.name}:{number}: invalid MOT detector row") from error
            frames.setdefault(frame, []).append(Box(x-1, y-1, width, height, score))
    return {frame: tuple(boxes) for frame, boxes in frames.items()}
