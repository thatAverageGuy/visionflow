"""CPU-only recorded video ingestion and a classical motion detector."""
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import cv2
from numpy import ndarray

from .tracking import Detection


class Detector(Protocol):
    def detect(self, image: ndarray) -> tuple[Detection, ...]: ...


class Motion:
    def __init__(self, min_area: int = 30, warmup: int = 8):
        self.model = cv2.createBackgroundSubtractorMOG2(
            history=100, varThreshold=16, detectShadows=False)
        self.min_area, self.remaining = min_area, warmup

    def detect(self, image: ndarray) -> tuple[Detection, ...]:
        mask = self.model.apply(image, learningRate=0.01)
        if self.remaining:
            self.remaining -= 1
            return ()
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        return tuple(Detection(tuple(map(float, centers[i]))) for i in range(1, count)
                     if self.min_area <= stats[i, cv2.CC_STAT_AREA] < mask.size / 4)


def frames(path: Path) -> Iterator[tuple[int, float, ndarray]]:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        if not capture.isOpened():
            raise OSError(f"could not open {path}")
        index, previous = 0, -1.0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if timestamp <= previous:
                raise ValueError(f"nonmonotonic decoder timestamp at frame {index}")
            yield index, timestamp, image
            index += 1
            previous = timestamp
    finally:
        capture.release()
