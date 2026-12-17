"""Deterministic starter footage for the operator workspace."""
from pathlib import Path

import cv2
import numpy as np

SAMPLE = {"camera": "warehouse-sample", "method": "motion", "fps": 20, "expected_frames": 78,
          "gates": [{"name": "Loading lane", "start": [288, 45], "end": [288, 278]}]}


def generate(path: Path):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    w, h = 576, 324
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), SAMPLE["fps"], (w, h))
    if not writer.isOpened():
        raise OSError("sample encoder unavailable")
    background = np.full((h, w, 3), (33, 42, 48), dtype=np.uint8)
    for x in range(0, w, 48):
        cv2.line(background, (x, 0), (x, h), (39, 48, 54), 1)
    for y in range(0, h, 36):
        cv2.line(background, (0, y), (w, y), (39, 48, 54), 1)
    for x in range(8, w, 34):
        cv2.line(background, (x, 162), (x+20, 162), (77, 94, 106), 2)
    try:
        for i in range(SAMPLE["expected_frames"]):
            image = background.copy()
            if i >= 10:
                for x, y, color in [(45+(i-10)*7, 101, (121, 205, 247)),
                                    (530-(i-10)*7, 223, (211, 222, 129))]:
                    cv2.rectangle(image, (x-19, y-10), (x+19, y+10), color, -1)
                    cv2.rectangle(image, (x-11, y-7), (x+11, y+7), (67, 79, 93), 1)
            writer.write(image)
    finally:
        writer.release()
