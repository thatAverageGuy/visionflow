"""OpenCV CPU adapter for the OpenCV Zoo 640x640 YOLOX export."""
from pathlib import Path

import cv2
import numpy as np

from .cache import Box

CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class YoloX:
    def __init__(self, weights: Path, threshold: float = 0.1):
        self.net = cv2.dnn.readNet(str(weights))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.threshold = threshold
        self.grid = np.concatenate([np.indices((640//n, 640//n))[::-1].reshape(2, -1).T
                                    for n in (8, 16, 32)])
        self.stride = np.repeat((8, 16, 32), [(640//n)**2 for n in (8, 16, 32)])[:, None]

    def detect(self, image: np.ndarray) -> tuple[Box, ...]:
        h, w = image.shape[:2]
        ratio = 640 / max(h, w)
        scaled_w, scaled_h = max(1, int(w*ratio)), max(1, int(h*ratio))
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[:scaled_h, :scaled_w] = cv2.resize(image, (scaled_w, scaled_h))
        self.net.setInput(cv2.dnn.blobFromImage(canvas))
        raw = self.net.forward()[0]
        if raw.shape != (8400, 85):
            raise ValueError(f"unexpected YOLOX output shape {raw.shape}")
        classes = raw[:, 5:].argmax(axis=1)
        scores = raw[:, 4] * raw[np.arange(len(raw)), 5+classes]
        selected = np.flatnonzero(np.isin(classes, list(CLASSES)) & (scores >= self.threshold))
        rows = []
        for i in selected:
            center = (raw[i, :2] + self.grid[i]) * self.stride[i]
            size = np.exp(np.clip(raw[i, 2:4], -20, 20)) * self.stride[i]
            sx, sy = scaled_w/w, scaled_h/h
            x1, y1 = np.maximum((center - size/2) / (sx, sy), 0)
            x2, y2 = np.minimum((center + size/2) / (sx, sy), (w, h))
            if x2 > x1 and y2 > y1:
                rows.append(Box(float(x1), float(y1), float(x2-x1), float(y2-y1),
                                float(scores[i]), int(classes[i])))
        if not rows:
            return ()
        keep = cv2.dnn.NMSBoxesBatched([(b.x, b.y, b.width, b.height) for b in rows],
                                       [b.score for b in rows], [b.category for b in rows],
                                       self.threshold, 0.5)
        return tuple(rows[int(i)] for i in keep)
