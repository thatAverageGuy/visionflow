"""OpenCV CPU adapter for the OpenCV Zoo 640x640 YOLOX export."""
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from .cache import Box
from .inference import cpu_forward, cuda_forward

CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class YoloX:
    def __init__(self, weights: Path, threshold: float = 0.1, *, runtime: str = "opencv",
                 input_size: int = 640, prescaled_from: tuple[int, int] | None = None):
        if input_size < 32 or input_size % 32:
            raise ValueError("YOLOX input must be a positive multiple of 32")
        self.input_size = input_size
        self.last_stage_ns: dict[str, int] = {}
        if runtime in ("ort-cuda", "ort-cuda-graph"):
            self.forward = cuda_forward(weights, graph=runtime == "ort-cuda-graph")
        else:
            self.forward = cpu_forward(weights, runtime)
        self.threshold = threshold
        # Source (width, height) when the decoder already letterbox-scaled frames.
        self.prescaled_from = prescaled_from
        self.grid = np.concatenate([np.indices((input_size//n, input_size//n))[::-1].reshape(2, -1).T
                                    for n in (8, 16, 32)])
        self.stride = np.repeat((8, 16, 32), [(input_size//n)**2 for n in (8, 16, 32)])[:, None]

    def detect(self, image: np.ndarray) -> tuple[Box, ...]:
        started = perf_counter_ns()
        w, h = self.prescaled_from or image.shape[1::-1]
        scaled_w, scaled_h = self.scaled_size(w, h)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        if self.prescaled_from is None:
            canvas[:scaled_h, :scaled_w] = cv2.resize(image, (scaled_w, scaled_h))
        elif image.shape[:2] == (scaled_h, scaled_w):
            canvas[:scaled_h, :scaled_w] = image
        else:
            raise ValueError("prescaled frame does not match the detector input size")
        blob = cv2.dnn.blobFromImage(canvas)
        preprocessed = perf_counter_ns()
        raw = self.forward(blob)[0][0]
        inferred = perf_counter_ns()
        boxes = self.decode(raw, w, h, scaled_w, scaled_h)
        self.last_stage_ns = {
            "preprocess": preprocessed-started,
            "inference": inferred-preprocessed,
            "postprocess": perf_counter_ns()-inferred,
        }
        return boxes

    def scaled_size(self, w: int, h: int) -> tuple[int, int]:
        ratio = self.input_size / max(h, w)
        return max(1, int(w*ratio)), max(1, int(h*ratio))

    def decode(self, raw, w, h, scaled_w, scaled_h):
        if raw.shape != (len(self.grid), 85):
            raise ValueError(f"unexpected YOLOX output shape {raw.shape}")
        classes = raw[:, 5:].argmax(axis=1)
        scores = raw[:, 4] * raw[np.arange(len(raw)), 5+classes]
        selected = np.flatnonzero(np.isin(classes, list(CLASSES)) & (scores >= self.threshold))
        sx, sy = scaled_w/w, scaled_h/h
        scale = np.array((sx, sy))
        center = (raw[selected, :2] + self.grid[selected]) * self.stride[selected]
        size = np.exp(np.clip(raw[selected, 2:4], -20, 20)) * self.stride[selected]
        low = np.maximum((center - size/2) / scale, 0)
        high = np.minimum((center + size/2) / scale, (w, h))
        valid = (high > low).all(axis=1)
        rows = [Box(float(x1), float(y1), float(x2-x1), float(y2-y1), float(score), int(category))
                for (x1, y1), (x2, y2), score, category in
                zip(low[valid], high[valid], scores[selected][valid], classes[selected][valid])]
        if not rows:
            return ()
        keep = cv2.dnn.NMSBoxesBatched([(b.x, b.y, b.width, b.height) for b in rows],
                                       [b.score for b in rows], [b.category for b in rows],
                                       self.threshold, 0.5)
        return tuple(rows[int(i)] for i in keep)


class RoiDetector:
    """Run a detector on a source crop and restore full-frame coordinates."""

    def __init__(self, detector, rectangle: tuple[int,int,int,int]):
        x,y,w,h=rectangle
        if x < 0 or y < 0 or w < 1 or h < 1:
            raise ValueError("ROI needs nonnegative origin and positive size")
        self.detector,self.rectangle=detector,rectangle
        self.last_stage_ns={}

    def detect(self,image):
        x,y,w,h=self.rectangle
        if y+h>image.shape[0] or x+w>image.shape[1]:
            raise ValueError("ROI lies outside source frame")
        started=perf_counter_ns()
        boxes=self.detector.detect(image[y:y+h,x:x+w])
        shifted=tuple(Box(box.x+x,box.y+y,box.width,box.height,box.score,box.category)
                      for box in boxes)
        profile=getattr(self.detector,"last_stage_ns",{})
        self.last_stage_ns=profile|{"roi_and_remap":max(0,perf_counter_ns()-started-sum(profile.values()))}
        return shifted


class TiledDetector:
    """Full frame plus four overlapping 60% crops, merged by class-aware NMS.

    Small and distant objects are sampled at roughly 1.7x the full-frame
    scale; the full-frame pass keeps objects larger than a crop.
    """

    def __init__(self, detector, *, fraction: float = .6, include_full: bool = True,
                 nms_iou: float = .5):
        self.detector, self.fraction, self.include_full, self.nms_iou = detector, fraction, include_full, nms_iou
        self.last_stage_ns = {}

    def detect(self, image):
        height, width = image.shape[:2]
        tile_w, tile_h = int(round(width*self.fraction)), int(round(height*self.fraction))
        boxes = list(self.detector.detect(image)) if self.include_full else []
        for x in (0, width-tile_w):
            for y in (0, height-tile_h):
                boxes.extend(RoiDetector(self.detector, (x, y, tile_w, tile_h)).detect(image))
        if not boxes:
            return ()
        keep = cv2.dnn.NMSBoxesBatched([(b.x, b.y, b.width, b.height) for b in boxes],
                                       [b.score for b in boxes], [b.category for b in boxes],
                                       self.detector.threshold, self.nms_iou)
        return tuple(boxes[int(i)] for i in np.asarray(keep).ravel())
