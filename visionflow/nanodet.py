"""CPU adapter for the OpenCV Zoo NanoDet 416×416 ONNX export.

Model conventions: OpenCV Zoo NanoDet demo and model card at 5bfd470 (Apache 2.0).
"""
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from .cache import Box
from .detection import CLASSES
from .inference import cpu_forward


class NanoDet:
    def __init__(self, weights: Path, threshold: float = 0.1, *, runtime: str = "opencv"):
        self.forward = cpu_forward(weights, runtime, multiple=True)
        self.threshold = threshold
        self.mean = np.array([103.53,116.28,123.675], dtype=np.float32)
        self.std = np.array([57.375,57.12,58.395], dtype=np.float32)
        self.steps = (8,16,32)
        self.anchors = {}
        for step in self.steps:
            grid = np.indices((416//step, 416//step), dtype=np.float32)[::-1].reshape(2, -1).T
            self.anchors[step] = grid*step+(step-1)/2
        self.bin_centers = np.arange(8, dtype=np.float32)
        self.last_stage_ns = {}

    def detect(self, image):
        start = perf_counter_ns()
        height, width = image.shape[:2]
        scale = 416/max(width,height)
        w, h = max(1,int(width*scale)), max(1,int(height*scale))
        x, y = (416-w)//2, (416-h)//2
        content = np.zeros((416,416,3), dtype=np.float32)
        content[y:y+h,x:x+w] = cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage((content-self.mean)/self.std)
        pre = perf_counter_ns()
        outputs = self.forward(blob)
        infer = perf_counter_ns()
        # Match levels by shape, independently of OpenCV output ordering.
        levels = { (level.shape[-2], level.shape[-1]): level.reshape(-1, level.shape[-1])
                   for level in outputs }
        rectangles, categories, scores = [], [], []
        for step, anchors in self.anchors.items():
            shape = len(anchors)
            if (shape,80) not in levels or (shape,32) not in levels:
                raise ValueError(f"unexpected NanoDet output shapes: {sorted(levels)}")
            logits = levels[shape,80]
            labels = logits.argmax(axis=1)
            confidence = logits[np.arange(shape), labels]
            keep = np.flatnonzero(np.isin(labels,list(CLASSES)) & (confidence >= self.threshold))
            regression = levels[shape,32][keep].reshape(-1,4,8)
            probability = np.exp(regression-regression.max(axis=2, keepdims=True))
            distances = (probability @ self.bin_centers)/probability.sum(axis=2)*step
            points = anchors[keep]
            top_left = np.maximum((points-distances[:,:2]-(x,y))*(width/w,height/h),0)
            bottom_right = np.minimum((points+distances[:,2:]-(x,y))*(width/w,height/h),(width,height))
            size = bottom_right-top_left
            valid = (size > 0).all(axis=1)
            rectangles.extend(np.column_stack((top_left,size))[valid].tolist())
            categories.extend(labels[keep][valid].tolist())
            scores.extend(confidence[keep][valid].tolist())
        picked = (cv2.dnn.NMSBoxesBatched(rectangles,scores,categories,self.threshold,.6)
                  if rectangles else ())
        boxes = tuple(Box(*rectangles[i],scores[i],categories[i]) for i in picked)
        self.last_stage_ns = {"preprocess":pre-start,"inference":infer-pre,
                              "postprocess":perf_counter_ns()-infer}
        return boxes
