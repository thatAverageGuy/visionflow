"""OpenCV CPU adapter for the OpenCV Zoo 640x640 YOLOX export."""
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from .cache import Box

CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class YoloX:
    def __init__(self, weights: Path, threshold: float = 0.1, *, runtime: str = "opencv",
                 input_size: int = 640):
        if input_size < 32 or input_size % 32:
            raise ValueError("YOLOX input must be a positive multiple of 32")
        self.input_size = input_size
        self.last_stage_ns: dict[str, int] = {}
        if runtime == "opencv":
            self.net = cv2.dnn.readNet(str(weights))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

            def forward(blob):
                self.net.setInput(blob)
                return self.net.forward()[0]

        elif runtime == "ort":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.net = ort.InferenceSession(str(weights), sess_options=options,
                                            providers=["CPUExecutionProvider"])
            name = self.net.get_inputs()[0].name

            def forward(blob):
                return self.net.run(None, {name: blob})[0][0]

        elif runtime == "openvino":
            from openvino import Core

            self.net = Core().compile_model(str(weights), "CPU", {
                "INFERENCE_NUM_THREADS": "1", "NUM_STREAMS": "1",
                "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"
            })
            request = self.net.create_infer_request()

            def forward(blob):
                return request.infer([blob])[self.net.output(0)][0]

        else:
            raise ValueError(f"unknown detector runtime {runtime}")
        self.forward = forward
        self.threshold = threshold
        self.grid = np.concatenate([np.indices((input_size//n, input_size//n))[::-1].reshape(2, -1).T
                                    for n in (8, 16, 32)])
        self.stride = np.repeat((8, 16, 32), [(input_size//n)**2 for n in (8, 16, 32)])[:, None]

    def detect(self, image: np.ndarray) -> tuple[Box, ...]:
        started = perf_counter_ns()
        h, w = image.shape[:2]
        ratio = self.input_size / max(h, w)
        scaled_w, scaled_h = max(1, int(w*ratio)), max(1, int(h*ratio))
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[:scaled_h, :scaled_w] = cv2.resize(image, (scaled_w, scaled_h))
        blob = cv2.dnn.blobFromImage(canvas)
        preprocessed = perf_counter_ns()
        raw = self.forward(blob)
        inferred = perf_counter_ns()
        boxes = self.decode(raw, w, h, scaled_w, scaled_h)
        self.last_stage_ns = {
            "preprocess": preprocessed-started,
            "inference": inferred-preprocessed,
            "postprocess": perf_counter_ns()-inferred,
        }
        return boxes

    def decode(self, raw, w, h, scaled_w, scaled_h):
        if raw.shape != (len(self.grid), 85):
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
