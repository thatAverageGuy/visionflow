"""OSNet-AIN appearance embeddings through ONNX Runtime.

The ONNX graph comes from tools/export_osnet.py, which rebuilds the Torchreid
architecture and loads LibreYOLO's MIT-distributed osnet_ain_x1_0 weights. Those
weights were trained on research-only re-ID datasets (MSMT17, DukeMTMC-reID,
CUHK03); this is a showcase component, not a cleared commercial model.
"""
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array((0.485, 0.456, 0.406), np.float32)
STD = np.array((0.229, 0.224, 0.225), np.float32)


class OsnetEmbedder:
    def __init__(self, weights: Path, *, providers=("CUDAExecutionProvider", "CPUExecutionProvider")):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(str(weights), providers=list(providers))

    def __call__(self, image, xyxy):
        h, w = image.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2-x1 < 4 or y2-y1 < 8:
            return None
        crop = cv2.resize(image[y1:y2, x1:x2], (128, 256), interpolation=cv2.INTER_LINEAR)
        crop = (crop[:, :, ::-1].astype(np.float32)/255.0-MEAN)/STD
        vector = self.session.run(None, {"images": crop.transpose(2, 0, 1)[None]})[0][0]
        norm = float(np.linalg.norm(vector))
        return vector/norm if norm else None


def cosine_distance(a, b):
    a, b = a/max(np.linalg.norm(a), 1e-9), b/max(np.linalg.norm(b), 1e-9)
    return float(1-a@b)
