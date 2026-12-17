import numpy as np
import pytest

from visionflow.cache import Box
from visionflow.detection import CLASSES, YoloX


def reference(detector, raw, w, h, scaled_w, scaled_h):
    """The original per-anchor decode, kept to pin numerical equivalence."""
    classes = raw[:, 5:].argmax(axis=1)
    scores = raw[:, 4] * raw[np.arange(len(raw)), 5+classes]
    selected = np.flatnonzero(np.isin(classes, list(CLASSES)) & (scores >= detector.threshold))
    rows = []
    for i in selected:
        center = (raw[i, :2] + detector.grid[i]) * detector.stride[i]
        size = np.exp(np.clip(raw[i, 2:4], -20, 20)) * detector.stride[i]
        sx, sy = scaled_w/w, scaled_h/h
        x1, y1 = np.maximum((center - size/2) / (sx, sy), 0)
        x2, y2 = np.minimum((center + size/2) / (sx, sy), (w, h))
        if x2 > x1 and y2 > y1:
            rows.append(Box(float(x1), float(y1), float(x2-x1), float(y2-y1),
                            float(scores[i]), int(classes[i])))
    return rows


@pytest.mark.parametrize("size", (416, 640))
def test_vectorized_decode_matches_reference(size, monkeypatch):
    detector = YoloX.__new__(YoloX)
    detector.input_size, detector.threshold = size, .1
    detector.grid = np.concatenate([np.indices((size//n, size//n))[::-1].reshape(2, -1).T
                                    for n in (8, 16, 32)])
    detector.stride = np.repeat((8, 16, 32), [(size//n)**2 for n in (8, 16, 32)])[:, None]
    captured = []
    import visionflow.detection as module
    original = module.cv2.dnn.NMSBoxesBatched
    monkeypatch.setattr(module.cv2.dnn, "NMSBoxesBatched",
                        lambda boxes, *rest: captured.append(boxes) or original(boxes, *rest))
    rng = np.random.default_rng(size)
    for _ in range(10):
        raw = rng.normal(0, 1, (len(detector.grid), 85)).astype(np.float32)
        raw[:, 4:] = 1/(1+np.exp(-raw[:, 4:]*3))
        raw[:5, 2:4] = 40  # exercise exponent clipping and frame-edge clamping
        expected = reference(detector, raw, 1920, 1080, size, size*1080//1920)
        detector.decode(raw, 1920, 1080, size, size*1080//1920)
        assert captured.pop() == [(b.x, b.y, b.width, b.height) for b in expected]
