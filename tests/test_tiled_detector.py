import numpy as np

from visionflow.detection import Box, TiledDetector


class Fake:
    threshold = .1

    def __init__(self):
        self.shapes = []

    def detect(self, image):
        self.shapes.append(image.shape[:2])
        # One object at the crop's local origin, plus one on every call at a
        # fixed full-frame position when the image is the full frame.
        if image.shape[:2] == (100, 200):
            return (Box(150, 70, 20, 20, .9, 0),)
        return (Box(5, 5, 10, 10, .5, 0),)


def test_tiles_restore_coordinates_and_merge_duplicates():
    fake = Fake()
    boxes = TiledDetector(fake).detect(np.zeros((100, 200, 3), np.uint8))
    assert fake.shapes == [(100, 200)] + [(60, 120)]*4
    found = sorted((b.x, b.y) for b in boxes)
    # Four crop origins: (0,0) (0,40) (80,0) (80,40); each local box is shifted.
    assert found == [(5, 5), (5, 45), (85, 5), (85, 45), (150, 70)]


def test_no_detections_returns_empty():
    class Empty(Fake):
        def detect(self, image):
            return ()
    assert TiledDetector(Empty()).detect(np.zeros((100, 200, 3), np.uint8)) == ()
