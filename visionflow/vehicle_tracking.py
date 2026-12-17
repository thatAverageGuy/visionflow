"""Association preprocessing for vehicles with unstable detector labels."""
from dataclasses import replace

import cv2

from .cache import Box

ENCLOSED_VEHICLE_CLASSES = frozenset({2, 5, 7})
# Synthetic category distinct from native COCO classes.
ENCLOSED_VEHICLE = 80


def group_enclosed_vehicles(boxes: tuple[Box, ...]) -> tuple[Box, ...]:
    """Share one association class across car, bus, and truck detections."""
    vehicles = [box for box in boxes if box.category in ENCLOSED_VEHICLE_CLASSES]
    if not vehicles:
        return boxes
    other = tuple(box for box in boxes if box.category not in ENCLOSED_VEHICLE_CLASSES)
    keep = cv2.dnn.NMSBoxes([(b.x, b.y, b.width, b.height) for b in vehicles],
                            [b.score for b in vehicles], 0, 0.6)
    return other + tuple(replace(vehicles[int(i)], category=ENCLOSED_VEHICLE) for i in keep)
