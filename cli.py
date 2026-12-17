"""Emit confirmed crossings from a recorded clip as JSON Lines."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2

from visionflow.cache import load_mot_detections
from visionflow.core import Counter, Line
from visionflow.tracking import Centroids
from visionflow.video import Motion, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--line", nargs=4, type=float, required=True,
                        metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--deadband", type=float, default=2)
    parser.add_argument("--mot-detections", type=Path)
    args = parser.parse_args()
    x1, y1, x2, y2 = args.line
    try:
        line = Line("gate", (x1, y1), (x2, y2), args.deadband)
    except ValueError as error:
        parser.error(str(error))
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cached = load_mot_detections(args.mot_detections) if args.mot_detections else None
    detector = Motion() if cached is None else None
    tracker = Centroids()
    counter = Counter(args.camera, (line,))
    for frame, timestamp, image in frames(args.video):
        detections = (tuple(box.centroid() for box in cached.get(frame, ()))
                      if cached is not None else detector.detect(image))
        observations = tracker.update(frame, detections)
        for event in counter.update(frame, timestamp, observations):
            print(json.dumps(asdict(event)), flush=True)


if __name__ == "__main__":
    main()
