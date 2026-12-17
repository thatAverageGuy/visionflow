"""Frozen synthetic clips and matched CPU experiment. Run: python evaluate.py local."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from time import perf_counter_ns

import cv2
import numpy as np

from visionflow.core import Counter, Line
from visionflow.tracking import Centroids, Detection
from visionflow.video import Motion, frames

FPS = 20
LINE = Line("gate", (80, 10), (80, 90))
# Independent crossing labels encode the intended crossing instant, before hysteresis.
CLIPS = {
    "opposite": [(20, "positive_to_negative"), (20, "negative_to_positive")],
    "occluded": [(20, "positive_to_negative")],
    "outside": [],
    "camera_shift": [],
}
TOLERANCE = 4


def points(name, frame):
    if frame < 10:
        return ()
    offset = (frame - 20) * 4
    if name == "opposite":
        return (80 + offset, 32), (80 - offset, 67)
    if name == "occluded":
        return () if 17 <= frame <= 19 else ((80 + (frame - 20) * 5, 45),)
    if name == "outside":
        return ((80 + offset, 5),)
    return ()


def fixture(path, name):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (160, 100))
    if not writer.isOpened():
        raise OSError("MJPG encoder unavailable")
    try:
        for index in range(33):
            image = np.zeros((100, 160, 3), dtype=np.uint8)
            if name == "camera_shift":
                shift = 24 if index >= 20 else 0
                image[24:70, 55 + shift:74 + shift] = 155
            for x, y in points(name, index):
                image[y-4:y+5, x-5:x+6] = 255
            writer.write(image)
    finally:
        writer.release()


def scores(expected, events):
    results = {}
    for direction in ("negative_to_positive", "positive_to_negative"):
        truth = sorted(frame for frame, label in expected if label == direction)
        predicted = sorted(event.frame for event in events if event.direction == direction)
        i = j = tp = 0
        while i < len(truth) and j < len(predicted):
            if predicted[j] < truth[i] - TOLERANCE:
                j += 1
            elif predicted[j] > truth[i] + TOLERANCE:
                i += 1
            else:
                tp += 1
                i += 1
                j += 1
        fp, fn = len(predicted) - tp, len(truth) - tp
        results[direction] = dict(tp=tp, fp=fp, fn=fn, signed_error=fp-fn,
                                  f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None)
    return results


def run(path, name, cached, predict):
    iterator = iter(frames(path))
    motion, tracker, counter = Motion(), Centroids(predict=predict), Counter(name, (LINE,))
    events, timings = [], []
    while True:
        start = perf_counter_ns()
        row = next(iterator, None)
        if row is None:
            break
        index, timestamp, image = row
        decoded = perf_counter_ns()
        detections = (tuple(Detection(point) for point in points(name, index))
                      if cached else motion.detect(image))
        detected = perf_counter_ns()
        observations = tracker.update(index, detections)
        tracked = perf_counter_ns()
        events.extend(counter.update(index, timestamp, observations))
        counted = perf_counter_ns()
        timings.append([decoded-start, detected-decoded, tracked-detected, counted-tracked])
    elapsed = sum(map(sum, timings))
    return dict(events=list(map(asdict, events)), scores=scores(CLIPS[name], events),
                frames=len(timings), throughput_fps=len(timings)*1e9/elapsed,
                missing_decoded_frames=33-len(timings), stages_ns=timings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    args.output.mkdir(parents=True, exist_ok=True)
    output = {}
    for name in CLIPS:
        path = args.output / f"{name}.avi"
        fixture(path, name)
        output[name] = {
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "truth": CLIPS[name],
            "motion_centroid": run(path, name, False, False),
            "oracle_centroid": run(path, name, True, False),
            "oracle_velocity": run(path, name, True, True),
        }
    report = dict(clips=output, affinity=sorted(os.sched_getaffinity(0)),
                  opencv=cv2.__version__, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  tolerance_frames=TOLERANCE)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
