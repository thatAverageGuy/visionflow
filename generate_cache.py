"""Record source-aligned raw boxes and per-frame CPU runtime."""
import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
import resource
from time import perf_counter_ns

import cv2

from detection import YoloX
from video import frames


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    detector = YoloX(args.weights)
    source = iter(frames(args.video))
    rows = []
    while True:
        start = perf_counter_ns()
        item = next(source, None)
        decoded = perf_counter_ns()
        if item is None:
            break
        index, time, image = item
        boxes = detector.detect(image)
        detected = perf_counter_ns()
        rows.append(dict(frame=index, time=time, boxes=[asdict(b) for b in boxes],
                         decode_ns=decoded-start, detect_ns=detected-decoded))
    record = dict(video_sha256=digest(args.video), weights_sha256=digest(args.weights),
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows=rows)
    args.output.write_text(json.dumps(record)+"\n")


if __name__ == "__main__":
    main()
