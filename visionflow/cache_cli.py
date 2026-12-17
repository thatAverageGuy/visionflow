"""Generate source-bound YOLOX detections with a streaming JSONL option."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import cv2

from .detection import YoloX
from .fingerprint import digest
from .video import frames


def generate(video: Path, weights: Path, output: Path):
    if output.suffix not in {".json", ".jsonl"}:
        raise ValueError("cache output must use .json or .jsonl")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    detector = YoloX(weights)
    source = iter(frames(video))
    metadata = dict(video_sha256=digest(video), weights_sha256=digest(weights))
    stream = output.suffix == ".jsonl"
    rows = []
    count = 0
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", suffix=".cache", dir=output.parent, delete=False) as sink:
            temporary = Path(sink.name)
            if stream:
                sink.write(json.dumps({"schema":"visionflow.detections/v1", **metadata})+"\n")
            while True:
                start = perf_counter_ns()
                item = next(source, None)
                decoded = perf_counter_ns()
                if item is None:
                    break
                index, timestamp, image = item
                boxes = detector.detect(image)
                detected = perf_counter_ns()
                row = dict(frame=index, time=timestamp, boxes=[asdict(b) for b in boxes],
                           decode_ns=decoded-start, detect_ns=detected-decoded)
                if stream:
                    sink.write(json.dumps(row)+"\n")
                else:
                    rows.append(row)
                    if count >= 10_000:
                        raise ValueError("use JSONL for long videos")
                count += 1
            if not count:
                raise ValueError("video contains no frames")
            if not stream:
                sink.write(json.dumps({**metadata, "rows": rows,
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})+"\n")
        output.hardlink_to(temporary)
    finally:
        source.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    generate(args.video,args.weights,args.output)


if __name__ == "__main__":
    main()
