"""Derive research line events from one normalized annotation recording."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from visionflow.core import Line
from visionflow.fingerprint import digest
from visionflow.trajectory_truth import TrajectorySample, derive_crossings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="normalized JSONL for one recording")
    parser.add_argument("--recording", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--endpoints", required=True, type=float, nargs=4)
    parser.add_argument("--max-gap-seconds", required=True, type=float)
    parser.add_argument("--max-frame-step", type=int, default=1)
    args = parser.parse_args()
    x1, y1, x2, y2 = args.endpoints
    gate = Line(args.gate, (x1, y1), (x2, y2))
    with args.annotations.open() as source:
        samples = [TrajectorySample(**json.loads(row)) for row in source if row.strip()]
    crossings = derive_crossings(samples, gate, max_gap_seconds=args.max_gap_seconds,
                                 max_frame_step=args.max_frame_step)
    print(json.dumps({
        "recording": args.recording, "annotations_sha256": digest(args.annotations),
        "annotation_provenance": "trajectory_derived",
        "gate": args.gate, "endpoints": args.endpoints,
        "max_gap_seconds": args.max_gap_seconds, "max_frame_step": args.max_frame_step,
        "events": [asdict(event) for event in crossings],
    }, indent=2))


if __name__ == "__main__":
    main()
