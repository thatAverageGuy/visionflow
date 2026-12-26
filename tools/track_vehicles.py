"""Score the shipped vehicle setup against labelled fixed-camera clips.

Everything is read from qualification/vehicle-frozen.json. Frames go through
the same Engine and Config as recorded jobs and live cameras.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from tools.track_mot import geometry, match_events
from visionflow.accuracy import wilson
from visionflow.config import Config
from visionflow.engine import Engine
from visionflow.models import ModelProfile, build_detector
from visionflow.mot_metrics import evaluate
from visionflow.trajectory_truth import TrajectorySample, derive_crossings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--setup", choices=("primary", "secondary"), default="primary")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--runtime", default="ort")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    frozen = json.loads(Path("qualification/vehicle-frozen.json").read_text())
    setup, name = frozen["setups"][args.setup], args.clip.name
    truth = defaultdict(list)
    for row in (args.clip / f"{name}_GroundTruth.txt").read_text().splitlines():
        frame, ident, x, y, w, h = (int(float(v)) for v in row.split(",")[:6])
        if frame:
            truth[frame].append((ident, (x, y, x+w, y+h)))
    for frame, rows in truth.items():  # amendment 1: contradictory labels for one object
        ids = [ident for ident, _ in rows]
        truth[frame] = [row for row in rows if ids.count(row[0]) == 1]
    capture = cv2.VideoCapture(str(args.clip / f"{name}_Original-video.mp4"))
    fps, width, height = (capture.get(p) for p in
                          (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    lines, zone = geometry(width, height)
    config = Config(camera=name, fps=fps, **frozen["engine_config"],
                    gates=[{"name": line.name, "start": line.start, "end": line.end} for line in lines],
                    zones=[{"name": zone.name, "vertices": zone.vertices}])
    detector, runtime = build_detector(ModelProfile(args.models / setup["weights"], args.runtime,
                                                    setup["input_size"], setup["threshold"]))
    engine = Engine(config, detector.detect)
    predicted, events, inside, cost = {}, [], {}, []
    frame = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frame += 1
        started = perf_counter()
        step = engine.step(frame-1, (frame-1)/fps, image)
        cost.append(perf_counter()-started)
        shown = {t.track for t in step.tracks}
        predicted[frame] = [(k, tuple(box)) for k, box in step.boxes.items() if k in shown]
        inside[frame] = sum(zone.locate(t.point) is True for t in step.tracks)
        events += [dict(line=e.line, direction=e.direction, time=e.crossing_time, track=e.track) for e in step.events]
    scored = range(min(truth), max(truth)+1)
    samples = [TrajectorySample(str(i), 0, f, (f-1)/fps, ((b[0]+b[2])/2, b[3])) for f, rows in truth.items() for i, b in rows]
    real = [dict(line=c.gate, direction=c.direction, time=c.crossing_time) for line in lines
            for c in derive_crossings(samples, line, max_gap_seconds=1.5/fps+1e-6)]
    first, last = (scored[0]-1)/fps, (scored[-1]-1)/fps
    counted = [e for e in events if first <= e["time"] <= last]
    by_line = match_events(real, counted, 1.0)
    matched = sum(row["matched"] for row in by_line.values())
    expected = {f: sum(zone.locate(((b[0]+b[2])/2, b[3])) is True for _, b in truth.get(f, [])) for f in scored}
    error = [inside.get(f, 0)-expected[f] for f in scored]

    def rate(total):
        return dict(value=matched/total if total else None, matched=matched, total=total,
                    interval=wilson(matched, total) if total else None)

    recall, precision = rate(len(real)), rate(len(counted))
    need = frozen["pass"]
    report = dict(schema="visionflow.vehicle-eval/v1", clip=name, setup=args.setup, **setup, runtime=runtime, fps=fps,
                  frames=frame, scored_frames=len(scored), recall=recall, precision=precision, by_line=by_line,
                  passed=bool(real and counted and recall["value"] >= need["recall"] and precision["value"] >= need["precision"]),
                  tracking=evaluate({f: truth.get(f, []) for f in scored}, {f: predicted.get(f, []) for f in scored}),
                  labelled_tracks=len({i for rows in truth.values() for i, _ in rows}),
                  occupancy=dict(mean_truth=float(np.mean(list(expected.values()))), mae=float(np.mean(np.abs(error))),
                                 bias=float(np.mean(error))), engine_ms_p50=float(np.median(cost)*1000))
    args.output.mkdir(parents=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=1))
    (args.output / "events.json").write_text(json.dumps(dict(truth=real, predicted=events), indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
