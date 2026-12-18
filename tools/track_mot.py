"""Evaluate tracking, line counting and zone occupancy on MOTChallenge sequences.

MOTChallenge ground truth is exhaustive for pedestrians inside its rules, so
precision-side metrics are meaningful (unlike PIE). Counting truth is derived
from ground-truth trajectories with the same frozen geometry rule as the
system: one horizontal and one vertical line through the image centre, and a
centre zone covering the middle half of each axis. Points are box bottoms.
Data: MOT15/MOT20 (CC BY-NC-SA 3.0), evaluation and showcase use only.
"""
import argparse
import configparser
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from visionflow.box_tracking import BoxTracker
from visionflow.core import Counter, Line, Observation
from visionflow.detection import YoloX
from visionflow.mot_metrics import evaluate
from visionflow.relink import Relinker
from visionflow.trajectory_truth import TrajectorySample, derive_crossings
from visionflow.zones import Zone

KNOWN_FPS = {"PETS09-S2L1": 7, "TUD-Stadtmitte": 25, "TUD-Campus": 25, "Venice-2": 30,
             "ADL-Rundle-6": 30, "ADL-Rundle-8": 30, "KITTI-17": 10, "KITTI-13": 10}


def load_sequence(path: Path):
    images = sorted((path / "img1").glob("*.jpg"))
    info = path / "seqinfo.ini"
    if info.exists():
        parser = configparser.ConfigParser()
        parser.read(info)
        fps = float(parser["Sequence"]["frameRate"])
    else:
        fps = float(KNOWN_FPS[path.name])
    truth = defaultdict(list)
    for line in (path / "gt" / "gt.txt").read_text().splitlines():
        v = [float(x) for x in line.split(",")]
        frame, ident, x, y, w, h = int(v[0]), int(v[1]), *v[2:6]
        if len(v) == 9 and (v[6] == 0 or int(v[7]) != 1):
            continue  # MOT16+ rows (9 columns): keep pedestrians (class 1) marked for evaluation
        truth[frame].append((ident, (x, y, x+w, y+h)))
    return images, fps, truth


def geometry(width, height, deadband=2.0):
    lines = (Line("horizontal", (0.0, height/2), (float(width), height/2), deadband),
             Line("vertical", (width/2, 0.0), (width/2, float(height)), deadband))
    zone = Zone("centre", ((width/4, height/4), (3*width/4, height/4), (3*width/4, 3*height/4), (width/4, 3*height/4)))
    return lines, zone


def match_events(truth, predicted, tolerance):
    """One-to-one match by line and direction within a time tolerance."""
    result = {}
    keys = {(e["line"], e["direction"]) for e in truth} | {(e["line"], e["direction"]) for e in predicted}
    for key in sorted(keys):
        t = [e["time"] for e in truth if (e["line"], e["direction"]) == key]
        p = [e["time"] for e in predicted if (e["line"], e["direction"]) == key]
        matched, errors = 0, []
        if t and p:
            cost = np.abs(np.subtract.outer(t, p))
            rows, cols = linear_sum_assignment(np.where(cost <= tolerance, cost, 1e6))
            for r, c in zip(rows, cols):
                if cost[r, c] <= tolerance:
                    matched += 1
                    errors.append(p[c]-t[r])
        result["/".join(key)] = dict(truth=len(t), predicted=len(p), matched=matched,
                                     missed=len(t)-matched, extra=len(p)-matched,
                                     median_offset_s=float(np.median(errors)) if errors else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--runtime", default="ort-cuda-graph")
    parser.add_argument("--threshold", type=float, default=.1)
    parser.add_argument("--lost-buffer", type=int, default=30)
    parser.add_argument("--relink", action="store_true")
    parser.add_argument("--relink-appearance", type=float, default=.25)
    parser.add_argument("--reid", type=Path)
    parser.add_argument("--confirm", type=int, default=1, help="Counter confirm_crossing (observed frames)")
    parser.add_argument("--deadband", type=float, default=0.0, help="line deadband as %% of image height (0 = 2 px)")
    parser.add_argument("--tolerance", type=float, default=1.0, help="event match window, seconds")
    args = parser.parse_args()
    images, fps, truth = load_sequence(args.sequence)
    height, width = cv2.imread(str(images[0])).shape[:2]
    # Counting uses the configured deadband; truth uses the exact line (deadband only changes ties).
    lines, zone = geometry(width, height, args.deadband*height/100 if args.deadband else 2.0)
    truth_lines, _ = geometry(width, height)
    detector = YoloX(args.weights, args.threshold, runtime=args.runtime, input_size=args.input_size)
    # Lost buffer is given in frames at 30 FPS; scale it to the sequence rate.
    tracker = BoxTracker("bytetrack", fps, max(1, round(args.lost_buffer*fps/30)), anchor="bottom")
    relinker = None
    if args.relink:
        options = {}
        if args.reid:
            from visionflow.reid import OsnetEmbedder, cosine_distance
            options = dict(embed=OsnetEmbedder(args.reid), compare=cosine_distance)
        relinker = Relinker(max_gap=max(1, round(90*fps/30)), max_appearance=args.relink_appearance, **options)
    counter = Counter("mot", lines, confirm_crossing=args.confirm)
    predicted, events, occupancy_pred, detector_ns = defaultdict(list), [], {}, []
    for index, path in enumerate(images, start=1):
        image = cv2.imread(str(path))
        started = perf_counter_ns()
        boxes = tuple(b for b in detector.detect(image) if b.category == 0)
        detector_ns.append(perf_counter_ns()-started)
        rows = tracker.update_boxes(index, boxes)
        if relinker is not None:
            rows = relinker.update(index, image, rows)
        observations = []
        for identifier, (x1, y1, x2, y2), score, category in rows:
            predicted[index].append((identifier, (x1, y1, x2, y2)))
            observations.append(Observation(identifier, ((x1+x2)/2, y2), min(1.0, float(score)), category))
        occupancy_pred[index] = sum(zone.locate(o.point) is True for o in observations)
        for event in counter.update(index, (index-1)/fps, tuple(observations)):
            events.append(dict(line=event.line, direction=event.direction, time=event.crossing_time, track=event.track))
    samples = [TrajectorySample(str(i), 0, f, (f-1)/fps, ((b[0]+b[2])/2, b[3]))
               for f, rows in truth.items() for i, b in rows]
    truth_events = [dict(line=line.name, direction=c.direction, time=c.crossing_time)
                    for line in truth_lines
                    for c in derive_crossings(samples, line, max_gap_seconds=1.5/fps+1e-6)]
    frames = range(1, len(images)+1)
    occupancy_truth = {f: sum(zone.locate(((b[0]+b[2])/2, b[3])) is True for _, b in truth.get(f, [])) for f in frames}
    metrics = evaluate({f: truth.get(f, []) for f in frames}, {f: predicted.get(f, []) for f in frames})
    counting = match_events(truth_events, events, args.tolerance)
    occ_err = [occupancy_pred.get(f, 0)-occupancy_truth[f] for f in frames]
    report = dict(schema="visionflow.mot-eval/v1", sequence=args.sequence.name, frames=len(images), fps=fps,
                  source=[width, height], weights=args.weights.name, input_size=args.input_size,
                  threshold=args.threshold, confirm=args.confirm, deadband_pct=args.deadband, relink=args.relink, reid=args.reid.name if args.reid else None,
                  tolerance_s=args.tolerance, detector_ms_p50=float(np.median(detector_ns[1:]))/1e6,
                  tracking=metrics, gt_tracks=len({i for r in truth.values() for i, _ in r}),
                  pred_tracks=len({i for r in predicted.values() for i, _ in r}),
                  counting=counting,
                  counting_total=dict(truth=len(truth_events), predicted=len(events),
                                      matched=sum(v["matched"] for v in counting.values())),
                  occupancy=dict(mean_truth=float(np.mean(list(occupancy_truth.values()))),
                                 mae=float(np.mean(np.abs(occ_err))), bias=float(np.mean(occ_err))))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=1))
    (args.output / "events.json").write_text(json.dumps(dict(truth=truth_events, predicted=events), indent=1))
    m, c = metrics, report["counting_total"]
    print(f"{args.sequence.name:16s} HOTA {m['HOTA']:.3f} DetA {m['DetA']:.3f} AssA {m['AssA']:.3f} "
          f"IDF1 {m['IDF1']:.3f} MOTA {m['MOTA']:.3f} IDSW {m['IDSW']} gt {report['gt_tracks']} pred {report['pred_tracks']} | "
          f"crossings truth {c['truth']} pred {c['predicted']} matched {c['matched']} | "
          f"occupancy MAE {report['occupancy']['mae']:.2f} bias {report['occupancy']['bias']:+.2f} "
          f"(mean {report['occupancy']['mean_truth']:.2f}) | det {report['detector_ms_p50']:.1f} ms")


if __name__ == "__main__":
    main()
