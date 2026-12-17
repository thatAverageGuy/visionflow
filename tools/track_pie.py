"""Evaluate detector + tracker configurations on PIE windows with identity labels.

PIE annotates pedestrians and traffic vehicles near the ego path with
persistent IDs and occlusion levels, not every object in view. Recall-side
measures (DetRe, IDR, AssA, recall by occlusion) are therefore the primary
readout. Precision, MOTA and IDF1 are reported but count unlabelled real
objects as false positives.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

from defusedxml.ElementTree import parse
import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.audit_pie import SPLITS
from visionflow.box_tracking import BoxTracker
from visionflow.detection import TiledDetector, YoloX
from visionflow.relink import Relinker, SplitRelinker
from visionflow.mot_metrics import evaluate, iou_matrix
from visionflow.video import open_frames, probe

VEHICLE_TYPES = {"car": 2, "truck": 7, "bus": 5}
GROUPS = {"pedestrian": {0}, "vehicle": {2, 5, 7}}


def load_truth(archive: Path, member: str, first: int, last: int):
    if SPLITS.get(Path(member).parent.name) not in {"development", "validation"}:
        raise ValueError("only development and validation PIE groups are permitted")
    with ZipFile(archive) as source, source.open(member) as xml:
        root = parse(xml, forbid_dtd=True).getroot()
    truth = {group: defaultdict(list) for group in GROUPS}
    occlusion = {}
    for number, track in enumerate(root.findall("track")):
        label = track.attrib["label"]
        if label not in GROUPS:
            continue
        for box in track.findall("box"):
            frame = int(box.attrib["frame"])
            if not first <= frame <= last or box.get("outside") == "1":
                continue
            if label == "vehicle" and box.findtext('attribute[@name="type"]') not in VEHICLE_TYPES:
                continue
            rect = tuple(float(box.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr"))
            truth[label][frame].append((number, rect))
            level = box.findtext('attribute[@name="occlusion"]')
            occlusion[(label, frame, number)] = level if level in ("none", "part", "full") else (
                "part" if box.attrib["occluded"] == "1" else "none")
    return truth, occlusion


def occlusion_report(truth, predicted, occlusion, label):
    """Recall by occlusion level, and whether IDs survive occluded spans."""
    hits = defaultdict(lambda: [0, 0])
    history = defaultdict(list)
    for frame in sorted(truth):
        gt, pr = truth[frame], predicted.get(frame, [])
        sim = iou_matrix([b for _, b in gt], [b for _, b in pr])
        matched = {}
        if sim.size:
            rows, cols = linear_sum_assignment(sim, maximize=True)
            matched = {r: pr[c][0] for r, c in zip(rows, cols) if sim[r, c] >= .5}
        for index, (gid, _) in enumerate(gt):
            level = occlusion[(label, frame, gid)]
            hits[level][0] += index in matched
            hits[level][1] += 1
            history[gid].append((frame, level, matched.get(index)))
    spans = kept = 0
    for rows in history.values():
        for i, (_, level, _) in enumerate(rows):
            if level == "none" or (i and rows[i-1][1] != "none"):
                continue
            before = next((p for _, lv, p in reversed(rows[:i]) if lv == "none" and p is not None), None)
            after = next((p for _, lv, p in rows[i:] if lv == "none" and p is not None), None)
            if before is not None and after is not None:
                spans += 1
                kept += before == after
    return dict(recall_by_occlusion={k: dict(matched=v[0], total=v[1], recall=v[0]/v[1])
                                     for k, v in sorted(hits.items())},
                occluded_spans_bracketed=spans, same_id_after_occlusion=kept,
                id_survival=kept/spans if spans else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="JSON written by tools.fetch_pie_window")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--runtime", default="ort-cuda-graph")
    parser.add_argument("--trackers", default="sort,bytetrack")
    parser.add_argument("--threshold", type=float, default=.1)
    parser.add_argument("--lost-buffer", type=int, default=30)
    parser.add_argument("--decoder", default="ffmpeg-nvdec")
    parser.add_argument("--tiles", action="store_true", help="full frame plus four 60%% crops")
    parser.add_argument("--relink", action="store_true", help="appearance re-association of lost tracks")
    parser.add_argument("--relink-appearance", type=float, default=.35)
    parser.add_argument("--reid", type=Path, help="OSNet ONNX for learned relink embeddings")
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    clip = args.record.with_name(record["clip"])
    first, last = record["requested"]
    member = f"annotations/{record['video']}_annt.xml"
    truth, occlusion = load_truth(args.annotations, member, first, last)
    _, width, height, _ = probe(clip)
    detector = YoloX(args.weights, args.threshold, runtime=args.runtime, input_size=args.input_size)
    if args.tiles:
        detector = TiledDetector(detector)
    trackers = {name: BoxTracker(name, 30.0, args.lost_buffer) for name in args.trackers.split(",")}
    predicted = {name: {g: defaultdict(list) for g in GROUPS} for name in trackers}
    trajectories = {name: defaultdict(list) for name in trackers}
    person_options = {}
    if args.reid:
        # Learned person embedding for pedestrians; colour signature for vehicles.
        from visionflow.reid import OsnetEmbedder, cosine_distance
        person_options = dict(embed=OsnetEmbedder(args.reid), compare=cosine_distance)
    relinkers = ({name: SplitRelinker(Relinker(max_appearance=args.relink_appearance, **person_options),
                                      Relinker(max_appearance=args.relink_appearance))
                  for name in trackers} if args.relink else {})
    detector_ns = []
    for index, _, image in open_frames(clip, args.decoder):
        frame = record["first_source_frame"] + index
        if frame > last:
            break
        started = perf_counter_ns()
        boxes = detector.detect(image)
        detector_ns.append(perf_counter_ns()-started)
        if frame < first:
            for tracker in trackers.values():
                tracker.update_boxes(frame, boxes)  # warm tracks on preceding GOP frames
            continue
        for name, tracker in trackers.items():
            rows = tracker.update_boxes(frame, boxes)
            if name in relinkers:
                rows = relinkers[name].update(frame, image, rows)
            for identifier, xyxy, score, category in rows:
                for group, classes in GROUPS.items():
                    if category in classes:
                        predicted[name][group][frame].append((identifier, xyxy))
                trajectories[name][identifier].append(
                    [frame, round((xyxy[0]+xyxy[2])/2, 1), round((xyxy[1]+xyxy[3])/2, 1),
                     *map(lambda v: round(v, 1), xyxy), round(score, 3), category])
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(schema="visionflow.pie-tracking/v1", video=record["video"], split=SPLITS[record["video"].split("/")[0]],
                  frames=[first, last], clip_sha256=record["clip_sha256"], weights=args.weights.name,
                  input_size=args.input_size, tiles=args.tiles, relink=args.relink, reid=args.reid.name if args.reid else None,
                  relink_appearance=args.relink_appearance,
                  relinks={n: r.relinks for n, r in relinkers.items()}, threshold=args.threshold, lost_buffer=args.lost_buffer,
                  source=[width, height], detector_ms_p50=float(np.median(detector_ns[1:]))/1e6, results={})
    for name in trackers:
        report["results"][name] = {}
        for group in GROUPS:
            gt, pr = truth[group], predicted[name][group]
            frames = {f: gt.get(f, []) for f in range(first, last+1)}
            metrics = evaluate(frames, {f: pr.get(f, []) for f in range(first, last+1)})
            metrics |= occlusion_report(frames, pr, occlusion, group)
            metrics["gt_tracks"] = len({i for rows in gt.values() for i, _ in rows})
            metrics["gt_boxes"] = sum(map(len, gt.values()))
            metrics["pred_tracks"] = len({i for rows in pr.values() for i, _ in rows})
            report["results"][name][group] = metrics
        with (args.output / f"trajectories-{name}.jsonl").open("w") as handle:
            for identifier, points in sorted(trajectories[name].items()):
                handle.write(json.dumps(dict(track=identifier, category=points[0][-1],
                                             points=[p[:7] for p in points])) + "\n")
    (args.output / "report.json").write_text(json.dumps(report, indent=1))
    for name, groups in report["results"].items():
        for group, m in groups.items():
            print(f"{name:9s} {group:10s} HOTA {m['HOTA']:.3f} DetRe {m['DetRe']:.3f} AssA {m['AssA']:.3f} "
                  f"IDR {m['IDR']:.3f} IDF1 {m['IDF1']:.3f} MOTA {m['MOTA']:.3f} IDSW {m['IDSW']} "
                  f"gt {m['gt_tracks']}/{m['gt_boxes']} pred {m['pred_tracks']} "
                  f"occl {json.dumps({k: round(v['recall'], 3) for k, v in m['recall_by_occlusion'].items()})} "
                  f"id-survival {m['same_id_after_occlusion']}/{m['occluded_spans_bracketed']}")


if __name__ == "__main__":
    main()
