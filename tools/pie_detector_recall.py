"""Compare CPU detector recall against labeled boxes in a native-cadence PIE excerpt."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from importlib import metadata
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from zipfile import ZipFile

import cv2
from defusedxml.ElementTree import parse
import numpy as np
from scipy.optimize import linear_sum_assignment

from tools.audit_pie import SPLITS
from visionflow.detection import RoiDetector, YoloX
from visionflow.fingerprint import digest


CLASSES = {"car": 2, "bus": 5, "truck": 7, "bicycle": 1, "bike": 3}
THRESHOLD = .25
IOU = .5
SAMPLE_FPS = Fraction(30)
CATEGORIES = tuple(sorted({0, *CLASSES.values()}))


class Tiled:
    """Score four overlapping half-frame crops and deduplicate in source space."""

    def __init__(self, detector):
        self.detector = detector

    def detect(self, image):
        height, width = image.shape[:2]
        tile_w, tile_h = (3*width+4)//5, (3*height+4)//5
        boxes = [box
                 for x in (0,width-tile_w)
                 for y in (0,height-tile_h)
                 for box in RoiDetector(self.detector,(x,y,tile_w,tile_h)).detect(image)]
        if not boxes:
            return ()
        indices = cv2.dnn.NMSBoxesBatched(
            [(b.x,b.y,b.width,b.height) for b in boxes],
            [b.score for b in boxes],
            [b.category for b in boxes], THRESHOLD, .45,
        )
        return tuple(boxes[int(i)] for i in np.asarray(indices).ravel())


def load_labels(archive, member, frames):
    if SPLITS.get(Path(member).parent.name) not in {"development", "validation"}:
        raise ValueError("only development and validation labels are permitted")
    with ZipFile(archive) as source, source.open(member) as xml:
        root = parse(xml, forbid_dtd=True).getroot()
    by_frame = defaultdict(list)
    for track in root.findall("track"):
        kind = track.attrib["label"]
        if kind not in ("pedestrian", "vehicle"):
            continue
        for box in track.findall("box"):
            n = int(box.attrib["frame"])
            if n not in frames or box.get("outside") == "1":
                continue
            category = 0 if kind == "pedestrian" else CLASSES.get(box.findtext('attribute[@name="type"]'))
            if category is not None:
                rect = [float(box.attrib[key]) for key in ("xtl","ytl","xbr","ybr")]
                if not np.isfinite(rect).all() or rect[0] >= rect[2] or rect[1] >= rect[3]:
                    raise ValueError(f"invalid annotation rectangle at frame {n}")
                by_frame[n].append((category, int(box.attrib["occluded"]), rect))
    return by_frame


def match_boxes(expected, predictions):
    if not len(expected) or not len(predictions):
        return set()
    truth, found = np.asarray(expected), np.asarray(predictions)
    overlap = np.maximum(0, np.minimum(truth[:, None, 2:], found[:, 2:])
                         - np.maximum(truth[:, None, :2], found[:, :2])).prod(axis=2)
    union = ((truth[:, 2:]-truth[:, :2]).prod(axis=1)[:, None]
             + (found[:, 2:]-found[:, :2]).prod(axis=1)-overlap)
    accepted = (union > 0) & (overlap >= IOU*union)
    rows, cols = linear_sum_assignment(accepted, maximize=True)
    return {r for r,c in zip(rows,cols,strict=True) if accepted[r,c]}


def compare(video, labels, frames, detectors):
    import av

    totals = {name: defaultdict(Counter) for name in detectors}
    outcomes = defaultdict(list)
    with av.open(video,mode="r") as container:
        stream = container.streams.video[0]
        if stream.average_rate != SAMPLE_FPS:
            raise ValueError("PIE excerpt must preserve native 30 FPS timestamps")
        stream.codec_context.thread_count = 1
        container.seek(int(min(frames) / SAMPLE_FPS * av.time_base))
        seen = set()
        for image in container.decode(stream):
            if image.pts is None or image.time_base is None:
                raise ValueError("PIE excerpt frame has no presentation time")
            stamp = image.pts * image.time_base * SAMPLE_FPS
            n = round(stamp)
            if n > max(frames):
                break
            if n not in frames:
                continue
            if abs(stamp-n) > Fraction(1, 40) or n in seen or image.is_corrupt:
                raise ValueError(f"invalid source frame alignment at {n}")
            seen.add(n)
            frame = image.to_ndarray(format="bgr24")
            for name, detector in detectors.items():
                start = perf_counter_ns()
                detections = detector.detect(frame)
                elapsed = (perf_counter_ns()-start)/1e6
                missed = []
                for category in CATEGORIES:
                    truth = [(occ, rect) for cls, occ, rect in labels[n] if cls == category]
                    boxes = [(box.x,box.y,box.x+box.width,box.y+box.height)
                             for box in detections if box.category == category]
                    matched = match_boxes([rect for _, rect in truth],boxes)
                    for i, (occ, _) in enumerate(truth):
                        result = totals[name][f"class_{category}_occlusion_{occ}"]
                        result["labeled"] += 1
                        result["matched"] += i in matched
                        if i not in matched:
                            missed.append({"category":category,"occlusion":occ,"xyxy":truth[i][1]})
                outcomes[name].append({"frame":n,"detector_ms":elapsed,"missed":missed})
    if seen != frames:
        raise ValueError(f"missing source frames: {sorted(frames-seen)}")
    return {name: {"coverage": totals[name], "per_frame": outcomes[name],
                   "detector_ms_after_first_median": median(r["detector_ms"] for r in outcomes[name][1:])}
            for name in detectors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("member")
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--tiny", type=Path, required=True)
    parser.add_argument("--tiny-tiling", action="store_true")
    args = parser.parse_args()
    if args.stride < 1 or args.first < 0 or args.last-args.first < args.stride:
        parser.error("provide a valid range with at least two selected frames")
    frames = set(range(args.first,args.last+1,args.stride))
    labels = load_labels(args.archive,args.member,frames)
    if not labels:
        parser.error("selected interval contains no supported ground truth")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    detectors = {
        "original": YoloX(args.original,THRESHOLD),
        "tiny": YoloX(args.tiny,THRESHOLD,runtime="ort",input_size=416),
    }
    if args.tiny_tiling:
        detectors["tiny_tiled"] = Tiled(YoloX(args.tiny,THRESHOLD,runtime="ort",input_size=416))
    results = compare(args.video,labels,frames,detectors)
    print(json.dumps({
        "scope": "sampled PIE annotated-box recall",
        "frame_ids": sorted(frames), "score_threshold": THRESHOLD, "iou_threshold": IOU,
        "annotation_file": args.member, "archive_sha256": digest(args.archive),
        "weights_sha256": {"original":digest(args.original),"tiny":digest(args.tiny)},
        "packages": {name:metadata.version(name) for name in ("av","onnxruntime","opencv-python")},
        "results": results,
    },indent=2))


if __name__ == "__main__":
    main()
