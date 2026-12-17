"""Evaluate frozen real-video annotations and identical scored box caches."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import random
import resource
from statistics import mean

from pipeline import Config, process

DIRECTIONS = ("negative_to_positive", "positive_to_negative")
METHODS = ("motion", "sort", "bytetrack")


def match(expected, predicted, tolerance):
    actual = iter(sorted(expected))
    target = next(actual, None)
    tp = 0
    for timestamp in sorted(predicted):
        while target is not None and target < timestamp-tolerance:
            target = next(actual, None)
        if target is not None and abs(target-timestamp) <= tolerance:
            tp += 1
            target = next(actual, None)
    return tp, len(predicted)-tp, len(expected)-tp


def summarize(counts):
    tp, fp, fn = map(sum, zip(*counts, strict=True))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                signed_error=fp-fn, mae=mean(abs(b-c) for _, b, c in counts))


def bootstrap(by_clip):
    rng = random.Random(431)
    vals = []
    for _ in range(2000):
        rows = [row for clip in rng.choices(by_clip, k=len(by_clip)) for row in clip]
        score = summarize(rows)["f1"]
        if score is not None:
            vals.append(score)
    vals.sort()
    return [vals[len(vals)//40], vals[-1-len(vals)//40]] if vals else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=["development", "holdout"], required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("real_manifest.json"))
    parser.add_argument("--variant", choices=["frozen", "dwell", "vehicle-nms", "combined", "grouped"],
                        default="frozen")
    parser.add_argument("--timing", choices=["confirmation", "interpolated"], default="confirmation")
    args = parser.parse_args()
    manifest_path = args.manifest
    spec = json.loads(manifest_path.read_text())
    fps = spec["fps"]
    grouped = args.variant == "grouped"
    event_time = "crossing_time" if args.timing == "interpolated" else "time"
    runs = {}
    for name, clip in spec["clips"].items():
        if clip["split"] != args.split:
            continue
        video = args.assets / f"{name}.avi"
        cache = args.assets / f"{name}.json"
        runs[name] = {}
        for method in METHODS:
            x1, y1, x2, y2 = clip["line"]
            config = Config(camera=name, gates=[dict(name="gate", start=(x1, y1), end=(x2, y2))],
                            method=method, fps=fps, classes=clip["classes"],
                            group_enclosed_vehicles=grouped and method != "motion",
                            expected_frames=clip.get("expected_frames", spec["expected_frames"]),
                            confirm_crossing=2 if args.variant in {"dwell", "combined"} else 1,
                            suppress_cross_class_vehicles=args.variant in {"vehicle-nms", "combined"})
            result = process(video, config, cache=cache if method != "motion" else None)
            result["counts"] = {
                direction: match(
                    [frame/fps for frame, d, _ in clip["events"] if direction == d],
                    [row[event_time]
                     for row in result["events"] if row["direction"] == direction],
                    spec["tolerance_seconds"]+1e-9)
                for direction in DIRECTIONS}
            runs[name][method] = result
    totals = {}
    for method in METHODS:
        directions = {d: summarize([clip[method]["counts"][d] for clip in runs.values()])
                      for d in DIRECTIONS}
        by_clip = [list(clip[method]["counts"].values()) for clip in runs.values()]
        totals[method] = dict(overall=summarize([row for clip in by_clip for row in clip]),
                              directional=directions, clip_bootstrap_f1_95=bootstrap(by_clip))
    with manifest_path.open("rb") as source:
        manifest_hash = file_digest(source, "sha256").hexdigest()
    args.output.write_text(json.dumps(dict(manifest_sha256=manifest_hash, variant=args.variant, timing=args.timing, runs=runs, totals=totals,
                                           peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                           affinity=sorted(os.sched_getaffinity(0))), indent=2)+"\n")


if __name__ == "__main__":
    main()
