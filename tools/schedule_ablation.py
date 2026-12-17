"""Compare inference scheduling policies against full-cadence detection.

Policies: full cadence, fixed stride, and the budgeted adaptive scheduler with
its priority signals (heartbeat, gate proximity, motion) enabled or ablated.
Without independent labels the reference is the full-cadence event stream on
the same detector and tracker, so the score measures what scheduling loses,
not absolute accuracy. Where a labels file exists, every policy is also scored
against it.
"""
import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from visionflow import pipeline
from visionflow.detection import YoloX
from visionflow.scheduling import BudgetScheduler


def match(reference, candidate, tolerance):
    keys = {(e["line"], e["direction"]) for e in reference + candidate}
    tp = 0
    for key in keys:
        r = [e["time"] for e in reference if (e["line"], e["direction"]) == key]
        c = [e["time"] for e in candidate if (e["line"], e["direction"]) == key]
        if r and c:
            cost = np.abs(np.subtract.outer(r, c))
            rows, cols = linear_sum_assignment(cost)
            tp += int((cost[rows, cols] <= tolerance).sum())
    precision = tp/len(candidate) if candidate else float("nan")
    recall = tp/len(reference) if reference else float("nan")
    f1 = 2*tp/(len(reference)+len(candidate)) if reference or candidate else float("nan")
    return dict(tp=tp, reference=len(reference), candidate=len(candidate),
                precision=precision, recall=recall, f1=f1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--tolerance", type=float, default=.5)
    parser.add_argument("--label-interval", type=float, nargs=2, help="seconds covered by the labels")
    parser.add_argument("--decoder", default="ffmpeg-nvdec")
    args = parser.parse_args()
    base = json.loads(args.config.read_text())
    fps = base["fps"]
    policies = [("full", {}, None)]
    for stride in (2, 3, 4):
        if stride/fps <= .5:
            policies.append((f"stride-{stride}", {"detect_every": stride}, None))
    for stride in (2, 3, 4):
        if stride/fps <= .5:
            policies.append((f"stride-{stride}-clock", {"detect_every": stride,
                                                        "adaptive_measurement_clock": True}, None))
    for hz in (15, 10, 7.5, 5):
        if hz < fps:
            policies.append((f"adaptive-clock-{hz:g}hz", {"detector_budget_hz": hz,
                                                           "adaptive_measurement_clock": True}, None))
            policies.append((f"budget-only-clock-{hz:g}hz", {"detector_budget_hz": hz,
                                                              "adaptive_measurement_clock": True},
                             dict(near_gate_px=-1, motion_threshold=1e9)))
    for hz in (15, 10, 7.5, 5):
        if hz < fps:
            policies.append((f"adaptive-{hz:g}hz", {"detector_budget_hz": hz}, None))
            policies.append((f"budget-only-{hz:g}hz", {"detector_budget_hz": hz},
                             dict(near_gate_px=-1, motion_threshold=1e9)))
    for hz in (10, 5):
        if hz < fps:
            policies.append((f"adaptive-no-motion-{hz:g}hz", {"detector_budget_hz": hz},
                             dict(motion_threshold=1e9)))
            policies.append((f"adaptive-no-gate-{hz:g}hz", {"detector_budget_hz": hz},
                             dict(near_gate_px=-1)))
    detector = YoloX(args.weights, .1, runtime="ort-cuda-graph", input_size=args.input_size)
    labels = ([json.loads(line) for line in args.labels.read_text().splitlines() if line.strip()]
              if args.labels else None)
    args.output.mkdir(parents=True, exist_ok=True)
    results, reference = {}, None
    original = pipeline.BudgetScheduler
    for name, overrides, scheduler_options in policies:
        config = pipeline.Config.model_validate(base | overrides)
        pipeline.BudgetScheduler = partial(BudgetScheduler, **(scheduler_options or {}))
        try:
            started = perf_counter()
            result = pipeline.process(args.video, config, box_detector=detector, decoder=args.decoder)
            wall = perf_counter()-started
        finally:
            pipeline.BudgetScheduler = original
        events = [dict(line=e["line"], direction=e["direction"], time=e["time"])
                  for e in (x if isinstance(x, dict) else x.__dict__ for x in result["events"])]
        if reference is None:
            reference = events
        row = dict(frames=result["frames"], detection_frames=result["detection_frames"],
                   detector_fraction=result["detection_frames"]/result["frames"], wall_s=wall,
                   fps=result["frames"]/wall, events=len(events),
                   vs_full=match(reference, events, args.tolerance))
        if labels is not None:
            window = args.label_interval or (float("-inf"), float("inf"))
            row["vs_labels"] = match([dict(line=e["line"], direction=e["direction"], time=e["time"])
                                      for e in labels],
                                     [e for e in events if window[0] <= e["time"] <= window[1]], args.tolerance)
        results[name] = row
        (args.output / f"{name}.events.json").write_text(json.dumps(events))
        print(f"{name:24s} det {row['detector_fraction']:.2f} fps {row['fps']:.1f} events {len(events)} "
              f"F1-vs-full {row['vs_full']['f1']:.3f}"
              + (f" F1-vs-labels {row['vs_labels']['f1']:.3f}" if labels else ""), flush=True)
    (args.output / "report.json").write_text(json.dumps(dict(
        schema="visionflow.schedule-ablation/v1", video=args.video.name, config=base,
        weights=args.weights.name, tolerance_s=args.tolerance, results=results), indent=1))


if __name__ == "__main__":
    main()
