"""Check every alert rule on labelled footage, following qualification/rules-frozen.json.

Expected alerts come from the rule engine running on human-labelled tracks,
actual alerts from the same rule engine running on the system's own output.
"""
import argparse
from collections import Counter, defaultdict
import configparser
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from tools.track_mot import load_sequence
from visionflow.accuracy import wilson
from visionflow.cache import Box
from visionflow.config import Config
from visionflow.core import Counter as Lines, Observation
from visionflow.engine import Engine, Step
from visionflow.models import ModelProfile, build_detector
from visionflow.rules import Rule, RuleEngine


def load_svmot(clip: Path):
    """SVMOT: MOT rows for every vehicle class, scored inside the region mask."""
    info = configparser.ConfigParser()
    info.read(clip / "seqinfo.ini")
    images = sorted((clip / "img").glob("*.jpg"))
    if len(images) != int(info["Sequence"]["seqLength"]):
        raise ValueError(f"{clip.name} is incomplete")
    mask = cv2.imread(str(clip / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
    labels = defaultdict(list)
    for line in (clip / "gt" / "gt.txt").read_text().splitlines():
        frame, ident, x, y, w, h = (int(float(v)) for v in line.split(",")[:6])
        if inside(mask, x, y, w, h):
            labels[frame-1].append((ident, (x, y, x+w, y+h)))
    return (lambda: (cv2.imread(str(p)) for p in images)), float(info["Sequence"]["frameRate"]), dict(labels)


def inside(mask, x, y, w, h):
    row = min(mask.shape[0]-1, max(0, int(y+h/2)))
    column = min(mask.shape[1]-1, max(0, int(x+w/2)))
    return bool(mask[row, column] > 127)


def load(clip: Path):
    """Return (frame reader, fps, labels by zero-based frame index)."""
    if (clip / "roi_mask.png").exists():
        return load_svmot(clip)
    if (clip / "gt").is_dir():
        images, fps, labels = load_sequence(clip)
        return (lambda: (cv2.imread(str(p)) for p in images)), fps, {f-1: r for f, r in labels.items()}
    labels, name = defaultdict(list), clip.name
    for line in (clip / f"{name}_GroundTruth.txt").read_text().splitlines():
        frame, ident, x, y, w, h = (int(float(v)) for v in line.split(",")[:6])
        if frame:
            labels[frame-1].append((ident, (x, y, x+w, y+h)))
    for frame, rows in labels.items():
        ids = [i for i, _ in rows]
        labels[frame] = [row for row in rows if ids.count(row[0]) == 1]
    video = str(clip / f"{name}_Original-video.mp4")

    def read():
        capture = cv2.VideoCapture(video)
        while (item := capture.read())[0]:
            yield item[1]
    return read, cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS), dict(labels)


def match(expected, actual, tolerance):
    if not expected or not actual:
        return 0
    cost = np.abs(np.subtract.outer(expected, actual))
    rows, columns = linear_sum_assignment(np.where(cost <= tolerance, cost, 1e6))
    return int(sum(cost[r, c] <= tolerance for r, c in zip(rows, columns)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--runtime", default="opencv")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--protocol", type=Path, default=Path("qualification/rules-frozen.json"))
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    frozen = json.loads(args.protocol.read_text())
    setup, name = frozen["setup"], args.clip.name
    vehicles = frozen["clips"][name] == "vehicles"
    read, fps, labels = load(args.clip)
    height, width = next(read()).shape[:2]
    xs, ys = np.linspace(0, width, 4), np.linspace(0, height, 4)
    zones = [{"name": f"r{r}c{c}", "vertices": [(xs[c], ys[r]), (xs[c+1], ys[r]), (xs[c+1], ys[r+1]), (xs[c], ys[r+1])]}
             for r in range(3) for c in range(3)]
    gates = [{"name": "horizontal", "start": (0, height/2), "end": (width, height/2)},
             {"name": "vertical", "start": (width/2, 0), "end": (width/2, height)}]
    config = Config(camera=name, fps=fps, method=setup["method"], anchor=setup["anchor"], gates=gates, zones=zones,
                    confirm_crossing=setup["confirm_crossing"], classes=[1, 2, 3, 5, 7] if vehicles else [0],
                    group_enclosed_vehicles=vehicles)
    rules, cells = [], {}
    for kind, options in frozen["rules"].items():
        places = ([dict(gate=g["name"], direction=d) for g in gates for d in ("negative_to_positive", "positive_to_negative")]
                  if kind == "wrong_way" else [dict(zone=z["name"]) for z in zones])
        for place in places:
            key = f"{len(rules):032x}"
            cells[key] = (kind, "/".join(place.values()))
            rules.append(Rule(id=key, name=key, kind=kind, cooldown_s=frozen["cooldown_s"], **place, **options))
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "boxes.json"
    if not cache.exists():
        detector, _ = build_detector(ModelProfile(args.models / setup["weights"], args.runtime,
                                                  setup["input_size"], setup["threshold"]))
        rows = [[[round(float(v), 3) for v in (b.x, b.y, b.width, b.height)]+[round(float(b.score), 5), b.category]
                 for b in detector.detect(image)] for image in read()]
        cache.write_text(json.dumps(rows))
    boxes = [tuple(Box(*row) for row in rows) for rows in json.loads(cache.read_text())]
    if (args.clip / "roi_mask.png").exists():
        mask = cv2.imread(str(args.clip / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
        boxes = [tuple(b for b in rows if inside(mask, b.x, b.y, b.width, b.height)) for rows in boxes]
    engine, system = Engine(config, lambda image: ()), RuleEngine(rules, config)
    truth, counter = RuleEngine(rules, config), Lines(name, engine.counter.lines)
    actual, expected = defaultdict(list), defaultdict(list)
    blank = np.zeros((height, width, 3), np.uint8)
    first, last = min(labels), max(labels)
    for index in range(first, last+1):
        stamp = index/fps
        step = engine.step(index-first, stamp, blank, replay=lambda index=index: boxes[index])
        for alert in system.evaluate(stamp, stamp, step):
            actual[alert.rule_id].append(stamp)
        rows = labels.get(index, [])
        tracks = tuple(Observation(i, ((b[0]+b[2])/2, b[3]), 1.0, 2 if vehicles else 0) for i, b in rows)
        real = Step(counter.update(index-first, stamp, tracks), (), tracks, dict(rows), None, True, "labels",
                    True, (0, 0, 0, 0))
        for alert in truth.evaluate(stamp, stamp, real):
            expected[alert.rule_id].append(stamp)
    total = defaultdict(Counter)
    for key, (kind, _) in cells.items():
        e, a = expected[key], actual[key]
        hit = match(e, a, 2.0)
        total[kind].update(expected=len(e), actual=len(a), matched=hit, extra=len(a)-hit,
                           firing_cells=bool(e), quiet_cells=not e, quiet_kept=not e and not a)
    seconds = (last-first+1)/fps
    report = dict(schema="visionflow.rule-eval/v1", clip=name, seconds=round(seconds, 2), rules={k: dict(v) for k, v in total.items()},
                  cells=[dict(kind=k, place=p, expected=expected[key], actual=actual[key]) for key, (k, p) in cells.items()])
    (args.output / "report.json").write_text(json.dumps(report, indent=1))
    for kind, v in total.items():
        rate = lambda n: n*3600/seconds
        low = chi2.ppf(.025, 2*v["extra"])/2 if v["extra"] else 0
        print(f"{name:15s} {kind:16s} found {v['matched']}/{v['expected']} {wilson(v['matched'], v['expected'])} "
              f"quiet {v['quiet_kept']}/{v['quiet_cells']} extra {v['extra']} "
              f"= {rate(v['extra']):.0f}/h [{rate(low):.0f}, {rate(chi2.ppf(.975, 2*v['extra']+2)/2):.0f}]")


if __name__ == "__main__":
    main()
