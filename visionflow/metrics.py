"""One-to-one timestamp matching for independently labeled gate crossings."""
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import mean

DIRECTIONS = ("negative_to_positive", "positive_to_negative")


def match(expected, predicted, tolerance):
    """Maximum cardinality for ordered times within a fixed symmetric tolerance."""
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
    if not counts:
        return dict(tp=0, fp=0, fn=0, precision=None, recall=None, f1=None, signed_error=0, mae=None)
    tp, fp, fn = map(sum, zip(*counts, strict=True))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                signed_error=fp-fn, mae=mean(abs(b-c) for _, b, c in counts))


def read_events(path: Path, time_field: str):
    channels = defaultdict(list)
    with path.open() as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                gate, direction, timestamp = row["line"], row["direction"], row[time_field]
                if not isinstance(gate, str) or not gate or direction not in DIRECTIONS:
                    raise ValueError("invalid line or direction")
                if isinstance(timestamp, bool) or not isinstance(timestamp, (int,float)):
                    raise ValueError("invalid timestamp")
                if not isfinite(timestamp) or timestamp < 0:
                    raise ValueError("invalid timestamp")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid crossing record") from exc
            channels[gate, direction].append(timestamp)
    return channels


def assess(labels: Path, predictions: Path, tolerance: float, time_field: str = "time"):
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite nonnegative number")
    truth = read_events(labels,"time")
    observed = read_events(predictions,time_field)
    gates = {gate for gate, _ in truth.keys() | observed.keys()}
    count_rows = []
    breakdown = []
    for gate in sorted(gates):
        for direction in DIRECTIONS:
            counts = match(truth[gate,direction], observed[gate,direction], tolerance+1e-9)
            count_rows.append(counts)
            breakdown.append(dict(line=gate,direction=direction,**summarize([counts])))
    return {"schema":"visionflow.assessment/v1","tolerance_seconds":tolerance,
            "prediction_time_field":time_field,"overall":summarize(count_rows),
            "by_line_and_direction":breakdown}
