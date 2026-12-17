"""Camera-level split validation and class-aware crossing qualification."""
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
import random

from .fingerprint import digest
from .metrics import DIRECTIONS, summarize

SPLITS = {"development", "validation", "test"}
PROVENANCE = {"human", "dataset", "trajectory", "synthetic", "pseudo"}
RIGHTS = {"commercial", "research_only", "pending", "excluded"}


def validate_corpus(document, root=None):
    """Validate provenance and prevent leakage across derivative clips."""
    if document.get("schema") != "visionflow.corpus/v1":
        raise ValueError("unsupported corpus schema")
    groups, sources, clips = {}, {}, set()
    for row in document["clips"]:
        key, group, split = (row[field] for field in ("clip", "camera_group", "split"))
        if not key or not group or key in clips or split not in SPLITS:
            raise ValueError("invalid or repeated clip")
        clips.add(key)
        if groups.setdefault(group, split) != split:
            raise ValueError(f"camera group crosses splits: {group}")
        sha = row["source_sha256"]
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(f"invalid source hash: {key}")
        if sources.setdefault(sha, group) != group:
            raise ValueError(f"source appears under more than one camera group: {key}")
        if row["rights"] not in RIGHTS or row["annotation_provenance"] not in PROVENANCE:
            raise ValueError(f"invalid rights or annotation provenance: {key}")
        if not all(row[field] for field in ("license", "author", "source_url", "source_file")):
            raise ValueError(f"incomplete media attribution: {key}")
        if row.get("admitted") and (row["rights"] != "commercial"
                                    or row["annotation_provenance"] != "human"
                                    or not row.get("labels_file") or not row.get("labels_sha256")):
            raise ValueError(f"commercial event scoring requires rights and human labels: {key}")
        if root is not None:
            for kind in ("source", "labels"):
                if kind == "labels" and not row.get("labels_file"):
                    continue
                path = (root / row[f"{kind}_file"]).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise ValueError(f"file leaves corpus root: {key}")
                if digest(path) != row[f"{kind}_sha256"]:
                    raise ValueError(f"fingerprint mismatch for {key} {kind}")
    return {split: sum(value == split for value in groups.values()) for split in sorted(SPLITS)}


def read_rows(path, time_field, allowed_clips):
    parsed = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = json.loads(line)
            channel = tuple(row[key] for key in ("clip", "line", "direction", "class"))
            t = row[time_field]
            if (any(not isinstance(v, str) or not v for v in channel)
                    or channel[0] not in allowed_clips or channel[2] not in DIRECTIONS
                    or isinstance(t, bool) or not isfinite(t) or t < 0):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}:{line_number}: invalid or out-of-split event") from exc
        parsed.append((channel, t))
    return parsed


def score_channel(truth, predictions, tolerance):
    """Match cardinality, then identify excess predictions near a truth event."""
    truth, predictions = sorted(truth), sorted(predictions)
    found = candidate = duplicates = near = 0
    for t in predictions:
        while candidate < len(truth) and truth[candidate] < t-tolerance:
            candidate += 1
        if candidate < len(truth) and abs(truth[candidate]-t) <= tolerance:
            found += 1
            candidate += 1
            continue
        while near < len(truth) and truth[near] < t-tolerance:
            near += 1
        if near < len(truth) and abs(truth[near]-t) <= tolerance:
            duplicates += 1
    return (found, len(predictions)-found, len(truth)-found), duplicates


def evaluate(rows, truth, predictions, tolerance=.6, *, bootstrap_repeats=2000):
    if not isfinite(tolerance) or tolerance < 0 or bootstrap_repeats < 1:
        raise ValueError("invalid evaluation settings")
    if not rows or any(not row.get("admitted") for row in rows):
        raise ValueError("evaluate only admitted camera clips")
    by_clip = {row["clip"]: row for row in rows}
    ref, out = defaultdict(list), defaultdict(list)
    for source, target in ((truth, ref), (predictions, out)):
        for channel, stamp in source:
            if channel[0] not in by_clip:
                raise ValueError("event outside evaluation split")
            target[channel].append(stamp)
    camera, classes, conditions = defaultdict(list), defaultdict(list), defaultdict(list)
    for group in {row["camera_group"] for row in rows}:
        camera[group] = []
    results, duplicates = [], 0
    for channel in sorted(ref.keys() | out.keys()):
        clip, gate, direction, category = channel
        counts, dup = score_channel(ref[channel], out[channel], tolerance+1e-9)
        metadata = by_clip[clip]
        camera[metadata["camera_group"]].append(counts)
        classes[category].append(counts)
        for condition in metadata.get("conditions", []):
            conditions[condition].append(counts)
        results.append((counts, dup))
        duplicates += dup
    scores = summarize([counts for counts, _ in results])
    expected = scores["tp"]+scores["fn"]
    predicted = scores["tp"]+scores["fp"]
    rng = random.Random(431)
    groups = sorted(camera)
    sampled = []
    for _ in range(bootstrap_repeats):
        chosen = rng.choices(groups, k=len(groups))
        f1 = summarize([counts for group in chosen for counts in camera[group]])["f1"]
        if f1 is not None:
            sampled.append(f1)
    sampled.sort()
    interval = [sampled[int(q*(len(sampled)-1))] for q in (.025,.975)] if len(groups) > 1 and sampled else None
    return {"overall": scores, "normalized_directional_count_error":
            sum(abs(fp-fn) for (_,fp,fn),_ in results)/expected if expected else None,
            "duplicate_events": duplicates, "duplicate_rate": duplicates/predicted if predicted else None,
            "miss_rate": scores["fn"]/expected if expected else None, "camera_bootstrap_f1_95": interval,
            "by_camera": {k:summarize(v) for k,v in sorted(camera.items())},
            "by_class": {k:summarize(v) for k,v in sorted(classes.items())},
            "by_condition": {k:summarize(v) for k,v in sorted(conditions.items())}}
