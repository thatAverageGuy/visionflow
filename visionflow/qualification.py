"""Camera-level split validation and class-aware crossing qualification."""
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
import random

from .fingerprint import digest
from .metrics import DIRECTIONS, summarize

SPLITS = {"development", "validation", "test"}
PROVENANCE = {"human", "dataset", "trajectory", "synthetic", "pseudo", "visual_agent"}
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
        if row.get("admitted"):
            provenance = row["annotation_provenance"]
            exploratory = (provenance == "visual_agent" and split != "test"
                           and row.get("validation_scope") == "exploratory derivative")
            if (row["rights"] != "commercial" or (provenance != "human" and not exploratory)
                    or not row.get("labels_file") or not row.get("labels_sha256")):
                raise ValueError(f"event scoring requires rights and suitable labels: {key}")
            count, review, reviewers = row.get("label_count"), row.get("review_fraction",0), row.get("reviewers",1)
            if (type(count) is not int or count < 0 or type(review) not in (int,float)
                    or not 0 <= review <= 1 or type(reviewers) is not int or reviewers < 1):
                raise ValueError(f"invalid label or review count: {key}")
            if review > 0 and reviewers < 2:
                raise ValueError(f"double review requires two reviewers: {key}")
        if root is not None:
            for kind in ("source", "labels"):
                if kind == "labels" and not row.get("labels_file"):
                    continue
                path = (root / row[f"{kind}_file"]).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise ValueError(f"file leaves corpus root: {key}")
                if digest(path) != row[f"{kind}_sha256"]:
                    raise ValueError(f"fingerprint mismatch for {key} {kind}")
                if kind == "labels" and row.get("admitted"):
                    labels = read_rows(path,"time",{key})
                    if len(labels) != row["label_count"] or len(set(labels)) != len(labels):
                        raise ValueError(f"label count mismatch or duplicated label: {key}")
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


def disposition(protocol, corpus, scored_rows, labels, score, split):
    """Separate one-split diagnostics from the frozen qualification decision."""
    if split != "test":
        return {"status":"exploratory","reason":"selection split"}
    requirements = protocol["corpus"]
    group_counts = defaultdict(set)
    human_rows = [row for row in corpus["clips"]
                  if row.get("admitted") and row.get("annotation_provenance") == "human"]
    for row in human_rows:
        group_counts[row["split"]].add(row["camera_group"])
    test_classes = defaultdict(int)
    for (_,_,_,category),_ in labels:
        test_classes[category]+=1
    total_labels = sum(row["label_count"] for row in human_rows)
    missing = [name for name,count in requirements["minimum_camera_groups"].items()
               if len(group_counts[name]) < count]
    if (missing or total_labels < requirements["minimum_crossings"]
            or len(labels) < requirements["minimum_test_crossings"]
            or any(test_classes[c] < requirements["minimum_test_crossings_per_primary_class"]
                   for c in ("vehicle","person"))
            or not all(row.get("review_fraction",0) >= requirements["double_review_fraction"]
                       for row in scored_rows)):
        return {"status":"insufficient_evidence","camera_groups_below_minimum":missing,
                "declared_independent_crossings":total_labels,"test_crossings":len(labels)}
    gates = protocol["gates"]
    interval=score["camera_bootstrap_f1_95"]
    checks = {
        "f1":(score["overall"]["f1"] or 0) >= gates["f1_micro"],
        "class_f1":all((score["by_class"].get(name,{}).get("f1") or 0) >= gates["class_f1"]
                       for name in ("vehicle","person")),
        "count_error":score["normalized_directional_count_error"] is not None
                      and score["normalized_directional_count_error"] <= gates["normalized_directional_count_error_max"],
        "duplicates":score["duplicate_rate"] is not None and score["duplicate_rate"] <= gates["duplicate_rate_max"],
        "confidence":interval is not None and interval[0] >= gates["camera_bootstrap_f1_lower95"],
    }
    return {"status":"passed" if all(checks.values()) else "failed", "checks":checks}
