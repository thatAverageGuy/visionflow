"""Inventory the public PIE research annotations without opening test labels."""
import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from defusedxml.ElementTree import parse

from visionflow.fingerprint import digest


SPLITS = {
    "set01": "development",
    "set02": "development",
    "set03": "test",
    "set04": "development",
    "set05": "validation",
    "set06": "validation",
}


def inventory(path, suffix, count_clip):
    seen = set()
    groups = {group: {"split": split, "clips": 0} for group, split in SPLITS.items()}
    with ZipFile(path) as archive:
        for info in sorted(archive.infolist(), key=lambda entry: entry.filename):
            member = PurePosixPath(info.filename)
            if not member.name.endswith(suffix):
                continue
            group = member.parent.name
            key = (group, member.name)
            if key in seen or group not in SPLITS:
                raise ValueError(f"unexpected or duplicate PIE clip: {key}")
            seen.add(key)
            row = groups[group]
            row["clips"] += 1
            if row["split"] != "test":
                summary = row.setdefault("counts", Counter())
                with archive.open(info) as xml:
                    summary.update(count_clip(parse(xml, forbid_dtd=True).getroot()))
    return {"sha256": digest(path), "recording_groups": groups}


def actions(root):
    names = {"0": "not_crossing", "1": "crossing", "-1": "irrelevant"}
    return Counter(names[person.attrib["crossing"]] for person in root.findall("pedestrian"))


def spatial(root):
    counts = Counter(source_frames=int(root.findtext("meta/task/size")))
    object_frames = set()
    for track in root.findall("track"):
        label = track.attrib["label"]
        if label not in ("pedestrian", "vehicle"):
            continue
        counts[f"{label}_tracks"] += 1
        for box in track.findall("box"):
            if box.get("outside") == "1":
                continue
            counts[f"{label}_boxes"] += 1
            counts[f"{label}_occlusion_{box.attrib['occluded']}"] += 1
            object_frames.add(int(box.attrib["frame"]))
    counts["frames_with_person_or_vehicle_label"] = len(object_frames)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attributes", type=Path)
    parser.add_argument("--spatial", type=Path)
    args = parser.parse_args()
    report = {
        "schema": "visionflow.pie-inventory/v1",
        "attributes": inventory(args.attributes, "_attributes.xml", actions),
        "spatial": inventory(args.spatial, "_annt.xml", spatial) if args.spatial else None,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
