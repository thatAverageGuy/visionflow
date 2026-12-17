"""Fetch a seven-recording Sama development sample and measure labeled vehicle recall."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from time import perf_counter_ns
from urllib.parse import urlsplit
from urllib.request import urlopen

import cv2

from tools.pie_detector_recall import match_boxes
from visionflow.detection import YoloX
from visionflow.fingerprint import digest


REVISION = "5aad23e6089ca8a5a1ab0805cdb2aef272cca3df"
OFFSETS = (0, 4000, 8000, 12000, 16000, 20000, 24000)
CLASSES = {"Vehicles | Car": 2, "Vehicles | SUV": 2, "Vehicles | Truck": 7}


def download(item):
    row, path = item
    url = urlsplit(row["img"]["src"])
    if (url.scheme, url.hostname) != ("https", "datasets-server.huggingface.co") or REVISION not in url.path:
        raise ValueError("unexpected image source or dataset revision")
    if not path.exists():
        with urlopen(url.geturl(), timeout=20) as response:
            payload = response.read(2_000_001)
        if len(payload) > 2_000_000:
            raise ValueError("image exceeds byte budget")
        path.write_bytes(payload)
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--tiny", type=Path)
    args = parser.parse_args()
    if bool(args.original) != bool(args.tiny):
        parser.error("provide both detector weights or neither")
    rows = []
    for offset in OFFSETS:
        source = json.loads((args.root / f"rows-{offset}.json").read_text())
        batch = source["rows"][:6]
        if [item["row_idx"] for item in batch] != list(range(offset, offset+6)):
            raise ValueError("unexpected dataset row indices")
        rows.extend(item["row"] for item in batch)
    names = [row["fname"] for row in rows]
    if len(set(names)) != 42 or any(not re.fullmatch(r"\d+-\d+\.jpg", name) for name in names):
        raise ValueError("unexpected image names or duplicate images")
    groups = Counter(name.split("-")[0] for name in names)
    if sorted(groups.values()) != [6]*7:
        raise ValueError("sample must include six frames from each of seven source recordings")

    items = list(zip(rows, (args.root / name for name in names), strict=True))
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(download, items))
    detectors = {}
    if args.original:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        detectors = {"original": YoloX(args.original,.25),
                     "tiny": YoloX(args.tiny,.25,runtime="ort",input_size=416)}
    results = []
    for (row, path), image_hash in zip(items, hashes, strict=True):
        labels = defaultdict(list)
        for label in row["label"]["labels"]:
            category = CLASSES.get(label["category"])
            if category is not None and label["box2d"]:
                box = label["box2d"]
                labels[category].append([box[key] for key in ("x1","y1","x2","y2")])
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (480,848):
            raise ValueError(f"unexpected image dimensions for {path.name}")
        result = dict(frame=path.name, sha256=image_hash, conditions=row["label"]["attributes"],
                      labeled=sum(map(len,labels.values())), detectors={})
        for name, model in detectors.items():
            start = perf_counter_ns()
            boxes = model.detect(image)
            elapsed = (perf_counter_ns()-start)/1e6
            matches = sum(len(match_boxes(
                expected, [(b.x,b.y,b.x+b.width,b.y+b.height) for b in boxes if b.category == category],
            )) for category, expected in labels.items())
            result["detectors"][name] = dict(matched=matches, detector_ms=elapsed)
        results.append(result)
    print(json.dumps(dict(revision=REVISION, scope="development labeled-box recall", groups=groups, frames=results),
                     indent=2))


if __name__ == "__main__":
    main()
