"""Score search by description, following qualification/text-search-frozen.json.

``gallery`` writes one picture per labelled vehicle and contact sheets for
labelling colours. ``score`` ranks the gallery for every frozen query.
"""
import argparse
import configparser
import json
from pathlib import Path

import cv2
import numpy as np

from tools.check_rules import inside
from visionflow.objects import ObjectLog
from visionflow.textsearch import TextSearch

TYPES = {0: "bus", 1: "car", 2: "electric_transport", 3: "motorcycle", 4: "trailer", 5: "truck", 6: "van"}


def gallery(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    cropper = ObjectLog(output, 1, 1, (), None)
    for sequence in sorted((root / "data").iterdir()):
        info = configparser.ConfigParser()
        info.read(sequence / "seqinfo.ini")
        images = sorted((sequence / "img").glob("*.jpg"))
        mask = cv2.imread(str(sequence / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
        best = {}
        for line in (sequence / "gt" / "gt.txt").read_text().splitlines():
            frame, ident, x, y, w, h, _, category = (int(float(v)) for v in line.split(",")[:8])
            if h >= 40 and inside(mask, x, y, w, h) and w*h > best.get(ident, (0,))[0]:
                best[ident] = w*h, frame, (x, y, x+w, y+h), category
        for ident, (_, frame, box, category) in sorted(best.items()):
            key = f"{sequence.name[:6]}-{ident:03d}"
            record = {"id": key, "best": 0.0, "thumb": False}
            cropper._picture(record, box, 1.0, cv2.imread(str(images[frame-1])))
            if record["thumb"]:
                rows.append({"id": key, "type": TYPES[category]})
    (output / "gallery.json").write_text(json.dumps(rows, indent=1))
    for page in range(0, len(rows), 40):
        tiles = []
        for number, row in enumerate(rows[page:page+40], page):
            picture = cv2.imread(str(output / f"{row['id']}.jpg"))
            scale = 160/max(picture.shape[:2])
            picture = cv2.resize(picture, None, fx=scale, fy=scale)
            tile = np.zeros((180, 170, 3), np.uint8)
            tile[20:20+picture.shape[0], 5:5+picture.shape[1]] = picture
            cv2.putText(tile, str(number), (5, 15), 0, .5, (0, 255, 255), 1)
            tiles.append(tile)
        tiles += [np.zeros((180, 170, 3), np.uint8)]*(-len(tiles) % 8)
        cv2.imwrite(str(output / f"sheet-{page//40}.png"),
                    np.vstack([np.hstack(tiles[i:i+8]) for i in range(0, len(tiles), 8)]))
    print(len(rows), "pictures")


def score(output: Path, model: Path, labels: Path):
    frozen = json.loads(Path("qualification/text-search-frozen.json").read_text())
    rows = json.loads((output / "gallery.json").read_text())
    colours = json.loads(labels.read_text())
    if sorted(colours) != sorted(row["id"] for row in rows):
        raise ValueError("every picture needs exactly one colour label")
    search = TextSearch(model)
    vectors = np.concatenate([search.images([cv2.imread(str(output / f"{r['id']}.jpg")) for r in rows[i:i+32]])
                              for i in range(0, len(rows), 32)])
    report = {"pictures": len(rows), "queries": {}}
    for query, wanted in frozen["queries"].items():
        relevant = np.array([row["type"] == wanted["type"] and
                             ("colour" not in wanted or colours[row["id"]] == wanted["colour"]) for row in rows])
        order = np.argsort(-(vectors @ search.query(query)), kind="stable")
        hits, total = relevant[order], int(relevant.sum())
        result = {"relevant": total, "random": round(total/len(rows), 3)}
        if total:
            result |= {f"precision_at_{k}": round(float(hits[:k].sum())/min(k, total), 3) for k in (5, 10)}
            result["average_precision"] = round(float(
                (np.cumsum(hits)/np.arange(1, len(hits)+1))[hits].mean()), 3)
        report["queries"][query] = result
        print(f"{query:14s} {result}")
    (output / "report.json").write_text(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("gallery")
    build.add_argument("svmot", type=Path)
    build.add_argument("output", type=Path)
    rate = actions.add_parser("score")
    rate.add_argument("output", type=Path)
    rate.add_argument("model", type=Path)
    rate.add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.action == "gallery":
        gallery(args.svmot, args.output)
    else:
        score(args.output, args.model, args.labels)


if __name__ == "__main__":
    main()
