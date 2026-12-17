"""Validate a rights ledger or score one frozen qualification split."""
import argparse
import json
from pathlib import Path

from visionflow.qualification import disposition, evaluate, read_rows, validate_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", choices=["development","validation","test"], default="validation")
    parser.add_argument("--protocol", type=Path, default=Path("qualification/protocol.json"))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    corpus = json.loads(args.manifest.read_text())
    counts = validate_corpus(corpus, args.root)
    if args.labels is None and args.predictions is None:
        print(json.dumps(counts))
        return
    if args.labels is None or args.predictions is None or args.root is None:
        parser.error("scoring requires --root, --labels and --predictions")
    rows = [row for row in corpus["clips"] if row["split"] == args.split and row.get("admitted")]
    keys = {row["clip"] for row in rows}
    labels = read_rows(args.labels, "time", keys)
    # Require the concatenated submission to agree with locked clip labels.
    frozen = [event for row in rows for event in read_rows(args.root / row["labels_file"], "time", {row["clip"]})]
    if sorted(labels) != sorted(frozen):
        parser.error("label input differs from the frozen manifest")
    protocol = json.loads(args.protocol.read_text())
    predictions = read_rows(args.predictions, protocol["event_time"], keys)
    if not rows:
        print(json.dumps({"disposition":{"status":"insufficient_evidence",
                                         "reason":"no admitted clips in requested split"}}))
        return
    scores = evaluate(rows, labels, predictions, protocol["event_tolerance_s"])
    scores["disposition"] = disposition(protocol, corpus, rows, labels, scores, args.split)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
