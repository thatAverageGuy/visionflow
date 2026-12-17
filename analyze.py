"""Run configured video analysis and produce annotated MP4 and JSONL."""
import argparse
from pathlib import Path

from visionflow.pipeline import Config, process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("video", "config", "output"):
        parser.add_argument(arg, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weights", type=Path)
    group.add_argument("--cache", type=Path)
    args = parser.parse_args()
    config = Config.model_validate_json(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    video_output = args.output / "annotated.mp4"
    event_output = args.output / "events.jsonl"
    if args.video.resolve() in {p.resolve() for p in (video_output, event_output)}:
        parser.error("input and output paths must differ")
    if video_output.exists() or event_output.exists():
        parser.error("output already exists; choose a fresh output directory")
    with event_output.open("x") as sink:
        result = process(args.video, config, cache=args.cache, weights=args.weights,
                         annotated=video_output, sink=sink)
    print(f"{len(result['events'])} crossings over {result['frames']} decoded frames")


if __name__ == "__main__":
    main()
