"""Launch the local workspace or inspect the reusable package."""
import argparse
import json
from pathlib import Path

import uvicorn

from . import __version__
from .api import Settings, create_app
from .cache_cli import generate
from .fingerprint import digest
from .metrics import assess
from .pipeline import Config
from .sample import generate as generate_sample


def main():
    parser = argparse.ArgumentParser(prog="visionflow", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    tasks = parser.add_subparsers(dest="command", required=True)
    cache = tasks.add_parser("cache", help="generate a source-bound detection cache")
    for arg in ("video", "weights", "output"):
        cache.add_argument(arg, type=Path)
    sample = tasks.add_parser("sample", help="generate the deterministic starter clip")
    sample.add_argument("output", type=Path)
    tasks.add_parser("schema", help="print the analysis configuration JSON Schema")
    score = tasks.add_parser("assess", help="score run events against independent JSONL labels")
    score.add_argument("labels", type=Path)
    score.add_argument("predictions", type=Path)
    score.add_argument("--tolerance", type=float, required=True, help="matching tolerance in seconds")
    score.add_argument("--time-field", choices=("time", "crossing_time"), default="time")
    serve = tasks.add_parser("serve", help="launch the local operator workspace")
    serve.add_argument("--workspace", type=Path, default=Path("local/workspace"))
    serve.add_argument("--weights", type=Path, help="local OpenCV Zoo YOLOX ONNX model")
    serve.add_argument("--port", type=int, choices=range(1, 65536), default=8000, metavar="PORT")
    serve.add_argument("--listen", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1",
                       help="use 0.0.0.0 only in a loopback-published container")
    serve.add_argument("--max-upload-mib", type=int, default=1024)
    serve.add_argument("--max-active", type=int, default=16)
    serve.add_argument("--max-frames", type=int, default=216_000)
    serve.add_argument("--timeout", type=int, default=3600, help="seconds per job")
    args = parser.parse_args()
    if args.command == "cache":
        print(f"Cached {generate(args.video, args.weights, args.output)} frames")
        return
    if args.command == "sample":
        if args.output.exists():
            parser.error("sample destination already exists")
        generate_sample(args.output)
        return
    if args.command == "assess":
        result = assess(args.labels, args.predictions, args.tolerance, args.time_field)
        result["inputs"] = {"labels_sha256": digest(args.labels), "predictions_sha256": digest(args.predictions)}
        print(json.dumps(result, indent=2))
        return
    if args.command == "schema":
        print(json.dumps(Config.model_json_schema(), indent=2))
        return
    if min(args.max_upload_mib, args.max_active, args.max_frames, args.timeout) < 1:
        parser.error("resource limits must be positive")
    settings = Settings(args.workspace, args.weights.resolve() if args.weights else None,
                        args.max_upload_mib*1024**2, args.max_active, args.max_frames, args.timeout)
    uvicorn.run(create_app(settings), host=args.listen, port=args.port)


if __name__ == "__main__":
    main()
