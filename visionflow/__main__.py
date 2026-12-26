"""Launch the local workspace or inspect the reusable package."""
import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import uvicorn

from . import __version__
from .api import Settings, create_app
from .cache_cli import generate
from .execute import execute
from .fingerprint import digest
from .metrics import assess
from .models import RUNTIMES
from .pipeline import Config
from .sample import generate as generate_sample
from .store import Store
from .workspace import Missing


def main():
    # Footage, pictures and the ledger belong to the account that runs the service.
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="visionflow", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    tasks = parser.add_subparsers(dest="command", required=True)
    analyze = tasks.add_parser("analyze", help="run one analysis and export its artifacts")
    for arg in ("video", "config", "output"):
        analyze.add_argument(arg, type=Path)
    source = analyze.add_mutually_exclusive_group()
    source.add_argument("--cache", type=Path)
    source.add_argument("--weights", type=Path)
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
    serve.add_argument("--runtime", choices=RUNTIMES, default="auto",
                       help="auto uses the GPU when it works and falls back to the CPU")
    serve.add_argument("--input-size", type=int, default=640)
    serve.add_argument("--threshold", type=float, default=.1)
    serve.add_argument("--reid", type=Path, help="OSNet ONNX weights for keeping identities through occlusion")
    serve.add_argument("--search-model", type=Path, metavar="DIR",
                       help="CLIP ONNX folder, to search objects by description")
    serve.add_argument("--camera-host", action="append", default=[], metavar="HOST",
                       help="address live cameras may be read from; repeat for several")
    serve.add_argument("--alert-host", action="append", default=[], metavar="HOST",
                       help="address alert messages may be sent to; repeat for several")
    serve.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                       help="extra hostname browsers may use to reach this service")
    user = tasks.add_parser("user", help="create or update a sign-in; any user makes sign-in required")
    user.add_argument("name")
    user.add_argument("--role", choices=("admin", "viewer"), default="admin")
    user.add_argument("--remove", action="store_true", help="delete this sign-in and end its sessions")
    user.add_argument("--workspace", type=Path, default=Path("local/workspace"))
    console = tasks.add_parser("console", help="run the optional management console beside the service")
    console.add_argument("--service", default="http://127.0.0.1:8000", help="address of the running service")
    console.add_argument("--port", type=int, choices=range(1, 65536), default=8100, metavar="PORT")
    console.add_argument("--listen", default="127.0.0.1")
    console.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                         help="extra hostname browsers may use to reach the console")
    args = parser.parse_args()
    if args.command == "user":
        store = Store(args.workspace)
        store.prepare()
        if args.remove:
            try:
                store.delete_user(args.name)
            except Missing as exc:
                parser.error(str(exc))
            print(f"Removed {args.name}." + ("" if store.has_users() else " Sign-in is no longer required."))
            return
        # Piped input supports provisioning; a terminal never echoes the password.
        password = getpass("Password: ") if sys.stdin.isatty() else sys.stdin.readline().rstrip("\n")
        try:
            store.set_user(args.name, password, args.role)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Saved {args.role} {args.name}. Sign-in is now required.")
        return
    if args.command == "console":
        from .console import create_console, sign_in_required
        if args.listen != "127.0.0.1" and not sign_in_required(args.service):
            parser.error("create a sign-in with 'visionflow user NAME' before listening beyond this machine")
        hosts = ("127.0.0.1", "localhost", "[::1]", *args.allow_host)
        uvicorn.run(create_console(args.service, hosts), host=args.listen, port=args.port)
        return
    if args.command == "analyze":
        if args.output.exists():
            parser.error("analysis destination already exists")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        config = Config.model_validate_json(args.config.read_text())
        data = config.model_dump(mode="json")
        data["classes"] = sorted(config.classes)
        inputs = {"video": args.video, "cache": args.cache, "weights": args.weights}
        hashes = {kind: digest(path) if path is not None else None for kind, path in inputs.items()}
        with TemporaryDirectory(prefix="visionflow-", dir=args.output.parent) as directory:
            stage = Path(directory) / "result"
            stage.mkdir()
            execute({"job_id": uuid4().hex, "output": str(stage), "config": data,
                     "max_frames": 216_000, "inputs": hashes, **inputs})
            stage.rename(args.output)
        print(args.output / "manifest.json")
        return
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
    if args.listen != "127.0.0.1":
        store = Store(args.workspace)
        store.prepare()
        if not store.has_users():
            parser.error("create a sign-in with 'visionflow user NAME' before listening beyond this machine")
    settings = Settings(args.workspace, args.weights.resolve() if args.weights else None,
                        args.max_upload_mib*1024**2, args.max_active, args.max_frames, args.timeout,
                        allowed_hosts=("127.0.0.1", "localhost", "[::1]", *args.allow_host),
                        camera_hosts=tuple(args.camera_host), alert_hosts=tuple(args.alert_host), runtime=args.runtime,
                        input_size=args.input_size, threshold=args.threshold,
                        reid=args.reid.resolve() if args.reid else None,
                        search_model=args.search_model.resolve() if args.search_model else None)
    uvicorn.run(create_app(settings), host=args.listen, port=args.port)


if __name__ == "__main__":
    main()
