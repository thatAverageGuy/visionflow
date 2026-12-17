"""Run a controlled headless matrix with raw traces and real H.264 output."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import monotonic

from visionflow.fingerprint import digest
from visionflow.workspace import encode


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_case(case, directory, repeat, prefix=()):
    output = directory / f"{repeat:02d}-{case['name']}"
    output.mkdir()
    source = Path(case["video"]).resolve()
    weights = Path(case["weights"]).resolve() if case.get("weights") else None
    cache = Path(case["cache"]).resolve() if case.get("cache") else None
    spec = {
        "output": str(output.resolve()), "job_id": output.name, "video": str(source),
        "weights": str(weights) if weights else None, "cache": str(cache) if cache else None,
        "inputs": {"video": digest(source), "weights": digest(weights) if weights else None,
                   "cache": digest(cache) if cache else None},
        "max_frames": case.get("max_frames", 120), "config": case["config"],
        "benchmark_backend": case.get("backend"), "decoder": case.get("decoder", "opencv"),
        "encoder": case.get("encoder", "libx264"), "decoder_scale": case.get("decoder_scale"),
        "trajectories": case.get("trajectories", False),
    }
    path = output / "request.json"
    path.write_text(encode(spec))
    started = monotonic()
    with (output / "worker.log").open("x") as log:
        result = subprocess.run([*prefix, sys.executable, "-m", "visionflow.execute", str(path), str(os.getpid())],
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    wall = monotonic()-started
    manifest = output / "manifest.json"
    row = {"case": case["name"], "repeat": repeat, "worker_seconds": wall,
           "output": output.name, "returncode": result.returncode,
           "status": "ok" if result.returncode == 0 and manifest.exists() else "failed"}
    if row["status"] == "ok":
        row["summary"] = json.loads(manifest.read_text())["summary"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    cases, repetitions = matrix["cases"], matrix["repetitions"]
    if not cases or repetitions < 1:
        parser.error("matrix must contain cases and positive repetitions")
    args.output.mkdir(parents=True)
    cuda = any(str((case.get("backend") or {}).get("runtime", "")).startswith("ort-cuda") for case in cases)
    environment = {
        "schema": "visionflow.cuda-benchmark/v1" if cuda else "visionflow.cpu-benchmark/v1",
        "platform": platform.platform(), "python": platform.python_version(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu": next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")), platform.processor()),
        "packages": {name: version(name) for name in
                     ("visionflow-workspace", "opencv-python", "onnxruntime", "onnxruntime-gpu",
                      "openvino", "numpy", "trackers")},
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "matrix_sha256": digest(args.matrix),
    }
    (args.output / "environment.json").write_text(encode(environment)+"\n")
    failed = False
    with (args.output / "runs.jsonl").open("x", buffering=1) as ledger:
        for repeat in range(repetitions):
            order = cases[repeat % len(cases):]+cases[:repeat % len(cases)]
            for case in order:
                row = run_case(case, args.output, repeat)
                ledger.write(encode(row)+"\n")
                print(case["name"], repeat, row["status"], flush=True)
                failed |= row["status"] != "ok"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
