"""Isolated subprocess entry point for one recorded-video job."""
from collections import Counter
import csv
from contextlib import nullcontext
import json
from pathlib import Path
import random
import resource
import signal
from statistics import median
import sys
from time import monotonic

import cv2

from . import __version__
from .accuracy import SetupMonitor
from .detection import RoiDetector, YoloX
from .encoder import H264Encoder
from .video import probe
from .fingerprint import digest
from .models import build_detector, build_relinker, read_profile
from .nanodet import NanoDet
from .pipeline import Config, process
from .process import exit_with_parent
from .workspace import ARTIFACTS, encode


def write_atomic(path: Path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(encode(record)+"\n")
    temporary.replace(path)


def stage_report(path):
    """Exact totals and a reproducible, bounded reservoir for percentiles."""
    rng = random.Random(341)
    times, sample = [0] * 4, []
    count = 0
    with path.open() as source:
        for count, row in enumerate(source, 1):
            timing = json.loads(row)
            for i, value in enumerate(timing):
                times[i] += value
            if len(sample) < 2048:
                sample.append(timing)
            else:
                index = rng.randrange(count)
                if index < len(sample):
                    sample[index] = timing
    stages = {}
    for name, values, total in zip(
        ("decode", "detect", "track", "count"), zip(*sample, strict=True), times, strict=True
    ):
        ordered = sorted(values)
        stages[name] = {"mean_ms": total/count/1e6, "p50_ms": median(ordered)/1e6,
                        "p95_ms": ordered[(95*len(ordered)+99)//100-1]/1e6}
    return {"stage_latency": stages, "profile_sample_frames": len(sample),
            "core_fps": count*1e9/sum(times)}


def csv_cell(value):
    # Spreadsheet formula prefixes can be embedded in camera or gate names.
    return "'"+value if isinstance(value, str) and value.lstrip().startswith(
        ("=", "+", "-", "@")) else value


def summarize_events(directory):
    counts = Counter()
    fields = ("camera", "epoch", "track", "line", "direction", "frame", "time",
              "crossing_time", "confidence", "category", "occupancy")
    with (directory / "events.jsonl").open() as source, (directory / "events.csv").open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(fields)
        for line in source:
            event = json.loads(line)
            counts[event["line"], event["direction"], event["category"]] += 1
            writer.writerow([csv_cell(event[field]) for field in fields])
    return [dict(gate=gate, direction=direction, category=category, count=count)
            for (gate, direction, category), count in sorted(counts.items())]


def execute(request):
    directory = Path(request["output"])
    config = Config.model_validate(request["config"])
    progress_path = directory / "progress.json"
    last_report = -1.0
    start = monotonic()

    def progress(frames, timestamp, events):
        nonlocal last_report
        now = monotonic()
        if events > 250_000:
            raise ValueError("video exceeded the event limit")
        if frames > request["max_frames"]:
            raise ValueError("video exceeded the configured frame limit")
        if now-last_report >= .2:
            write_atomic(progress_path, dict(phase="analyzing", frames=frames,
                                             source_time=timestamp, events=events))
            last_report = now

    video = Path(request["video"])
    cache = Path(request["cache"]) if request["cache"] else None
    weights = Path(request["weights"]) if request["weights"] else None
    for kind, path in (("video", video), ("cache", cache), ("weights", weights)):
        if path is not None and digest(path) != request["inputs"][kind]:
            raise ValueError(f"{kind} fingerprint changed after submission")
    inputs_verified = monotonic()
    backend = request.get("benchmark_backend")
    detector = None
    decoder_scale = None
    if backend is not None and weights is not None:
        threshold = backend.get("threshold", .1)
        if not 0 < threshold < 1:
            raise ValueError("invalid model confidence threshold")
        if backend.get("model", "yolox") == "nanodet":
            detector = NanoDet(weights, threshold, runtime=backend["runtime"])
        elif backend.get("model", "yolox") == "yolox":
            prescaled = None
            if request.get("decoder_scale") == "detector":
                if request.get("encoder") != "none":
                    raise ValueError("decoder scaling requires headless execution")
                _, source_w, source_h, _ = probe(video)
                prescaled = (source_w, source_h)
            detector = YoloX(weights, threshold, runtime=backend["runtime"],
                             input_size=backend.get("input_size", 640), prescaled_from=prescaled)
            if prescaled is not None:
                decoder_scale = detector.scaled_size(*prescaled)
        else:
            raise ValueError("unsupported benchmark model")
        if "roi" in backend:
            if decoder_scale is not None:
                raise ValueError("decoder scaling cannot be combined with an ROI")
            detector = RoiDetector(detector, tuple(backend["roi"]))
    profile, runtime, relinker = request.get("profile"), None, None
    if profile is not None and detector is None and weights is not None:
        detector, runtime = build_detector(read_profile(profile | {"weights": str(weights)}))
    if config.relink:
        reid = (profile or {}).get("reid")
        relinker = build_relinker(config.fps, Path(reid) if reid else None)
    _, width, height, _ = probe(video)
    monitor = SetupMonitor(config, width, height, input_size=(profile or {}).get("input_size", 640))
    model_loaded = monotonic()
    with (
        (directory / "profile_detail.jsonl").open("x") as detail,
        (directory / "zone_events.jsonl").open("x") as zones,
        (directory / "events.jsonl").open("x") as sink,
        (directory / "profile.jsonl").open("x") as timings,
        ((directory / "tracks.jsonl").open("x") if request.get("trajectories") else nullcontext()) as tracks,
        (nullcontext() if request.get("encoder") == "none" else
         H264Encoder(directory / "annotated.mp4", config.fps,
                     request.get("encoder", "libx264"))) as encoder,
    ):
        result = process(video, config, cache=cache, weights=weights if detector is None else None,
                         box_detector=detector, collect=False, detail_sink=detail, zone_sink=zones,
                         frame_sink=encoder, sink=sink, timing_sink=timings,
                         progress=progress, max_pixels=4096*2160,
                         decoder=request.get("decoder", "opencv"), decoder_scale=decoder_scale,
                         track_sink=tracks, relinker=relinker, observer=monitor.observe)
        processing_complete = monotonic()
        write_atomic(progress_path, dict(phase="finalizing", frames=result["frames"],
                                         events=result["events_count"]))
    output_closed = monotonic()
    result["setup_warnings"], result["runtime"] = monitor.warnings(), runtime
    summary = {key: value for key, value in result.items() if key not in {"stages_ns", "events"}}
    summary.update(stage_report(directory / "profile.jsonl"),
                   counts=summarize_events(directory), wall_seconds=monotonic()-start,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    files = {name: {"bytes": (directory / name).stat().st_size, "sha256": digest(directory / name)}
             for name in ARTIFACTS if name != "manifest.json"
             and not (name == "annotated.mp4" and request.get("encoder") == "none")
             and not (name == "tracks.jsonl" and not request.get("trajectories"))}
    summary["wall_seconds"] = monotonic()-start
    summary["lifecycle_seconds"] = dict(
        input_verification=inputs_verified-start, explicit_model_load=model_loaded-inputs_verified,
        analysis=processing_complete-model_loaded, close_and_mux=output_closed-processing_complete,
        summarize_and_hash=monotonic()-output_closed)
    write_atomic(directory / "manifest.json",
                 dict(schema="visionflow.run/v1", job_id=request["job_id"],
                      software={"visionflow": __version__, "opencv": cv2.__version__},
                      inputs=request["inputs"], config=request["config"], benchmark_backend=backend,
                      summary=summary, artifacts=files))


def main():
    # The child exits if its local supervisor disappears unexpectedly on Linux.
    def stop(_signal, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    expected_parent = int(sys.argv[2])
    if not exit_with_parent(expected_parent):
        return 2
    request = json.loads(Path(sys.argv[1]).read_text())
    try:
        execute(request)
    except (ValueError, KeyError, TypeError) as exc:
        # Type/format errors are useful in the operator UI; suppress host paths.
        name = type(exc).__name__
        message = str(exc).splitlines()[0] if str(exc) else name
        if "/" in message or "\\" in message or isinstance(exc, (KeyError, TypeError)):
            message = "Invalid source or detection cache format"
        write_atomic(Path(request["output"]) / "error.json", {"error": message[:200]})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
