# VisionFlow

VisionFlow is a self-hosted video analytics platform for fixed cameras. It
counts people and vehicles, raises alerts, keeps a video clip as evidence for
each one, lets you search what each camera saw, and measures its own accuracy
on each camera.

[![Boxes, ids and a running count drawn over a riverside road, then an old town street](docs/media/visionflow-demo.webp)](docs/media/visionflow-demo.mp4)

[Watch the 70 second demo](docs/media/visionflow-demo.mp4) (no sound). It shows
real output, including a scene it gets wrong.
[How it was made, and footage credits](docs/media/README.md).

## Try it

With Docker, Compose and curl:

```sh
./demo.sh
```

It serves a public traffic clip as a live camera and prints the console address
and password. `./demo.sh --verify` scores the count against the clip's labels.

## Where it stands

- Two live 720p cameras at 25 FPS on an RTX 4050 laptop, all frames processed.
- Accuracy is mixed: one of two unseen vehicle clips passed, some alert rules
  fail, and motorcycles waiting on a line are counted twice.
- Tested with simulated cameras only. Never run on a physical camera or a
  customer site, and not measured over long periods.

## Documentation

- [All documentation](docs/README.md)
- [Platform guide](PLATFORM.md)
- [Measured results](qualification/PLATFORM-EVAL.md), including what failed
- [Case study](CASE_STUDY.md)
- [Third-party material and licences](THIRD_PARTY.md)

## Development

```sh
uv venv .venv
uv pip sync requirements.txt
uv pip install --no-deps -e .
.venv/bin/python -m pytest -q
```

`requirements-product.txt` adds what the detector runtime and search by
description need.

The sections below describe the earlier recorded-video experiments.

## Engineering fixtures

CPU-only directional crossing experiments for recorded video. The synthetic
suite generates four 160×100 MJPG clips with independently declared event
labels and emits frame-by-frame timing, events, clip hashes, and scores.

```sh
uv venv .venv
uv pip sync requirements.txt
taskset -c 8 .venv/bin/python -m pytest -q
taskset -c 8 .venv/bin/python evaluate.py local/synthetic-v1
```

CPU 8 was verified as an efficiency core on the development laptop. Select a
suitable core on other hosts. Use the host safety guard for sustained runs.
The code and clips are generated locally. See [DESIGN.md](DESIGN.md) for data
provenance, failure modes, and the real-video evaluation protocol.

Run the small profiling suite under the laptop guard and replay the generated
baseline clip through the JSON Lines entry point.

```sh
.venv/bin/python guard.py .venv/bin/python evaluate.py local/synthetic-v1
taskset -c 8 .venv/bin/python cli.py local/synthetic-v1/opposite.avi --camera demo --line 80 10 80 90
```

Pass `--mot-detections path/to/det.txt` to replay cached MOT-format detections.
The parser accepts normalized scores in [0, 1] and converts the one-based
frame and pixel coordinates to the native zero-based convention.

## Full recorded-video workflow

Python 3.13, FFmpeg, and a local CPU environment. The CPU guard is for the
development laptop. Set a suitable host guard before sustained inference
elsewhere. The first comparison uses one detection cache per clip for both
box trackers. See [DATA.md](DATA.md) for data rights and split.

```sh
uv venv .venv
uv pip sync requirements.txt
.venv/bin/python -m pytest -q
taskset -c 8 sh fetch_assets.sh
for clip in delivery people street; do
    .venv/bin/python guard.py --seconds 120 .venv/bin/python generate_cache.py \
        "local/assets/$clip.avi" local/assets/yolox-int8.onnx "local/assets/$clip.json" \
        > "local/assets/$clip-guard.jsonl"
done
.venv/bin/python guard.py .venv/bin/python score_real.py local/assets local/dev.json --split development
.venv/bin/python guard.py .venv/bin/python score_real.py local/assets local/holdout.json --split holdout
```

`analyze.py` validates a JSON configuration and accepts a recorded file with
`motion`, `sort`, or `bytetrack`. The latter two require `--weights` for
live CPU inference or `--cache` for exact replay. The cache is tied to the
source video's SHA-256 and per-frame timestamps. The JSONL event contains
a COCO class ID when using the detector. A motion event uses category `-1`.
An initial occupancy and an entry direction for every gate enable a relative
estimate. Timestamp discontinuities and negative balances invalidate it.

## Local demo

```sh
.venv/bin/python evaluate.py local/demo-fixtures
.venv/bin/python analyze.py local/demo-fixtures/opposite.avi demo-config.json local/demo-export
mkdir -p local/demo
cp local/demo-export/events.jsonl local/demo/
ffmpeg -v error -threads 1 -i local/demo-export/annotated.mp4 -c:v libx264 \
    -threads 1 -pix_fmt yuv420p -movflags +faststart local/demo/annotated.mp4
.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --ws-max-size 4096 --ws-max-queue 4
```

Open http://127.0.0.1:8000. The demo plays a prerecorded annotated artifact.
The WebSocket independently replays event records and resumes after the last
acknowledged sequence via `/stream?after=N`. Each connection keeps at most
one outbound record in flight. Canceling a connection stops its sender; the
UI retains at most 250 rows. The run files should remain immutable while served.

```sh
docker build -f Dockerfile.demo -t visionflow-local .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/local/demo:/data:ro" visionflow-local
```

The [private case study](CASE_STUDY.md) records held-out results and the
accuracy gate. Optional configuration controls `confirm_crossing` and
`suppress_cross_class_vehicles` default to their frozen settings. Evaluate
the post-holdout ablations with `score_real.py --variant dwell`, `vehicle-nms`,
or `combined` and the normal positional arguments.

The [vehicle-quality study](VEHICLE_QUALITY.md) describes the opt-in
`group_enclosed_vehicles` policy, estimated `crossing_time`, and fresh
camera comparison. Existing confirmation timestamps remain available as
`time` and `frame`.
