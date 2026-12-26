# VisionFlow Workspace

VisionFlow processes recorded video locally, stores repeatable run records,
and puts detections, crossing events, and reviewer decisions in one workflow.
It runs one recorded job at a time. Live cameras, alerts, sign-in and the
optional console are described in the [platform guide](PLATFORM.md).
Each job can have its own source camera, gate geometry, effective frame rate,
class selection, tracking method, and starting occupancy.

## Run the workspace

Python 3.13, FFmpeg with `libx264`, and FFprobe are required. The Linux
OpenCV wheel also needs the local OpenGL and GLib runtime libraries.

```sh
uv venv .venv
uv pip sync requirements.txt
uv pip install --no-deps -e .
.venv/bin/visionflow serve --workspace local/workspace
```

Open http://127.0.0.1:8000. Load the synthetic sample or upload a recording.
Draw a gate on the preview or enter source pixel coordinates. Gate direction
runs from its start to its end. Queue a run, use the video timeline to review
its events, and export the video, JSONL, CSV, manifest, timing trace, or
review snapshot. Compare completed runs that share the source and gate
configuration. Compare counts and processing cost, then use independent
annotations to evaluate accuracy.

OpenCV DNN uses a local OpenCV Zoo YOLOX artifact when passed
`serve --weights path/to/model.onnx`. SORT and ByteTrack can also replay a
source-bound detection cache. Grouped vehicle association is an opt-in
policy for aggregate car, bus, and truck counts. Background motion is
available directly from a recording.

```sh
.venv/bin/visionflow schema
.venv/bin/visionflow cache recording.mp4 model.onnx detections.jsonl
.venv/bin/visionflow analyze recording.mp4 camera.json local/headless-run --cache detections.jsonl
.venv/bin/visionflow assess independent-labels.jsonl events.jsonl --tolerance 0.6
```

Each independent label is a JSON object with `line`, `direction` and
`time` in seconds. Directions are `negative_to_positive` and
`positive_to_negative`. The assessment prints source hashes and one-to-one
matching metrics by gate and direction. Use `--time-field crossing_time`
for interpolated crossing times. Evaluate those as a separately specified
policy. A review decision applies to an existing event and remains distinct
from a manually annotated missing crossing.

For an isolated container, publish only on host loopback:

```sh
docker build -t visionflow-workspace:local .
docker volume create visionflow-data
docker run --rm -it -v visionflow-data:/data visionflow-workspace:local \
    user owner --workspace /data
docker run --rm -p 127.0.0.1:8000:8000 \
    -v visionflow-data:/data visionflow-workspace:local
```

The first run creates a sign-in. The service refuses to listen beyond its own
machine, which includes the container boundary, until one exists. To add
options, repeat the default command after the image name, for example
`serve --listen 0.0.0.0 --workspace /data --weights /models/model.onnx`, with
the weights mounted read-only. The container runs as UID 10001. There is no
TLS, so keep it on a trusted network or behind a TLS proxy.

## Architecture

```mermaid
flowchart LR
    Browser["Operator workspace"] --> API["Versioned FastAPI endpoints"]
    Client["Integration client"] --> API
    API --> Store["SQLite job, event and review ledger"]
    API --> Files["Content-hashed source and cache files"]
    Store --> Worker["Single bounded worker"]
    Worker --> Engine["Isolated decoder / detector / tracker / counter"]
    Files --> Engine
    Engine --> Staging["Unpublished artifacts and profile"]
    Staging --> Publish["Run directory publication and event index"]
    Publish --> Store
    Publish --> Browser
```

- The packaged `visionflow.pipeline.process` accepts a typed configuration,
  an optional `BoxDetector` adapter, and event/profiling sinks. The worker
  streams output per frame and uses a bounded timing reservoir for profile
  percentiles. Decode, detection or replay, tracking, and counting have
  separate timing columns. `core_fps` excludes encoding and persistence.
- Inputs are content hashed. JSONL box caches stream with one head record
  and one line per frame. The reader validates box geometry, confidence,
  source hash and timestamps. A capped adapter supports earlier JSON caches.
- The SQLite queue uses a transaction for admission and claim. Optional
  request IDs make job submissions idempotent. Queued cancellation is
  immediate. Running cancellation terminates the isolated process group.
  A retry creates a new run with a parent identifier. On restart queued
  work resumes and interrupted work becomes visible as failed or canceled.
- Successful runs expose an atomically renamed output directory and a
  transactionally indexed event list. The API serves artifacts only after
  the success transaction commits. Browser playback uses the annotated
  video's constant output FPS. Event timestamps retain original decode
  time and interpolated crossing time.
- Review decisions append a revision to the SQLite ledger. Updates with a
  stale revision receive HTTP 409. Raw events and artifact hashes remain
  immutable. The review export represents the latest decision for each
  reviewed event, with audit history available through the API.
- Run comparison requires matching video assets and gate definitions. It
  reports event count and throughput differences. Accuracy requires
  independently labeled truth.

## API

`GET /openapi.json` describes the HTTP schema. The browser uses the same
versioned API available to integrations.

| Operation | Endpoint |
| --- | --- |
| Upload video or cache bytes | `POST /api/v1/assets/{video\|cache}` with percent-encoded `X-Filename` |
| Queue a run | `POST /api/v1/jobs` |
| Read state, cancel, retry | `GET /api/v1/jobs/{id}`, `POST …/cancel`, `POST …/retry` |
| Read events and artifacts | `GET …/events?after=-1&limit=100`, `GET …/artifacts/{name}` |
| Record a review | `PUT …/events/{sequence}/review` with the current revision |
| Download reviewed decisions | `GET …/reviews.jsonl` |
| Compare runs | `GET /api/v1/compare?baseline=…&candidate=…` |

API pages use stable cursors. The workspace caps pending jobs, uploads,
decoded pixels, frames, event count, worker wall time, and observation volume
per cached frame. Settings expose job, upload, frame and timeout limits.
The CPU detector requests a single OpenCV thread. On the development laptop,
run guarded sustained workloads and use efficiency-core affinity.

## Reproduce the evidence

```sh
taskset -c 8 .venv/bin/python -m pytest -q
node --check visionflow/web/app.js
.venv/bin/python tools/browser_smoke.py http://127.0.0.1:8000 local/browser-evidence
```

The browser check uses an isolated headless Chromium profile and walks gate
preview, queue, encoded playback, review, and a narrow viewport. Use the
commands in [VEHICLE_QUALITY.md](VEHICLE_QUALITY.md) to prepare the licensed
vehicle fixtures for the paired product check:

```sh
.venv/bin/python guard.py --seconds 45 .venv/bin/python -m tools.paired_workspace_run \
    local/quality-assets/cobble.avi local/quality-assets/cobble.json \
    local/paired-workspace local/paired-results.json
```

## Operations and limits

The workspace holds original uploads and intermediate metadata on local
disk. Back it up as a unit with the service stopped, including the SQLite
database and its sidecars, asset files, and run folders. Use file
permissions to control access. Failed jobs never expose staged artifacts
through the API. An abrupt host loss can leave an unpublished staging or
run directory, which remains private to the workspace. Storage retention
is operator managed.

The detector model and chosen gate setup determine real-world accuracy.
Box-detector sampling is opt-in and can miss rapid crossings despite faster
processing. Lost identity, camera motion, occlusion, atypical object classes,
and variable timestamps can reduce reliability. Relative occupancy assumes
complete gate coverage and a known initial count. Use VFR source time for
evaluation and event exports, and encoded frame position for video seeking.
The recorded worker handles one job at a time. For live cameras and sign-in see
the [platform guide](PLATFORM.md).
