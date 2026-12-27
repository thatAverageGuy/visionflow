# VisionFlow

[![CI](https://github.com/thatAverageGuy/visionflow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/thatAverageGuy/visionflow/actions/workflows/ci.yml)

**Self-hosted computer vision for fixed-camera analytics.**

Turn video into directional people and vehicle counts, configurable alerts,
searchable event history and reviewable video evidence — on infrastructure you
control. VisionFlow combines a real-time analytics service with an operator
console and a recorded-video evaluation workspace.

[![VisionFlow real detection, tracking and counting demo](docs/media/visionflow-demo.webp)](docs/media/visionflow-demo.mp4)

[**Watch the 70-second demo**](docs/media/visionflow-demo.mp4) ·
[Try it locally](#quick-start) ·
[Measured performance](#measured-performance) ·
[Pilot evaluation](docs/PILOT.md) ·
[Technical documentation](docs/README.md)

The demo shows real engine output and the actual console, including mistakes.
[Footage credits and reproduction](docs/media/README.md).

## What you can build with VisionFlow

| Use case | Capabilities |
| --- | --- |
| Entrance and footfall analytics | Directional people counts, entry/exit gates, hour-by-hour trends |
| Traffic and premises monitoring | Vehicle counts by class and direction, configurable zones, traffic history |
| Operational review | Find recorded events by camera, class, area and time; inspect associated evidence clips |
| Site-specific event monitoring | Configure dwell, zone and crossing rules; deliver alerts to webhook or MQTT destinations |
| Camera qualification | Collect and independently label a sample, measure missed and extra crossings, inspect errors |

These are candidate workflows, not validated customer deployments. Rule accuracy,
counts and effective coverage must be measured for each site.

## Platform capabilities

- **Live and recorded analytics:** RTSP camera ingestion and offline video use the same detection, tracking and event engine. CPU inference and ONNX Runtime GPU inference are supported.
- **Configurable monitoring:** draw directional lines and areas, select object classes and set rule schedules and cooldowns. Five rule types are implemented; three unqualified types start paused.
- **Evidence and search:** durable event records, evidence clips, object thumbnails, structured search and optional CLIP-based text-to-image retrieval.
- **Operator console:** camera setup, annotated live snapshots, trends, heatmaps, alerts and accuracy review. The console uses the service API and is optional.
- **Operational controls:** isolated camera processes, restart supervision, local retention, administrator/viewer roles and signed webhook delivery with retries.
- **Evaluation workspace:** compare recorded runs, export annotated video, CSV, JSONL, manifests and timing traces; measure accuracy against independent labels.

## Quick start

The Docker demo runs on a CPU without a physical camera or GPU.

**Requirements:** Linux shell (tested on Ubuntu), Docker with Compose v2, curl
and internet access for the initial image, footage and model downloads.

```sh
git clone https://github.com/thatAverageGuy/visionflow.git
cd visionflow
./demo.sh
```

Open the console URL printed by the script (default
`http://127.0.0.1:8100`) and use the generated admin password. A looped
traffic recording is presented as an RTSP camera at 10 FPS.

```sh
./demo.sh --verify  # evaluate counts against labels
./demo.sh --search  # enable optional semantic search (additional download)
./demo.sh --stop    # stop containers and delete demo volume
```

The demo binds published ports to localhost. See the
[platform guide](PLATFORM.md) for RTSP configuration, authentication,
GPU inference and retention. **Do not expose the demo directly to the internet.**
See [third-party material](THIRD_PARTY.md) for dataset and model usage caveats.

## Measured performance

Results from the 26 December 2026 release evaluation on an RTX 4050 laptop.
The speed runs used simulated RTSP streams, YOLOX 640 and ONNX Runtime CUDA.

| Metric | Observed result |
| --- | --- |
| Live throughput | 2 × 720p streams at 25 FPS each |
| Frames processed | 100% in all three final runs |
| p95 event commit latency | 106–124 ms |
| Saved events lost | 0 in those runs |
| CPU demo counting | 19/23 labelled crossings found; 19/20 reported counts correct |

These are short, controlled runs, not an end-to-end alert latency or capacity
guarantee. Earlier trials on a busier host and before the persistence fix failed.
The primary vehicle detector met the frozen accuracy target on one of two
unseen clips; the secondary Tiny model met it on both. Two of five alert types
passed the mixed-footage evaluation. Motorcycle identity switches, dense-scene
occupancy underestimation and false alerts remain open limitations.

[Full benchmark report, including failures and protocols](qualification/PLATFORM-EVAL.md) ·
[Engineering case study](CASE_STUDY.md)

## Architecture

```mermaid
flowchart LR
    A[RTSP cameras] --> B[Supervised camera processes]
    V[Recorded video] --> E[Detection / tracking / events]
    B --> E
    E --> D[(SQLite event ledger)]
    E --> C[Evidence clips]
    D --> API[FastAPI service]
    C --> API
    API --> UI[Operator console]
    API --> H[Webhook / MQTT]
```

Video and records remain on the host by default; integrations can send event
information to configured destinations. Read the [platform architecture](PLATFORM.md)
and [recorded workspace architecture](WORKSPACE.md).

## Pilot evaluation and project status

VisionFlow is a working public engineering showcase and a candidate for
controlled, non-safety-critical pilots. Physical cameras, customer-site
accuracy, long-duration operation and larger fleets have not yet been
qualified. No facial recognition, number-plate recognition or cross-camera
identity tracking is offered.

- [Pilot scope and acceptance checklist](docs/PILOT.md)
- [0.2.0 preview release notes](docs/RELEASE_NOTES.md)
- [Public feedback and reproducible issues](https://github.com/thatAverageGuy/visionflow/issues)
- [Maintainer profile](https://github.com/thatAverageGuy) for project enquiries

## Developer resources

| Resource | Start here |
| --- | --- |
| Live service, console and deployment | [Platform guide](PLATFORM.md) |
| Recorded-video workflow and API | [Workspace guide](WORKSPACE.md) |
| Architecture and early experiments | [Design](DESIGN.md), [reproduction commands](docs/recorded-video-experiments.md) |
| Evaluation and data provenance | [Qualification](qualification/PLATFORM-EVAL.md), [data](DATA.md) |
| All docs and historical reports | [Documentation index](docs/README.md) |

Python 3.13, uv and FFmpeg:

```sh
uv venv .venv
uv pip sync requirements.txt
uv pip install --no-deps -e .
.venv/bin/python -m pytest -q
```

`requirements-product.txt` adds runtime and semantic-search dependencies.
See [security and responsible reporting](SECURITY.md) before shared deployment.

## Licensing

The VisionFlow source is publicly visible for evaluation; rights are reserved
under the [project notice](LICENSE). Commercial licensing enquiries can be
directed to the [maintainer](https://github.com/thatAverageGuy). Third-party
materials retain their respective terms in [THIRD_PARTY.md](THIRD_PARTY.md).
