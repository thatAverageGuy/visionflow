# VisionFlow production qualification

Updated 2026-12-26. The recorded-video workspace and the live platform
([PLATFORM.md](../PLATFORM.md)) are the operating surfaces. Current platform
measurements are in [PLATFORM-EVAL.md](PLATFORM-EVAL.md).
The experimental CPU and RTSP paths are available for evaluation. No deployment
profile has passed the full accuracy, performance and operational gates in
[protocol v1](PROTOCOL.md).

| Profile | Engineering target | Evidence and disposition |
| --- | --- | --- |
| Recorded | Preserve all decodable frames at native cadence. Publish reproducible artifacts and survive worker restart. | The workspace wheel and container previously passed recorded-job checks. New zone, event and fault tests passed. Native-cadence quality across independent cameras is open. |
| CPU edge | At least 10 effective FPS at 480p, with a 15 FPS stretch, p95 event delay at most 500 ms and RSS at most 1 GiB. | YOLOX Tiny achieved 4.74 FPS on the 480×270 Ottawa derivative. The faster NanoDet development point emitted four false events across three labels. No candidate passed both gates. |
| Live single camera | 25 FPS at 720p, at least 99% of source frames processed, receipt-to-commit p95 at most 300 ms, reconnect within 5 s. | With motion detection, all four targets passed on simulated 720p cameras on 2026-12-26. With the neural detector they are still open, because the graphics card was in use. |
| Concurrent live cameras | Two independent streams meeting the single-camera targets. Four-stream capacity probe after that. | Two motion-detection cameras passed: 100% of frames processed, 25 FPS, p95 commit under 95 ms, and no saved event lost after a kill. Longer runs and the neural detector remain open. |
| GPU | 30 FPS at 720p with independent accuracy verification. | Speed was measured on 2026-12-17 and 18: original model 46.6 FPS on one stream, Tiny 145–152 FPS over four ([GPU-PIPELINE.md](GPU-PIPELINE.md)). Independent accuracy verification is open. |

## Application requirements

Detector adaptation, stream ingest, timestamps, association, gate geometry,
event identity, persistence and operator review are shared. Site qualification
depends on object classes and camera placement. Road counting requires
disambiguation between adjacent or overlapping vehicle classes. Pedestrian
counting requires occlusion coverage and small-object recall. Occupancy
requires a trusted starting inventory and explicit handling of blind gaps.
Industrial counting needs site-specific labels, speed, strobe and trigger
validation. Dwell requires observed entry and exit with stable identity.
Software fixtures verify event semantics. Application accuracy needs site or
corpus ground truth.

## Architecture and decisions

- Recorded jobs preserve the current bounded workspace queue, worker isolation,
  immutable artifacts and SQLite job recovery. CPU detector runtimes share
  preprocessing and postprocessing for each model graph. ROI crops remap
  coordinates to source space. The crop is still resized to a fixed network
  input.
- The local RTSP runner uses PyAV with TCP, configured host allowlisting,
  bounded timeouts and capped reconnect backoff. It places decoded frames in
  a two-frame queue with drop-oldest behavior. Each stream keeps its own
  motion, tracking, gate and zone state. Presentation time is normalized to
  the connection's first accepted PTS. A durable epoch separates reconnects
  and restarts. Missing or non-increasing timestamps are skipped.
- SQLite WAL stores each frame's line and zone events in a single transaction.
  The cursor API replays committed events and returns stable identifiers for
  idempotent consumers. Cursor acknowledgement belongs to the downstream
  consumer. A reconnect ends prior zone visits as censored and starts the
  next occupancy estimate as unknown. A crash can leave the last visit
  incomplete. Queue drop counts and sequence gaps measure different points
  and can disagree at shutdown.
- Keep the local recorded product and live CLI separate until camera
  lifecycle, authentication and retention are qualified. The concurrent
  experiment uses independent processes with a shared journal. It did not
  measure a shared-runtime scheduler, batching, an API event delivery worker,
  or hardened DNS and network egress controls. Restrict both tools to a
  trusted host and use private, permission-restricted camera configuration.
- YOLOX inference consumed roughly 1,218 ms of the Ottawa baseline's median
  warmed detector call. Association and counting were about 0.81 and 0.03 ms.
  Reducing model compute is the immediate lever. Native analytics code, extra
  services and micro-batching have no demonstrated benefit on this workload.

## Controlled evidence

The CPU host was an i5-13420H with affinity to CPU 8 and one OpenCV thread.
Effective worker FPS includes decode, model work, processing, rendering,
encoding and artifact finalization. The local RTSP event timings start after
decode, before BGR conversion, and end at journal commit. They exclude
camera capture and transport. Peak guard tree RSS includes the relay and
fixture publishers and can double-count shared pages.

| CPU lane | Median effective FPS | Scope |
| --- | ---: | --- |
| MOG2 | 40.82 | Eight-frame timing slice, no accuracy result |
| YOLOX FP32 OpenCV / ORT / OpenVINO | 1.03 / 1.19 / 1.05 | Eight-frame timing screen |
| YOLOX INT8 OpenCV / ORT / OpenVINO | 0.80 / 0.73 / 0.74 | Eight-frame timing screen. Separately repeated OpenCV after timeout. |
| YOLOX Tiny ORT / OpenVINO | 4.23 / 3.51 | Eight-frame timing screen |
| NanoDet FP32 OpenCV / ORT / OpenVINO | 7.58 / 10.84 / 7.90 | Eight-frame timing screen |
| NanoDet INT8 OpenCV / ORT / OpenVINO | 6.38 / 7.05 / 3.53 | Eight-frame timing screen. Some outputs differed across providers. |
| Ottawa paired YOLOX INT8 OpenCV / Tiny ORT | 0.79 / 4.74 | 48 frames; each matched three labels with zero extra events |

The Ottawa comparison changed runtime, model architecture, input resolution
and precision together. The measured 5.98× gain belongs to that configuration
pair. Codex visually labeled source frames before inference. A human reviewer
has yet to confirm the labels. It has no defensible camera-level confidence interval. The gate
was scored at 5 FPS and 480×270, a derivative of the native recording.
[Source footage and terms](https://commons.wikimedia.org/wiki/File:Temporary_traffic_signal_at_Colonel_By_Drive.webm)

On the two reused development clips, full-cadence Tiny matched all three
crossings. The crop left model runtime essentially unchanged and missed
the night crossing. NanoDet FP32 ORT at a 0.25 confidence threshold processed
about 13.4 FPS with F1 0.60 (3 true, 4 false). On the frozen detector boxes,
a fixed stride of two and the first adaptive policy both missed every
crossing. Scheduling with a separate measurement clock recovered two of
three crossings at the same 44/88 detection budget. F1 fell from 1.00 to
0.80 and failed the promotion gate. These results suggest testing gap-aware
state prediction before deploying any compute scheduler.

SORT, ByteTrack and OC-SORT at trackers 2.7.1 matched the same development
crossings over the same boxes. Their warmed stage latency stayed near a
millisecond on these scenes. Detector AP, HOTA, IDF1, MOTA and identity
switch rates require box and identity ground truth. SORT approximates motion
with a Kalman model, ByteTrack reuses low-confidence boxes, and OC-SORT
relies on observations to cope with nonlinear motion and occlusion.
Appearance-assisted association is a later comparison once identity
failures are measurable against ground truth.
[SORT](https://github.com/abewley/sort)
[ByteTrack](https://arxiv.org/abs/2110.06864)
[OC-SORT](https://arxiv.org/abs/2203.14360)
[TrackEval](https://github.com/JonathonLuiten/TrackEval)

## Reproduce and operate

Run from the local engineering checkout. Install the pinned product
dependencies and separate [CPU experiment dependencies](requirements-experiments.txt).
Use the 2.7.1 trackers and 0.31.0 supervision environment for the controlled
three-tracker replay. The installed product dependency remains trackers
2.1.0. Fetch weights and footage using the rights ledger and recorded asset
paths. Validate byte identity with the recorded SHA-256 files.

- `local/production-models/yolox-fp32.onnx` is the original FP32 export
  matching the existing OpenCV INT8 model family. [OpenCV Zoo pinned export](https://huggingface.co/opencv/object_detection_yolox/blob/78c368f74ce73ee28fc7a1be418a598c71b58b52/object_detection_yolox_2022nov.onnx)
- `local/production-models/yolox-tiny.onnx` is the Megvii 416-pixel
  release export. [Megvii Tiny release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)
- `local/production-models/nanodet-{fp32,int8}.onnx` are the two
  corresponding 2022nov exports. [OpenCV Zoo pinned NanoDet artifacts and license](https://huggingface.co/opencv/object_detection_nanodet/tree/5bfd47077350a726ad440dd7bd1e1e35e8ebcfb2)
- The local Ottawa derivative is `local/production-corpus/ottawa-review.avi`.
  The timing slice is the first eight frames of the cobble development
  clip at 480×270. The source ledger locks the Ottawa original and label
  text. Its evaluated gate is specified in derivative coordinates.
- The RTSP harness requires FFmpeg and a local MediaMTX binary. The relay
  used `bluenviron/mediamtx:1.15.5`, manifest digest
  `sha256:59aaad04627c7c8f40ceb01a5ff1c43f91e01939da147c3419f1aaa0c78d6cf5`.

```sh
python guard.py --seconds 120 python -m tools.qualify_cpu \
  qualification/matrices/ottawa-matrix.json local/reproduce-ottawa
python -m tools.score_qualification qualification/source-ledger.json \
  --root local/production-corpus
python -m tools.production_evidence local/production-benchmark local/production-benchmark
python guard.py --seconds 40 python -m tools.rtsp_loopback \
  local/production-rtsp/oci/mediamtx local/reproduce-rtsp --parallel
```

The wrapper pins workloads and stops on heat, throttle changes, CPU
contention at admission or exhausted time budget. Pin the same environment
and relay image recorded in the evidence for comparison. Run once per fresh
output directory. The first CPU matrix exceeded its budget and the guard
reaped its detached worker. The earliest NanoDet trials failed because
the ONNX artifact has three feature heads and the reference adapter assumed
four. Repeated corrected runs and both failures are retained. Short
fixture experiments establish mechanics of recovery and overload. They
cannot establish long-term leak rates, sustained network resilience or
operational capacity.

An intermediate dual-stream MOG2 replay covered two epochs on the interrupted
stream. It reconnected after 3.33 s. The interrupted stream processed 188
frames and dropped 48 in the queue. The continuous stream processed 306
and dropped 25. Six interrupted-stream event commits measured 33.94–62.68
ms from decoded receipt. The earlier dual-stream run emitted three events
on that stream, evidence that queue pressure changes observed crossings.
The relay fixture has no independent event truth or representative LAN
transport. Treat event counts as diagnostics.

For a controlled live run, use `python -m tools.live_local --help`.
Assign one stable, unique stream ID per camera and one process per stream.
Use an operator-approved host and protect the file containing its RTSP URL.
Track reconnect duration, queue drops, gaps and receipt-to-commit latency.
Stop an overloaded session and lower the configured source resolution or
use fewer streams before a new measured run. Occupancy marked unknown
requires a trusted inventory before any count is actionable. Back up the
SQLite journal using SQLite's backup facilities. Keep the workspace,
journal, configuration and original footage private.

The production dependency audit found six advisories in the original
Starlette lock. The updated product lock uses FastAPI 0.168.1 and
Starlette 1.10.0. The rescan reported zero known advisories for the
36 product pins at the time of the scan. Optional experimental packages,
host libraries and operating-system packages are outside that scope.

## Corpus and next experiment

The ledger distinguishes licensed candidates, technical exclusions and
admitted reviewed clips. Ottawa is the only admitted new exploratory
validation camera. It has three visually reviewed labels and no human review.
The frozen production gate requires 400 labels, six untouched test camera
groups, 120 test labels, and supported primary classes. Montreal winter traffic
and dense Shibuya pedestrians are development candidates. PIE offers
crossing behavior labels and camera-motion coverage. Entry into the
fixed-gate lane still requires independently annotated gates or a separately
specified trajectory ground-truth task. Keep held-out groups concealed from
detector selection. [PIE dataset](https://data.nvision2.eecs.yorku.ca/PIE_dataset/)
[Sama Drives California](https://huggingface.co/datasets/SamaAI/sama-drives-california)

Prioritize native-cadence data collection and a detector accuracy lane over
runtime micro-optimizations. Use the licensed scene registry to admit longer
clips, reserve test cameras and establish an independent review workflow.
Benchmark the strongest full-cadence model there before comparing a
gap-aware scheduler at equal compute. A production handoff requires
deployment-profile quality and latency gates, a separate monitored soak
host budget, privacy and retention controls, and supported model rights.

### PIE moving-camera research lane

The pinned PIE annotation revision is `7ffa27bcc9743ae242429bc37bdd886fcdf4ee45`.
Both checked archives were inventoried without reading test labels.
The upstream split groups continuous captures by recording set, with three
development sets, two validation sets and one test set. The inventory contains
23 development clips, 11 validation clips and 19 sealed test clips.
There are 257 development and 55 validation pedestrian crossings in the
behavior attribute labels and 445,512 development-plus-validation pedestrian
boxes. The associated 309,296 vehicle boxes and explicit occlusion flags can
support diagnostic association and recall work after source footage is paired.
These are moving-camera action and spatial labels. They are distinct from
fixed-gate counting truth. Exhaustiveness of the boxes must be established
before treating unmatched predictions as false positives for AP.
[PIE annotation format and terms](https://github.com/aras62/PIE/tree/7ffa27bcc9743ae242429bc37bdd886fcdf4ee45/annotations)

```sh
python guard.py --seconds 40 python -m tools.audit_pie \
  local/production-corpus/pie/annotations_attributes.zip \
  --spatial local/production-corpus/pie/annotations.zip
```

A bounded native-resolution PIE excerpt also supported a six-frame detector
screen. Full-frame Tiny missed all pedestrian boxes. Overlapping Tiny tiles
recovered all six unoccluded pedestrian boxes and 22 of 23 car boxes,
at a warmed median detector time of 776 ms. The original matched two
unoccluded pedestrians and 22 cars at 1,220 ms. Every candidate missed the six
partially occluded pedestrian boxes. Repeat sightings make this a small
development diagnostic. [Protocol, raw input checksums and result](PIE.md)
