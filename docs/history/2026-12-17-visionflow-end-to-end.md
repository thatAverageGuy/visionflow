# VisionFlow end-to-end engineering closeout · 2026-12-17

VisionFlow V0–V3 are implemented for one recorded camera. Local repository
`~/Desktop/visionflow`, branch `codex/end-to-end`, commit `bc8d59c`. The
workflow accepts a validated gate configuration, runs the CPU detector or
replays a source-bound detection cache, tracks objects, emits directional
events and relative occupancy, and exports an annotated clip and JSONL.
The FastAPI/WebSocket demo serves a completed run and resumes from a
connection's last received sequence. It uses one outbound message in flight
per connection. RTSP and multi-camera operation remain outside this closeout.

33 tests passed in the pinned environment, with one Starlette test-client
deprecation warning. The Docker image built successfully and passed HTTP
HTML, MP4 range requests, JSONL download, and WebSocket reconnect checks on
loopback. The real development demo exported 60 playable H.264 frames and
one crossing at frame 20, 4.0 s. No service was published.

## Frozen comparison

The labels and tolerance were committed at `57aac3f` before prediction.
One development clip and two whole held-out camera clips were independently
reviewed against raw footage with gate overlays. Each clip has 60 frames,
sampled at 5 FPS and resized to 480×270. The three source assets are
[Pedestrian area](https://commons.wikimedia.org/wiki/File:Pedestrian_area_%E2%80%93_during_delivery_time.webm),
[People waiting](https://commons.wikimedia.org/wiki/File:People_waiting_to_cross_the_street.webm),
and [Street traffic](https://commons.wikimedia.org/wiki/File:Street_traffic.webm).
The engineering repository records the authors, CC BY/CC BY-SA licenses,
source hashes, derived geometry and event labels. Labels are from one
reviewer. No box/identity ground truth exists for these excerpts, so IDF1
and HOTA are undefined. The 0.6 s matching tolerance and exploratory
thresholds (micro F1 ≥0.80 and directional count MAE ≤0.50) were frozen.

| Holdout configuration | TP | FP | FN | Precision | Recall | F1 | Signed count error | Directional count MAE | Clip bootstrap F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MOG2/centroid | 1 | 1 | 3 | 0.50 | 0.25 | 0.333 | −2 | 0.50 | 0.00–0.67 |
| YOLOX/SORT | 4 | 6 | 0 | 0.40 | 1.00 | 0.571 | +6 | 1.50 | 0.44–0.80 |
| YOLOX/ByteTrack | 4 | 5 | 0 | 0.44 | 1.00 | 0.615 | +5 | 1.25 | 0.44–1.00 |

Two-camera bootstrap intervals describe resampling of these clips only.
For negative-to-positive and positive-to-negative directions respectively,
F1 was 0.500/0.000 for motion, 0.667/0.400 for SORT, and 0.857/0.333 for
ByteTrack. Both box trackers found the single development event without
false positives. Motion found it and added two false events.

ByteTrack matched both pedestrian holdout labels without extras. All five
of its false positives were on the vehicle clip, including four in the
direction with no labeled crossings. SORT also duplicated one pedestrian
event. The observed failure patterns include overlapping and changing
vehicle hypotheses, apparent reversals, and identity discontinuity. In
post-holdout ablations, either SORT with a two-frame confirmation window or
ByteTrack with cross-class vehicle suppression reached 2 TP, 0 FP, 2 FN
and F1 0.667. The combination produced the same result for SORT and lowered
ByteTrack recall to 0.25. These runs reuse the holdout and cannot qualify
the candidate independently. Neither variant is enabled by default.

## Resource evidence

i5-13420H, efficiency core 8, OpenCV 4.12.0, one OpenCV thread, OpenCL
disabled. All 180 real frames decoded, with zero missing frames against
the prepared manifest. The int8 model averaged **0.81 frames/s** across
the three detection passes measured over decode and inference. It took
1,203.74 ms median and 1,229.16 ms p95 for inference, with decode at
0.532 ms median and 0.994 ms p95. Peak detector process RSS was 125,860
KiB. Peak observed package temperature was 59°C. The throttle counter
remained at 1 and the GPU stayed suspended.

Holdout replay stage latency, median/p95 in milliseconds:

| Configuration | Decode | Detect or cache | Tracking | Counting |
| --- | --- | --- | --- | --- |
| MOG2/centroid | 0.515/1.120 | 8.527/9.860 | 0.321/5.053 | 0.053/0.199 |
| YOLOX/SORT cache | 0.487/1.002 | 0.035/0.055 | 1.350/1.710 | 0.030/0.043 |
| YOLOX/ByteTrack cache | 0.503/1.008 | 0.037/0.058 | 2.623/3.376 | 0.031/0.042 |

Peak replay process RSS was 168,224 KiB. The replay timing used the headless
OpenCV 4.12.0 build. A final replay with the pinned full OpenCV package
reproduced all frozen events and scores. The measurements qualify an
offline workflow only. Occupancy arithmetic and discontinuity handling are
tested; real occupancy accuracy and sustained throughput remain unverified.

## Reproduction and disposition

Run the asset, guard, scoring, CLI, and Docker commands in the VisionFlow
README at `bc8d59c`. Raw per-frame detector and replay evidence stays
under `~/Desktop/visionflow/local`. The frozen manifest SHA-256 is
`0c4a9f159cdd2b7c2555b58861ea31463845d0694f799dec0cb49a371b5c9337`.
The local evidence index `end-to-end-evidence.sha256` has SHA-256
`2618ac9bbfd182da454e10423b0a76dcae9e3e6ab438a6964fcd9464ab78961e`.
Validated demo image `visionflow-local` has local ID `8175bbabe264`.

V0–V3 engineering is delivered, with the accuracy gate closed. The private
case study scopes an offline single-camera counting audit. Before any
integration pilot, qualify stable vehicle association and direction counting
on a fresh, larger, independently labeled camera split. Keep the frozen run
as a regression fixture.
