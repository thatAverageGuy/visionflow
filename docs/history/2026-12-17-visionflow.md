# VisionFlow V0 and first V1 checkpoint · 2026-12-17

The separate Desktop repository `~/Desktop/visionflow` is clean on
`codex/v0-v1` at `bcf2e7b`. It contains the design, pinned dependencies,
recorded-video reader, pluggable detection boundary, MOG2 foreground baseline,
MOT-format detection cache reader, two centroid trackers, signed-distance
finite-line event engine, fixture generator, evaluation, host guard, and JSONL
CLI. No external engineering remote was created.

21 tests passed, including direction and reversal, deadband jitter, replay,
line endpoints, multiple lines and tracks, variable timestamp intervals,
expiry and occlusion, new IDs, epoch reset, one-to-one scoring, and malformed
MOT caches. The CLI replay emitted both expected crossings at frame 21 (1.05 s).

## Data and methods

The generated synthetic suite uses four 33-frame, 160×100, 20 FPS clips.
Three manually declared fixture labels are matched one-to-one by direction
within ±4 frames. The clip scenarios are opposite directions, a three-missing-
frame occlusion with 20 pixels of inter-observation motion, an off-gate
transition, and a scene shift. All 132 frames per configuration decoded.
Synthetic labels and geometry are available in source. This is a regression
suite with no holdout or real footage.

Reviewed [SORT](https://github.com/abewley/sort), [ByteTrack](https://github.com/FoundationVision/ByteTrack)
and their association strategies. Velocity here is a constant-velocity
centroid ablation. Reviewed [AVDL](https://zenodo.org/records/6274296)
(CC BY 4.0, line-strip arrays, unsuitable for full-frame MOG2),
[DanceTrack](https://dancetrack.github.io/) (CC BY 4.0 annotations with
separate footage rights), and [FE-DETRAC](https://scidm.nchc.org.tw/en/dataset/fe-detrac)
(CC BY-NC-SA 4.0). No third-party tracker implementation, weights, or dataset
archives were imported.

## Results

| Configuration | TP | FP | FN | Micro F1 | Directional count MAE per clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOG2 + nearest centroid | 2 | 0 | 1 | 0.80 | 0.125 |
| Synthetic cached detections + nearest centroid | 2 | 0 | 1 | 0.80 | 0.125 |
| Same cached detections + velocity prediction | 3 | 0 | 0 | 1.00 | 0 |

The miss is in the positive-to-negative direction. The fixed 16 px association
gate rejects the 20 px displacement after occlusion and assigns a fresh ID.
Velocity preserves the association in the matched comparison. Negative-to-
positive F1 is 1.00 for all methods. Positive-to-negative F1 is 0.667 for
both nearest-centroid methods and 1.00 for velocity. No events were emitted
outside the finite line or on the single scene-shift fixture. That fixture
does not establish robustness to camera motion.

## CPU profile

Intel Core i5-13420H, affinity CPU 8, OpenCV 4.12.0. One OpenCV thread,
OpenCL disabled. Median and nearest-rank p95 stage latency in microseconds.

| Configuration | Decode med/p95 | Detect or cache med/p95 | Track med/p95 | Count med/p95 | Frames/s from measured stage time |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOG2 + nearest centroid | 67.72 / 83.08 | 375.73 / 424.72 | 8.33 / 17.06 | 7.59 / 14.20 | 2,168 |
| Cached + nearest centroid | 57.38 / 66.64 | 2.28 / 3.47 | 4.51 / 9.49 | 3.05 / 8.99 | 12,296 |
| Cached + velocity | 57.27 / 66.67 | 2.23 / 3.57 | 3.88 / 9.27 | 3.21 / 8.31 | 12,182 |

One serial run, with 65,328 KiB process-wide peak RSS. Detection dominated the
motion baseline. These tiny pre-generated clips cannot estimate sustained
camera throughput. Runs used a 20 s quiet gate (4.60% mean host CPU busy),
an 85°C stop, a 15 s deadline, and a stable package throttle counter of 1.
Peak observed CPU package temperature was 40°C. The GPU stayed suspended.

```sh
cd ~/Desktop/visionflow
uv venv .venv
uv pip sync requirements.txt
taskset -c 8 .venv/bin/python -m pytest -q
.venv/bin/python guard.py .venv/bin/python evaluate.py local/synthetic-v1
taskset -c 8 .venv/bin/python cli.py local/synthetic-v1/opposite.avi --camera demo --line 80 10 80 90
```

Evidence stays in `local/synthetic-v1` in the engineering repository.

| Artifact | SHA-256 |
| --- | --- |
| camera_shift.avi | aef37169af0b89bbb1b091853dc24d010bdb29e5681152e57b5d0fc3295db25b |
| occluded.avi | 507a7c778285005d6c97e9c9ee56ade4f4eb12c1c5e1ca5ce79dee2af4fd5ca8 |
| opposite.avi | 5bf97ba6f18f7dcc63645c694b14df1e128a1f49a64088707642323d760c6cce |
| outside.avi | 021601a2bfeed6d273db361a1519fa9a5d9f7bccc178f531d526ee13609a2a9b |
| results.json | a386c419627f467a4c72430a7bbff19efb39ed4e4c67fbdfe97428267ebda558 |
| visionflow-guard.jsonl | 5bba9cedffc0e635c5e88071ab0f35ae864a54e8936e36f8ba9d5157827d8aeb |

## Next milestone

Finish V1 with a class-aware detector adapter and a matched comparison of SORT
and ByteTrack on scored box caches. Before V2, verify and record rights for
full-frame footage, independently label crossings on camera-separated clips,
and freeze the scoring tolerance and pilot thresholds on development clips.
V3 service work and reliable occupancy remain open. An eventual private
service scope is a counting audit for one fixed camera with known gate
geometry and independently annotated clips.
