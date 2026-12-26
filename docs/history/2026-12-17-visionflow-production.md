# VisionFlow production qualification · December 17, 2026

VisionFlow remains the active engineering priority. The recorded-video
workspace release is locally verified. This iteration added a qualified
experiment harness and exercised new CPU and live paths. The corpus,
accuracy and sustained-capacity gates remain open.

The separate local implementation branch is `codex/production-qualification`
in `~/Desktop/visionflow`. Checkpoints are `8d03647` for the frozen protocol,
stage profiling and guard containment, `c7146e3` for the first CPU runtimes
and streaming primitives, `7bdfcc6` for frozen Ottawa labels, `2f03778`
for the API dependency remediation, and `9d96458` for CPU comparisons,
durable stream analytics and the case study, `a2f1ae9` for label provenance and the PIE inventory, and `1e55de5` for the native-resolution detector and tiling study.

## Measured outcomes

- Fully executed model inference and video output on one i5-13420H
  efficiency core. On the Ottawa video derivative labeled from raw frames by Codex,
  48 frames at 480×270 and 5 FPS, OpenCV YOLOX INT8 delivered 0.79 effective
  FPS and ONNX Runtime YOLOX Tiny delivered 4.74 FPS. Both counted all
  three labeled crossings and emitted no false events. This is an
  exploratory comparison with no human review or camera-level confidence
  interval. Model, resolution, runtime and precision changed together.
- On the paired Ottawa workload, median warmed detector call fell from
  1,225.88 ms to 198.98 ms. Median inference fell from 1,217.54 to 194.43
  ms. Median baseline decode, association, counting and video write were
  0.53, 0.81, 0.03 and 3.41 ms. These measurements support prioritizing
  graph and model efficiency over native analytics code.
- Eight-frame timing screens compared OpenCV DNN, ONNX Runtime and
  OpenVINO. YOLOX FP32 worker FPS was 1.03, 1.19 and 1.05 respectively.
  INT8 was 0.80, 0.73 and 0.74. NanoDet FP32 worker FPS was 7.58, 10.84
  and 7.90. NanoDet INT8 was slower in each runtime and produced
  provider-dependent outputs. The fastest longer development NanoDet
  setting ran at about 13.4 FPS with F1 0.60 (3 true, 4 false).
- Grouped full-cadence Tiny matched all three known development crossings.
  The fixed-size ROI missed the night event and made no measurable
  throughput gain. Cached stride two and the first adaptive scheduler
  both missed every crossing. The adaptive measurement clock recovered
  two of three at 44 scored frames out of 88. Its F1 of 0.80 requires
  retaining full cadence under the frozen promotion criteria.
- SORT, ByteTrack and OC-SORT reproduced the same three crossings on the
  same development boxes. This does not rank identity performance. The
  data lack bounding-box and per-frame identity ground truth.
- The local TCP RTSP loopback interrupted one publisher while a second
  remained active. The first stream reconnected after 3.24 s in the
  final repeat, moving from epoch 0 to 1. It processed 188 frames
  and dropped 49. The steady stream processed 307 and dropped 25. The
  observed receipt-to-commit range was 36.17–73.52 ms on four interrupted
  stream commits. This excludes capture and transport. Event counts
  varied between repeats under queue pressure. Production accuracy,
  live 720p capacity and soak performance remain unverified.

The corpus ledger has four rights-reviewed sources and only one admitted
new exploratory camera. Its three visually labeled vehicle events were frozen before inference.
The labels are marked as agent-reviewed and excluded from the human
qualification totals. The stock development clips have already been inspected.
No scene is presently admitted to the untouched test split. The core
protocol requires 400 reviewed events overall and 120 test events, six
distinct test camera groups, pedestrian and vehicle coverage, and
independent double review. Detection AP, HOTA, IDF1, MOTA, occupancy
error and dwell error remain unevaluated against suitable public ground
truth across a qualification corpus. The pinned PIE research archive provides 257 development and 55
validation pedestrian behavior crossings, 445,512 pedestrian boxes and
309,296 vehicle boxes across 34 development and validation clips. The
inventory code preserved the upstream split by continuous recording set and
did not open labels for the 19 test clips. Broad footage alignment, box coverage
and detector scoring remain open. The selected development source reported
1920×1080 at 30 FPS and a 1.20 GB media object. The server returned
HTTP 206 on a 64-byte range. The first bounded FFmpeg extraction hit its
35-second guard budget before producing frames. Its log is retained at
`local/production-corpus/pie/excerpt.guard.log`. A bounded byte-range recovery then produced six timestamp-aligned native
frames. Full-frame Tiny matched zero of 12 pedestrian boxes and 19/23
car boxes at 195 ms median. Four overlapping Tiny crops matched 6/12
pedestrian boxes and 22/23 car boxes at 776 ms. The original matched
2/12 pedestrian boxes and 22/23 car boxes at 1,220 ms. All configurations
missed every partially occluded pedestrian box. This was one short
development excerpt. Its moving-camera behavior labels do not
qualify the fixed-gate timestamp task.
[PIE source annotations](https://github.com/aras62/PIE/tree/7ffa27bcc9743ae242429bc37bdd886fcdf4ee45/annotations)

## Operational evidence

The recorded workspace now emits polygon entry, exit and censored dwell
events and marks unreliable occupancy unknown. The RTSP CLI uses bounded
per-stream queues, reconnect epochs, timeouts and structured readiness
logs. Line and zone transitions from each frame commit atomically to the
local SQLite outbox. Consumers can replay stable IDs with cursors.
Fault and regression tests cover independent streams, stale epochs,
zone censorship, journal replay and simulated disk exhaustion during
recorded artifact publication. Shared access and authentication,
retention enforcement, supervised camera provisioning and long-running
reliability remain open.

70 tests passed in an isolated environment installed from the updated
43-pin development lock. Dependency compatibility checks passed. A wheel
built offline, installed into a clean product environment and served the
workspace root and health endpoint from outside the checkout. The initial pip-audit scan
found six Starlette advisories. The updated 36-pin product lock reported
zero known advisories in the rescan. Optional experimental packages and
OS packages are outside that result.

The 120-second CPU matrix stop and six early NanoDet adapter failures
are retained as negative evidence. The guard reaped the matrix worker
and its detached child after the time-budget exit. Smaller experiments
reproduced the retained timings after the adapter correction. No CUDA
context, GPU workload, driver change, external release or spending.

## Reproduction and next work

`qualification/PRODUCTION.md` in the engineering checkout records
deployment profile budgets, experiment commands, source references and
operating limits. Raw JSONL profiles, run manifests, CPU guard logs,
test outputs, checksums, stage analyses and the accuracy-throughput
plot are local under `local/production-benchmark`. RTSP fault evidence
is under `local/production-rtsp`. The private portfolio narrative is
`CASE_STUDY.md`.

| Local evidence file | SHA-256 |
| --- | --- |
| `local/production-benchmark/production-results.json` | `79724ad7e9f03dde086b00f054d482c308870d4d0c2a6d8dc0d088c9f8cc35d1` |
| `local/production-benchmark/evidence.sha256` | `8a9fba0c4a61abfbaf3bbe86945e5a772d43ce2d9890ff01f5e475bd3eaa1c51` |
| `local/production-benchmark/tests-full-qualification.txt` | `09df6b2d4746fc3a6e5f680aca02cdbea9430112aa481965b75374cb6d412256` |
| `local/production-rtsp/final/result.json` | `64d9f164f8ffa262bbdc46a7ef9e0fd45fafe4c969aff7d09efffc3dee3e5c6c` |
| `local/production-corpus/pie/inventory.json` | `a50a04b7d4026069bc1b12ae3a86cd845b94ed8db1cbaebb3970a0a70e98ec66` |
| `local/production-corpus/pie/detector-tiling.json` | `137904334ecd4f83e570633c9c5004b60d751745e99cba82465a2cd3543e5149` |
| `local/production-benchmark/wheel/visionflow_workspace-0.1.0-py3-none-any.whl` | `d32b8ebef60ac004f63df6d9dc9ed3c7f03ec418e323b731482631f420782157` |

The next ready CPU work is to extend the licensed camera corpus at native
frame rates and score a detector on rights-cleared box annotations.
Build a larger development set while reserving untouched test groups.
An independent reviewer is still required for the final annotation
gate. Re-run full cadence on the expanded validation split before a
gap-aware scheduler ablation. Multi-camera reliability requires
approved sustained-load capacity. GPU qualification remains blocked
by hardware safety clearance.
