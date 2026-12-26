# Capability map: general object counting and tracking · 2026-12-18

Scope widened on 2026-12-18 from traffic counting to general counting and
tracking of people and vehicles. Each row says what exists, what was measured
on licensed public data, and what is still unqualified. "Measured" never means
production-qualified: no row has passed the frozen entrance requirements in
[PRODUCTION.md](PRODUCTION.md), because the independent two-person event review
has not happened.

| Capability | Status | Evidence | Limits |
| --- | --- | --- | --- |
| Managed live cameras: setup, supervision, live view, retention | Implemented (2026-12-26) | Two simulated 720p cameras passed every gate with motion detection ([PLATFORM-EVAL.md](PLATFORM-EVAL.md)) | Not yet run live with the neural detector or a physical camera |
| Alert rules with evidence clips, webhook and MQTT | Implemented (2026-12-26) | Unit tests, plus labelled footage ([PLATFORM-EVAL.md](PLATFORM-EVAL.md)) | MQTT tested against a stand-in broker only |
| Accuracy report per camera | Implemented (2026-12-26) | Agrees with the evaluation tools on 41 of 41 stored runs | Its "too small at the line" check missed both horizon lines; the "tracks break at the line" check caught them |
| Vehicle line counting against labels | Measured (2026-12-26) | One clip passed and one failed the frozen test ([PLATFORM-EVAL.md](PLATFORM-EVAL.md)) | Two clips, 41 crossings in total |
| Directional line counting, per class | Implemented | Ottawa 7/7 against AI-reviewed labels over the full 20 s ([AI-REVIEW.md](AI-REVIEW.md)) | AI review, not human; one previously exposed clip; centre anchor runs 0.24–0.68 s later than bottom-centre labels |
| Gate-based net occupancy | Implemented | Unit tests; Sama occupancy check ([SAMA.md](SAMA.md)) | Needs entry direction on every gate and a trusted start count |
| Polygon zones: enter, exit, dwell, live occupancy | Implemented | Tokyo crosswalk run below | Dense crowds produce chatter; see below |
| Multi-object tracking (SORT, ByteTrack) | Implemented | PIE HOTA/IDF1 dev + validation ([TRACKING.md](TRACKING.md)) | PIE labels are not exhaustive, so precision-side metrics are pessimistic |
| Trajectory export (`tracks.jsonl`) | Implemented (`72fcc36`) | Tokyo 864 tracks, Ottawa 19 tracks | Reference point is box centre; ids unique per (camera, epoch) |
| Appearance re-association (`relink.py`) | Implemented, opt-in | Dev +0.017 mean HOTA; validation unchanged ([TRACKING.md](TRACKING.md)) | Colour histogram only; no held-out gain yet |
| Long-range mode (960 input) | Implemented, opt-in | Validation pedestrian visible recall 0.31–0.38 → 0.62–0.63 | 2× detector time; vehicle HOTA slightly lower |
| Occlusion handling | Partial | Recall by PIE occlusion level; id survival across occluded spans | Partly occluded recall 0.08–0.20 full frame; tiled mode raises it to 0.28–0.45 at 3× cost and lower precision |
| Small-object mode (tiled detection) | Implemented, opt-in (`bcc0584`) | PIE dev and validation | Not default: mean dev HOTA fell 0.238 → 0.213 |
| Adaptive inference scheduling | Implemented | Ottawa 7/7 events at 5% detector calls; Tokyo needs full cadence | Reference is full cadence, not labels |
| Single camera, GPU | Implemented | Tiny 102.5 FPS headless, original 46.6 FPS ([GPU-PIPELINE.md](GPU-PIPELINE.md)) | One laptop RTX 4050; host CPU is the ceiling |
| Several cameras on one host | Implemented | 4 headless streams 145–152 FPS total, zero drops, identical crossings | Same clip replicated; CPU at 92 °C without limits |
| Pedestrian line counting, fixed camera (ground truth) | Measured | MOTChallenge held-out: 22/25 crossings, 27 predicted, timing ≤0.06 s ([MOT-EVAL.md](MOT-EVAL.md)) | Line must cross the near walking area; dense crowds 10–16/26 |
| Learned person re-ID (OSNet-AIN, research-trained weights) | Implemented, opt-in | Fresh held-out: ped id kept across occlusion 3/21 → 10/21; HOTA mixed ([TRACKING.md](TRACKING.md)) | Showcase licence only; small sample |
| Cross-camera re-identification | Not implemented (embedding piece now exists) | Design below | No licensed overlapping multi-camera data available locally |
| FP16 ONNX Runtime | Tried, rejected | Events identical; 25–30% slower ([GPU-PIPELINE.md](GPU-PIPELINE.md)) | TensorRT FP16 is the expected win; libraries too large for the link |

## People counting and zone dwell (Tokyo Shibuya, CC BY-SA 4.0)

Product path, original YOLOX 640, ORT CUDA graph, NVENC annotated output,
1,464 frames at 25 FPS. Gates and the zone were drawn on development after
inference had already been run on this clip, so these are not test numbers.

| Tracker | Gate deadband / confirm | Crossings | Tracks | Track-line pairs crossing more than once | Zone enters | Tracks re-entering zone | Median dwell |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SORT | 2 px / 1 | 757 | 864 | 55% | 747 | 61% | 0.16 s |
| ByteTrack | 2 px / 1 | 693 | 696 | 53% | 718 | 61% | 0.16 s |
| SORT | 15 px / 3 | 298 | 864 | 34% | 399 | 45% | 0.36 s |
| ByteTrack | 15 px / 3 | 272 | 696 | 32% | 393 | 43% | 0.32 s |

There are no labels for this clip, so none of these rows is "more accurate".
The repeat-crossing share is a symptom, not a metric. A person who walks
through the zone once should produce one enter and one exit, and a median dwell
under half a second on a 120-pixel band is not plausible for walking people.
The cause is identity swaps and reference-point jitter inside a crowd of
roughly 150 visible people (frame check at 30 s). Wider deadbands and a three-frame
confirmation halve the repeats but do not remove them.

**Correction after AI review (2026-12-18).** The Tokyo source is an edited montage. Scene detection finds hard cuts at 12.5, 30.7, 36.2, 39.1, 45.8, 49.4, 52.0 and 54.4 s, plus a dissolve near 20 s. Fixed-pixel gates and zones land on different ground in each shot, so part of the chatter above comes from cuts, not only from crowd density. See [AI-REVIEW.md](AI-REVIEW.md). A fixed crowd camera is needed to measure crowd counting.

**Conclusion.** Zone dwell and line counts in dense crowds are not
qualified. For sparse to moderate scenes (Ottawa, PIE street scenes) the same
code produces one crossing per track. Before selling crowd counting: use a
foot-point reference, add per-track hysteresis on zone membership, and label a
crowd clip.

Evidence: `local/phase2/gpu-pilot/demo/runs.jsonl` SHA-256 `4b43974fb0f3d59e…`,
`local/phase2/gpu-pilot/tokyo-chatter/runs.jsonl` `243f550dddcb67f7…`,
Tokyo `tracks.jsonl` `97c92768d51f7dd7…`, Ottawa `tracks.jsonl` `e986035ffd37bb49…`.

## Multi-camera

**What exists.** `tools/multi_stream.py` runs one worker process per camera,
pinned to E-cores, on one GPU. Each worker owns its decoder, detector session,
tracker, counters and output directory, so a fault in one stream cannot corrupt
another. Track ids are unique within (camera, epoch). Results: 2 annotated
streams at 66.6 FPS total, 4 headless at 116–120 FPS, 4 headless with GPU-side
scaling at 145–152 FPS (about 42 FPS per stream). All runs had zero dropped
frames and crossings identical to the single-stream reference.

**Cross-camera re-identification: design, not built.** Linking one person or
vehicle across cameras needs three pieces.

1. An appearance embedding per track. Extract it from a few sharp crops per
   track and average them. Candidates are OSNet for people and a vehicle re-ID
   backbone for cars. Both are under 10 MB and cheap next to detection.
2. A camera topology with transit-time windows. Only match a track leaving
   camera A to tracks entering camera B within a plausible travel window.
3. Global association. Use a bipartite match on embedding distance, gated by
   topology and time, and give global ids. Keep local ids unchanged so
   per-camera counts never depend on re-ID.

**Why it is not built tonight.** Honest evaluation needs overlapping or
sequential cameras with identity labels across views (for example WILDTRACK or
AI City). None is available locally, and the measured link (about 650 KB/s)
rules out downloading them. Shipping re-ID without that evaluation would be an
unsupported claim. Counting per camera and summing is supported today. It
double-counts objects seen by two cameras, so cameras must cover disjoint
gates.
