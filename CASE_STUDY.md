# VisionFlow case study

A self-hosted platform that turns fixed cameras into counts and alerts that can
be checked. One person's engineering showcase, built on public footage. It has
not run on a physical camera or a customer site.

## Problem

Counting lines and alert zones are common. What a buyer cannot usually see is how
often they are wrong on their own camera. VisionFlow ties every count and alert
to a video clip and lets each camera be scored against hand-marked footage.

## What was built

One counting engine shared by live and recorded video; one supervised process per
camera; an events ledger written before anything is shown; five alert rules with
schedules, webhooks and MQTT; evidence clips; per-camera accuracy reports; search
by class, place, time and description; trends; sign-in, roles, retention and an
optional console.

## What was measured

| Question | Result |
| --- | --- |
| Vehicle counting, two unseen junction clips | One clip passed (17/18 found, 17/21 real); one failed (22/23 found, 22/29 real) |
| Two live 720p cameras, main model, final code | 25 FPS, 100% processed, events saved within 124 ms (95th percentile), 3 of 3; an earlier build failed when other programs competed |
| Alert rules, mixed people and vehicle clips | Two of five kinds passed |
| Alert rules, unseen vehicle footage | Three of five passed; "too many inside" and wrong way failed |
| Search by description | Top 10 usually 50 to 67% correct for cars by colour |

Details, limits and failures: [PLATFORM-EVAL.md](qualification/PLATFORM-EVAL.md).

## What did not work

- Motorcycles waiting on a counting line swap identities and are counted twice.
- A fix that carried an identity across a lost track removed some repeat alerts
  but also lost real ones in crowded traffic, so it was removed.
- A shorter, occlusion-aware anchor point and a wider line deadband did not earn
  their place on tuning footage.

## Where it could be offered

A fixed-scope pilot on one or two cameras: record a sample, mark it, and report
accuracy per line before anything is relied on. Selling it would first need
replacements for the research-only and non-commercial weights and data.

---

# Earlier study · directional counting on one recorded camera

The workflow accepts a recorded clip and operator-defined gates, exports
timestamped crossing records with an annotated clip, and serves the completed
run locally. An accumulator can estimate occupancy where all entrances and
exits are mapped and initial occupancy is independently known. The UI and
JSONL expose unknown occupancy when evidence is insufficient.

A frozen prototype comparison used a motion baseline and two tracking
algorithms on the same YOLOX box cache. On two held-out cameras, ByteTrack
recovered all four labels and added five false events, giving F1 0.615.
The threshold was F1 ≥0.80 and directional MAE ≤0.50. The held-out clips and
the follow-up variants did not satisfy both gates. The pedestrian holdout
was clean for unmodified ByteTrack. The traffic clip dominated false events;
front-on overlapping buses, abrupt reversals, and vehicle class ambiguity
warrant further targeted data. Post-holdout suppression reduced false
positives and also lost two true crossings. The CPU artifact is suitable
for offline analysis. Single-core YOLOX throughput was 0.81 frames/s on
the measured configuration.

## Scoped offering

A fixed-price scope would be defined after receiving camera count, clip
duration, target categories, and independently approved data handling.
An initial engagement would cover one fixed camera and an offline accuracy
audit. Deliverables would include gate configuration, independently
annotated test clips, output events, failure examples, per-direction error,
and measured resource needs. An integration pilot would depend on meeting a
client-owned accuracy threshold on a fresh, camera-separated dataset.
Live feeds, multi-camera identity, and customer data processing need
separate scope and authorization.

A subsequent vehicle-only study on two new cameras passed the exploratory
screen. Grouping car, bus and truck association eliminated three duplicate
events while preserving all three true events. See [vehicle quality](VEHICLE_QUALITY.md).
The original held-out baseline and limited sample size continue to inform
the scope of any pilot.

## Product workspace

The local product brings ingestion, camera and gate configuration, queueing,
verified artifacts, timestamped playback, and human review into one
persistent workspace. Its Python library exposes detector adapters and
streaming sinks. Its API separates immutable measured events from
revisioned review judgments. Raw event exports can be evaluated against
independent labels with the packaged assessment command.

The same archived detector boxes were replayed as three durable jobs on
the 60-frame daylight trace. Class-separated SORT emitted five events
against two labels. Grouped SORT returned both expected events. Grouped
SORT with every second frame sampled returned zero events. That last run
processed fewer detector frames and revealed an accuracy cost of aggressive
sampling. Full cadence remains the default. The dataset and scope limits
for the independent vehicle study are in [VEHICLE_QUALITY.md](VEHICLE_QUALITY.md).

## Production engineering study

A second engineering pass extended the recorded workspace with opt-in CPU
inference runtimes, detector-independent zones, bounded RTSP ingestion and
an idempotent local event journal. A preserved CPU profile showed inference
dominated end-to-end time. Switching the complete detector configuration
to YOLOX Tiny and ONNX Runtime moved one visually annotated Ottawa
camera from 0.79 to 4.74 FPS. Both configurations matched its three vehicle
crossings. A faster NanoDet configuration reached 13.4 FPS on development
but generated four false positives. Fixed half cadence and the first
adaptive implementation both missed every known crossing. Using a separate
measurement clock recovered two of three at the same detector budget.
Neither the reduced-cadence nor faster NanoDet setting was promoted.

A local two-feed RTSP exercise covered a publisher outage, reconnect and
concurrent ingestion under queue pressure. It exposed dropped frames at a
load well short of the desired production envelope. Epoch-scoped state
and an atomic event journal make those conditions visible and preserve
committed crossings. The [production engineering study](qualification/PRODUCTION.md)
records tests, stage-level measurements, unmet gates and reproducible
commands. The result supports continued local evaluation and makes clear
what evidence is needed before a shared deployment or real-time claim.

A moving-camera case showed why faster inference alone was an inadequate
selection rule. On six native-resolution PIE development frames, full-frame
Tiny matched zero of 12 labeled pedestrian boxes. Testing the same model
with four overlapping crops recovered all six visible pedestrian boxes
and preserved the original model's car recall. The median detector call
was 776 ms, versus 195 ms for full-frame Tiny and 1,220 ms for the original
model. All three configurations missed the six partially occluded
pedestrian boxes. The experiment isolated scale and context as a promising
follow-up and identified occlusion as an unresolved failure mode. The
[tiled recall study](qualification/PIE.md) records the limited sample and
exact replay.

## GPU pipeline, general counting and tracking · 2026-12-18

On one RTX 4050 laptop GPU, decoding with NVDEC, running ONNX Runtime CUDA
with CUDA graphs and encoding with NVENC moved Tiny from 3.08 FPS on CPU to 43.9
FPS with annotated video, and to 102.5 FPS headless with GPU-side scaling. Four
cameras on one host reached 145–152 FPS in total, with zero dropped frames
and crossings identical to a single stream. The host CPU, not the GPU, is the
ceiling. See [GPU-PIPELINE.md](qualification/GPU-PIPELINE.md).

The earlier "every second frame returned zero events" result was a scheduling
bug. Empty detections on skipped frames stopped tracks from confirming. A
measurement clock fixed it. Stride 4 then kept 7 of 7 Ottawa events with a
quarter of the detector calls, and adaptive scheduling at 5 Hz kept them with 5%.
Dense crowds (Tokyo) still need full cadence.
See [SCHEDULING.md](qualification/SCHEDULING.md).

The scope widened to people and vehicles with tracking metrics. A frozen
configuration was evaluated once on two PIE validation windows. Vehicles
tracked well: 94–95% of visible boxes were found, with strong association.
Distant pedestrians did not: 31–38% of visible boxes were found. Fully
occluded objects were essentially never recovered. Tiled detection doubles
pedestrian recall at 3× cost and with lower precision.
See [TRACKING.md](qualification/TRACKING.md).

Zone dwell and line counts in a dense crowd showed heavy identity chatter,
so crowd counting is not offered. Trajectories are now exported per frame.
Cross-camera re-identification is designed but not built, because no licensed
multi-camera identity data could be evaluated. See
[CAPABILITIES.md](qualification/CAPABILITIES.md).

**What this supports selling now:** an offline or near-real-time vehicle
counting and tracking audit for one to four fixed cameras per GPU host, with
per-direction counts, trajectories, zone occupancy for sparse scenes, and a
measured accuracy report on the client's own labelled clips. **Not yet:**
crowd counting, pedestrian counting at long range without tiling, cross-camera
identity, or any accuracy claim before the two-person review.

There was no human reviewer, so the owner had Claude review the Ottawa clip
frame by frame. The counter matched all 7 reviewed crossings in count and
direction, with no false or missed events. Its crossing times run a median
0.45 s late because it anchors on the box centre rather than the bottom edge.
This is AI review of a previously exposed development clip, not independent
human qualification. The Tokyo clip turned out to be an edited montage and was
excluded. See [AI-REVIEW.md](qualification/AI-REVIEW.md).

Follow-up engineering on the same day:
- **Bottom-edge anchor for vehicles.** All 7 Ottawa crossings now land within
  0.15 s of the review labels.
- **960-pixel long-range mode.** Distant-pedestrian recall rose from 0.31–0.38
  to 0.62–0.63 on held-out PIE, at 2× detector cost. It is cheaper than tiling.
- **Appearance re-association of hidden objects.** It helped on development
  data but made no measurable difference on held-out data, so it stays opt-in.

Every candidate clip for more event review had camera motion, so review volume
is limited by footage, not by tooling.
- **Learned person re-identification (OSNet-AIN).** A person-recognition
  network now re-finds pedestrians after full occlusion. Vehicles still use
  colour matching. On two fresh held-out PIE windows, the pedestrian identity
  survived 10 of 21 occlusions, up from 3 of 21. Track fragments halved and
  IDF1 rose, but HOTA was mixed (+0.013 and −0.015). The weights were trained
  on research-only datasets, which is acceptable for this showcase but not for
  a commercial deployment without retraining.
- **First check against human ground truth.** Public MOTChallenge
  static-camera sequences have fully labelled pedestrian tracks. On held-out
  sparse scenes, VisionFlow counted 22 of 25 true line crossings, with 27
  predicted and timing within 0.06 s. In a dense crowd it found only 10 to 16
  of 26. Two deployment rules came out of this: a counting line must cross the
  near walking area, not the horizon, and a wide deadband breaks counting at
  low frame rates. See [MOT-EVAL.md](qualification/MOT-EVAL.md).

## From toolkit to platform (2026-12-26)

VisionFlow now manages live cameras, raises alerts with video evidence, and
measures its own accuracy per camera. An optional console sits in front of the
service. Recorded and live video share one engine.

First results against human vehicle labels: on a quiet US junction it found 17
of 18 crossings with 21 reported. On a busy Hanoi junction it found 22 of 23
but reported 29, below the 80% mark set beforehand. Most extras came from
motorcycles waiting on the counting line. Two of five alert rules passed their
test, and the other three start paused. The neural detector has not yet been
run live. See [PLATFORM-EVAL.md](qualification/PLATFORM-EVAL.md).
