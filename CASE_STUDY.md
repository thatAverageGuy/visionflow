# Private case study · directional counting on one recorded camera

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
