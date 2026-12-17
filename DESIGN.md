# Event and evaluation design

The decoder yields a zero-based decoded-frame ordinal, source timestamp in
seconds, and BGR pixels. Nonmonotonic timestamps fail explicitly. The detector
boundary accepts one image and returns native-pixel centers and confidence.
MOG2 emits class-agnostic foreground components. Its confidence is a fixed
placeholder. Cached synthetic detections expose identical tracking inputs for
both centroid variants. A production adapter needs native-coordinate boxes,
class labels, and calibrated filtering before running class-specific tracking.

The tracker performs deterministic gated greedy assignment, retains tracks
across at most three missing frames, and exposes only current observations
with at least two hits. The comparison predicts centroids with constant
velocity in decoded-frame units. Initialization, retirement, and the event
algorithm are identical. SORT instead predicts bounding boxes with a Kalman
filter and assigns using IoU and global matching. ByteTrack recovers matched
tracks using a second pass over low-confidence boxes. Neither published
tracker can be evaluated faithfully with centroid-only inputs. Keep box and
confidence records when introducing detector caches. Adapt implementations
only after confirming both code and artifact licensing.

Pixel x increases to the right and y down. For a directed line A to B, side
is the sign of cross(B-A, point-A). Update the stable side only on a confirmed
observation outside the two-pixel deadband. Intersect the segment between
stable observations against the closed finite gate. Discard history older
than 0.5 seconds. The frame and timestamp in each event identify confirmation.
A camera, epoch, track, line, and frame tuple identifies each event; persist an
externally assigned epoch across process restarts if writing to durable sinks.
Repeated or stale frame ordinals yield no events. Reset clears track history
and increments the counter epoch. Reset the detector and tracker together at a
stream discontinuity. Between stable observations the path is approximated by
a chord, which can miss a curved path or invent its intersection. ID changes
start fresh evidence and may miss a crossing. The tracker gate also uses frame
ordinals, so large variable-FPS changes can affect association.

Occupancy is unknown by default. A later occupancy consumer should require an
independently known initial count, an explicit direction mapping per gate,
and complete coverage of entrances and exits. After gaps or restart, mark
occupancy unknown until reconciled. Negative balances should invalidate the
estimate. The current implementation emits crossings only.

## Frozen synthetic evaluation

The examples are generated source artifacts with no third-party footage.
Opposite directions, a four-frame observation gap, an off-gate transit, and
a scene shift exercise distinct errors. Ground truth is declared by scenario,
independent of counter outputs. Match one-to-one in direction and within
four frames (200 ms) of the declared crossing. The synthetic suite is a
regression fixture, not a held-out estimate. File hashes pin encoded instances;
the encoding may vary by OpenCV build. Peer detectors can be compared on the
same clips, and peer trackers must share the same cached detections.

## Real-video protocol

MOTChallenge exports frame-indexed text rows with track identifiers and
boxes. These describe objects and identity continuity. They do not provide
crossing events. DanceTrack provides box/identity annotations with a separate
annotation license from footage rights. Confirm footage and annotation rights
for the specific clips before download; record licenses, source URLs, hashes,
and original frame/time information separately. Do not ship third-party video
or weights in the coordination repo.

Freeze a manifest by camera, separating development from held-out clips.
Annotate crossings independently of model predictions, with direction,
timestamp, and an ambiguity flag. Use development to fix line placement rules,
time tolerance, and an acceptance threshold tied to pilot scope. On holdout,
report directional event precision/recall/F1, directional count MAE, signed
error per clip, and clip-bootstrap uncertainty when there are enough
independent clips. Use IDF1/HOTA only when box/identity labels are available.
Profile wall latency by stage, memory and decode/drop counts on the same
configuration, with process affinity and safety evidence. Investigate camera
movement, stopped objects, overlapping blobs, occlusion, and boundary jitter
before interpreting aggregate accuracy.

| Candidate | Format and rights | Decision |
| --- | --- | --- |
| [AVDL v1 on Zenodo](https://zenodo.org/records/6274296) | CC BY 4.0 according to the [data paper](https://www.mdpi.com/2306-5729/7/4/40). Numpy line-scan images and annotated matrices from 50 cameras. Published Labels.zip MD5 b26462d3518e909c8bdfd026c1bfc383; Data.zip 2.3 GB. | Potential line-scan comparison. The released line strips cannot drive the full-frame baseline. |
| [DanceTrack](https://dancetrack.github.io/) | CC BY 4.0 annotations, separate footage. Official train/val/test split 40/25/35. | Useful association stress case once footage rights are verified. No crossing labels. |
| [FE-DETRAC](https://scidm.nchc.org.tw/en/dataset/fe-detrac) | Fisheye box/track labels from 22 cameras, CC BY-NC-SA 4.0. | Research-only candidate subject to license scope. Prefer permissively licensed video for portfolio and pilots. |

Compared the public [SORT implementation](https://github.com/abewley/sort) and
[ByteTrack implementation](https://github.com/FoundationVision/ByteTrack).
No third-party tracker code or dataset archive was imported.

## Scored boxes and delivery

The recorded-video pipeline supports live OpenCV DNN inference or a local
cache validated against source bytes and frame timestamps. Following
class-aware suppression, per-class SORT and ByteTrack adapters use the same
detections and birth threshold (0.35). ByteTrack can associate lower scores
from the detector's 0.10 floor. Frame rate determines how long lost tracks
are retained. The observed box center drives geometry. The raw detector
scores are uncalibrated and can fluctuate across COCO classes, fragmenting
tracks or duplicating neighboring boxes. MOG2 remains class-agnostic.

For streams with explicit initial occupancy, simultaneous events are netted
as a group. Negative balances and timestamp discontinuities invalidate the
estimate. Occupancy is a relative estimate that assumes complete gate
coverage; missed detections, uncertain identity, and unavailable duration
information can still distort it. Local per-run sequence numbers scope
WebSocket replay to immutable output. The UI attaches no fixture media or
raw customer data to any outside service.
