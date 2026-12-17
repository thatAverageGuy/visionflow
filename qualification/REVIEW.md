# Blind crossing review packet

Use the rights ledger and original source files in `local/production-corpus`.
Verify the source hashes before opening them. Keep reviews in separate copies
of [the CSV template](review-template.csv). Record the video presentation
timestamp relative to its first decoded frame. Use frame stepping at native
cadence when a crossing is hard to place. Use bottom-center of the visible
box consistently, or mark the crossing ambiguous if that anchor cannot be
judged. For each gate, inspect the entire assigned interval for eligible events.

| Source | Review status | Next review action |
| --- | --- | --- |
| Ottawa, 1920×1080, approximately 59.94 FPS | Previously exposed. Ledger gate and exploratory 0–9.5 s interval are frozen. | Reannotate native frames using gate `approach`, ordered endpoints (64, 518.4) and (851.2, 518.4). Below the gate is the positive side in image coordinates. |
| Montreal, 1920×1080, approximately 29.97 FPS | Development. No accepted gate. | Select a finite line through clearly visible lanes before inference. Record native endpoints and review the full stable-camera interval. |
| Tokyo, 1920×1080, 25 FPS | Development. No accepted gate. | Select a pedestrian line with usable visibility. Record exclusions for periods with significant camera motion or unclear anchors. |

Primary reviewer returns one row per event and a separate note listing all
reviewed time intervals, including intervals with zero events. Freeze the
scope, line endpoints, classes and exclusions before viewing predictions.
Use `negative_to_positive` or `positive_to_negative` in the direction column.
For a gate from A to B, positive is the side where cross(B−A, P−A) is positive
in native pixel coordinates. Record a short reason for each ambiguity.

The second reviewer receives source-only windows stratified by camera,
class, direction and condition. Include at least 20% of candidate events and
negative windows. Keep the primary rows and model output hidden during this
review. Preserve the two originals and log adjudication separately. Assign
new camera and recording groups to untouched test before giving material to
reviewers, keep the test labels under independent custody, and open the
locked test only after model and settings are frozen.

The frozen entrance requirements remain 400 reviewed events overall,
120 test events, at least 40 test events per primary class, six distinct
test camera groups and the second-review requirement. The sources here
provide a starting packet for human review. No review has been recorded.
