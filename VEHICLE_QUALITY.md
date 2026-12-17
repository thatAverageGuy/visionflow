# Vehicle association qualification

On the original street camera, tracking each COCO class separately allowed
overlapping car, bus and truck hypotheses to produce independent tracks.
Cross-class NMS alone could then switch the surviving class and strand the
existing track. The opt-in `group_enclosed_vehicles` policy suppresses
overlapping car/bus/truck hypotheses at IoU 0.60 and associates the surviving
boxes under an explicit coarse category (80, enclosed road vehicle). Bicycles,
motorcycles and pedestrians keep their own categories. The coarse category
does not report a car/bus/truck subtype. Vehicle adjacency can still cause
suppression errors, and there is no appearance or identity recognition.

JSONL now includes `crossing_time`, an estimate interpolated between the
stable observations that bracket a finite-line crossing. Existing `time`
and `frame` identify confirmation. An estimated crossing timestamp cannot
resolve a split identity, curved path, or an occlusion without a usable
observation on each side.

## Frozen protocol

The original suite is development data for this round. The primary
comparison is class-separated SORT versus grouped SORT, on the same cached
YOLOX boxes. Both use confirmation timestamps, the existing 2 px deadband
and 0.6 s matching tolerance. ByteTrack and the motion baseline are included
for context. Interpolated time is a secondary paired analysis across all
methods. The exploratory screen stays at F1 ≥0.80 and directional count
MAE ≤0.50. Two short cameras are inadequate for pilot qualification even
if this screen is met.

The fresh camera labels were placed on frame contact sheets before detector
predictions. The night excerpt stops before the camera pan. For inspection,
a brightened contact sheet helped locate the fixed gate. Inference used
the unbrightened clip.

| Clip | Source | Author and license |
| --- | --- | --- |
| night | [Cars Passing by at Night](https://commons.wikimedia.org/wiki/File:Cars_Passing_by_at_Night.webm) | Maximilian Schönherr, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| cobble | [Traffic on a cobbled street – soundscape](https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm) | Sounds of Changes, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |

Both clips were resized to 480×270 and sampled at 5 FPS without audio.
The local source and model hashes are recorded in `vehicle-assets.sha256`.
There are no identity labels in the excerpts and no IDF1/HOTA claim.
