# VisionFlow vehicle association qualification · 2026-12-17

Engineering branch `codex/vehicle-quality`, local commit `6260172` in
`~/Desktop/visionflow`. The vehicle-only follow-up passed its exploratory
screen on two new cameras. The earlier broader accuracy result remains
part of the evidence, and a larger pilot is still unqualified.

## Method

On the original street development clip, class-separated SORT produced
seven crossings against two labels. The grouped variant produced two
crossings, one within tolerance. Class grouping shares tracker state
among car, bus and truck hypotheses after cross-class NMS. It emits the
coarse enclosed-vehicle category 80. The previous default is preserved.
A separate crossing timestamp now estimates the finite-line intersection
between stable observations, while the existing timestamp identifies
confirmation.

The fresh labels and gate geometry were committed at `1b05909` before
prediction, and the protocol at `099b32e` before scoring. Common detector
boxes, 2 px deadband, and ±0.6 s tolerance were used. Two licensed camera
excerpts totaled 88 frames at 5 FPS and 480×270. The night clip's 28 frames
end before the pan. The original sources and rights are:
[Maximilian Schönherr, Cars Passing by at Night, CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Cars_Passing_by_at_Night.webm)
and [Sounds of Changes, Traffic on a cobbled street, CC BY 3.0](https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm).
Crossings were annotated by one reviewer. The study has no identity
labels or IDF1/HOTA estimates.

## Fresh holdout

| Configuration | TP | FP | FN | Precision | Recall | F1 | Signed count error | Directional count MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOG2/centroid | 0 | 0 | 3 | undefined | 0 | 0 | −3 | 0.75 |
| Class-separated SORT and ByteTrack, each | 3 | 3 | 0 | 0.50 | 1.00 | 0.667 | +3 | 0.75 |
| Grouped SORT and ByteTrack, each | 3 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0 | 0 |

Both grouped candidates passed F1 ≥0.80 and directional MAE ≤0.50.
The two leftbound daylight crossings generated five hits under class-separated
tracking, with one duplicated car/truck pair and one car/bus/truck triple.
Grouping reduced these to two hits and retained the single rightbound
night crossing. Directional F1 for negative-to-positive improved from
0.571 to 1.00 (2 labels). Positive-to-negative remained 1.00 (1 label).
Using interpolated timestamps made no event match change. Two-camera
bootstrap F1 intervals are 0.571–1.00 for class-separated tracking and
1.00–1.00 for grouped tracking. Three events provide no useful lower bound
for field accuracy. Overlap between different physical vehicles, persistent
occlusion, and performance at other gate placements remain open.

## Reproduction and resources

37 tests passed with one upstream Starlette deprecation warning. Verification
found process-global offsets in third-party track IDs. The adapter now assigns
stream-local IDs and expires inactive mappings. Frozen metrics were
unchanged, and the independently run CLI exported the exact same two
daylight events as scoring. The annotated H.264 clip has 60 frames.

All 88 frames decoded on one efficiency core (CPU 8) of the i5-13420H.
YOLOX plus decode measured 0.72 FPS on the night excerpt and 0.82 FPS
on daylight. Detector peak RSS was 136,048 KiB and peak package temperature
was 47°C. Throttle counter stayed at 1 and GPU stayed suspended.
Class-separated versus grouped SORT median tracking latency was
1.52 vs 1.16 ms. Cache/filter latency rose from 0.033 to 0.088 ms.
The profile precedes the ID normalization fix and represents one serial
replay. Detector inference remains the dominant runtime cost.

See `VEHICLE_QUALITY.md` for source hashes and exact commands. Raw evidence
and the annotated clip remain in the local engineering repo. The SHA-256 of
`local/vehicle-evidence.sha256` is
`3595bf43c5e5bad56848cb7cb3c392ccdba4ad40474e52991d2c0c70a88f54d7`.
Retain opt-in grouped tracking for aggregate vehicle counting. Further pilot
qualification needs independently reviewed, longer clips across more cameras.
