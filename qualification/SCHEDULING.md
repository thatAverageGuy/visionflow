# Inference scheduling ablation · 2026-12-18

`tools/schedule_ablation.py` runs every policy with the same YOLOX original
(640, ORT CUDA graph), SORT, NVDEC decode and gates. Without independent
labels, the reference is the full-cadence event stream (tolerance 0.5 s,
same gate and direction), so scores measure what scheduling **loses**.
Ottawa is also scored against its three exploratory labels (0–9.5 s).

## Root cause of the earlier "stride returns zero events"

On skipped frames the pipeline fed the tracker an empty detection set. SORT
counted those as misses, so with `minimum_consecutive_frames=2` no track ever
confirmed under any stride, and no crossings were counted. The existing
`adaptive_measurement_clock` advances the tracker only on sampled frames. It
is now also allowed with a fixed stride. Every reduced-cadence policy below
needs it. Without it, stride 2–4 produced zero events on both cameras.

## Ottawa (vehicles, 1080p ~60 FPS, 20 s, sparse traffic)

| Policy | Detector frames | Pipeline FPS | Events | F1 vs full | F1 vs 3 labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| full | 100% | 39.9 | 7 | 1.000 | 1.000 |
| stride 4 + clock | 25% | 76.3 | 7 | 1.000 | 1.000 |
| adaptive 5 Hz + clock | 5% | 84.7 | 7 | 1.000 | 1.000 |
| budget-only 5 Hz + clock (no gate/motion priority) | 4% | 84.1 | 6 | 0.923 | 0.400 |

Adaptive admission at 5 Hz (heartbeat 0.4 s, plus gate-proximity and motion
priority) matched full cadence with detection on 5% of frames. Removing the
priority signals lost one crossing and two of the three labelled ones.
Pipeline FPS plateaus near 85 because 1080p decode and host work dominate once
detection is rare.

## Tokyo Shibuya (people, 1080p 25 FPS, 58 s, dense crowd, some camera motion)

| Policy | Detector frames | FPS | Events | F1 vs full |
| --- | ---: | ---: | ---: | ---: |
| full | 100% | 35.5 | 757 | 1.000 |
| stride 2 + clock | 50% | 56.9 | 522 | 0.783 |
| stride 4 + clock | 25% | 78.9 | 381 | 0.631 |
| adaptive 15 Hz + clock | 41% | 49.1 | 586 | 0.832 |
| adaptive 5 Hz + clock | 17% | 69.2 | 316 | 0.529 |
| budget-only 15 Hz + clock | 10% | 77.9 | 192 | 0.400 |

In a dense crowd the gate is almost always busy, so adaptive admission spends
most of its budget and still diverges from full cadence. The 757 full-cadence
events are unvalidated. Crowds near a gate cause track fragmentation and
repeated counts, and camera motion invalidates fixed gates for part of the
clip.

## Conclusion

Scheduling is scene-dependent. For sparse traffic, adaptive admission with the
measurement clock is a strong capacity lever (20× fewer detector calls with no
loss on this clip). For dense pedestrian scenes, keep full cadence. Gate and
motion priority are essential: budget-only admission is consistently worst.
Per-site selection should use a labelled site sample. Raw events:
`local/phase2/schedule/{ottawa,tokyo}-v2/`.
