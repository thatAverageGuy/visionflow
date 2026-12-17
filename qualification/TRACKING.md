# Multi-object tracking on PIE · 2026-12-18

## Data and protocol

[PIE](https://github.com/aras62/PIE) annotations are MIT-licensed (checked with
`gh api repos/aras62/PIE/license`) and the clips are public. PIE is 1920×1080,
30 FPS, from a moving vehicle in Toronto. It labels pedestrians and vehicles
with persistent ids and per-box occlusion (none, part, full).

`tools/fetch_pie_window.py` downloads only the byte range for a 30 s window
(900 frames) starting on a keyframe. It records the range, moov and clip
SHA-256 values. Windows used:

| Split | Window | Clip SHA-256 |
| --- | --- | --- |
| Development | set01/video_0002 @ 11406 | `0d66f01a…` |
| Development | set02/video_0002 @ 3362 | in `local/phase2/pie-track/*.json` |
| Validation | set06/video_0004 @ 9326 | `d2dc72c3…` |
| Validation | set06/video_0009 @ 10931 | `f7a55252…` |

The test split (set03) was never opened.

`tools/track_pie.py` runs detector, tracker and metrics in one pass with
NVDEC decode and ORT CUDA graphs. `visionflow/mot_metrics.py` implements CLEAR
MOT (MOTA, IDSW, Frag), identity metrics (IDF1, IDR, IDP) and HOTA (DetA, AssA,
DetRe, DetPr, averaged over α 0.05–0.95), with unit tests against hand-worked
cases. Truth and predictions are evaluated per class: pedestrians (COCO person)
and vehicles (car, bus, truck). Occluded truth boxes stay in the denominator.

**Label caveat.** PIE labels the pedestrians and vehicles relevant to the
driving task, not every object in view. A correct detection of an unlabelled
object counts as a false positive. MOTA is therefore negative almost
everywhere, and DetPr, IDP and HOTA are pessimistic. Recall-side numbers
(DetRe, IDR, recall by occlusion) are the trustworthy ones. Compare
configurations against each other, not against published MOT benchmarks.

## Development (set01, set02)

Detector threshold 0.1, lost buffer 30 frames, ByteTrack unless stated.

| Configuration | Clip | Class | HOTA | DetRe | AssA | IDF1 | Part-occluded recall | Full-occluded recall | Detector p50 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 640 | set01 | ped | 0.262 | 0.347 | 0.307 | 0.285 | 0.08 | 0.03 | 25 ms |
| Original 640 | set01 | veh | 0.266 | 0.491 | 0.300 | 0.314 | 0.09 | 0.00 | |
| Original 640 | set02 | ped | 0.205 | 0.460 | 0.240 | 0.199 | 0.20 | 0.17 | 22 ms |
| Original 640 | set02 | veh | 0.220 | 0.393 | 0.206 | 0.250 | 0.17 | 0.00 | |
| Tiny 416 | set01 | ped | 0.220 | 0.271 | 0.256 | 0.269 | 0.06 | 0.07 | 8 ms |
| Tiny 416 | set01 | veh | 0.241 | 0.395 | 0.285 | 0.312 | 0.02 | 0.00 | |
| Tiny 416 | set02 | ped | 0.164 | 0.287 | 0.193 | 0.152 | 0.11 | 0.07 | 8 ms |
| Tiny 416 | set02 | veh | 0.203 | 0.276 | 0.217 | 0.268 | 0.16 | 0.00 | |
| Original + tiles | set01 | ped | 0.294 | 0.533 | 0.377 | 0.268 | 0.28 | 0.06 | 76 ms |
| Original + tiles | set01 | veh | 0.192 | 0.589 | 0.230 | 0.168 | 0.20 | 0.00 | |
| Original + tiles | set02 | ped | 0.182 | 0.605 | 0.250 | 0.140 | 0.44 | 0.29 | 79 ms |
| Original + tiles | set02 | veh | 0.185 | 0.488 | 0.167 | 0.174 | 0.21 | 0.00 | |

Other development findings:

- SORT and ByteTrack were within 0.01 mean HOTA (0.237 vs 0.238).
- Lost buffer 90 vs 30 frames changed nothing material.
- Identity survival across a labelled occlusion span is low: on set01 the
  original model kept the same id across 17 of 52 bracketed spans.
- Tiling (full frame plus four 60% crops, class-aware NMS) is the only change
  that moved occlusion recall: partly occluded pedestrians 0.08 → 0.28 and
  0.20 → 0.45. It also adds many unlabelled detections and costs about 3× in
  detector time, so mean HOTA fell (0.238 → 0.213).

## Frozen before validation

[tracking-frozen.json](tracking-frozen.json), commit `351c7aa`. The primary
configuration is original YOLOX 640, threshold 0.1, ByteTrack, lost buffer 30,
full frame. Tiny and tiled were declared as secondary configurations before
any validation clip was run.

## Validation (set06)

Run once per configuration, after freezing. ByteTrack, lost buffer 30.

| Configuration | Clip | Class | HOTA | DetRe | AssA | IDF1 | Visible recall | Part-occluded recall | Full-occluded recall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original 640 (primary)** | video_0004 | ped | 0.104 | 0.167 | 0.103 | 0.158 | 0.38 | 0.16 | 0.01 |
| **Original 640 (primary)** | video_0004 | veh | 0.471 | 0.787 | 0.725 | 0.509 | 0.94 | 0.46 | n/a |
| **Original 640 (primary)** | video_0009 | ped | 0.117 | 0.169 | 0.158 | 0.088 | 0.31 | 0.06 | 0.01 |
| **Original 640 (primary)** | video_0009 | veh | 0.400 | 0.687 | 0.739 | 0.379 | 0.95 | 0.21 | n/a |
| Tiny 416 | video_0004 | ped | 0.081 | 0.097 | 0.092 | 0.145 | 0.19 | 0.14 | 0.00 |
| Tiny 416 | video_0004 | veh | 0.465 | 0.686 | 0.635 | 0.534 | 0.83 | 0.27 | n/a |
| Tiny 416 | video_0009 | ped | 0.102 | 0.101 | 0.147 | 0.082 | 0.20 | 0.03 | 0.01 |
| Tiny 416 | video_0009 | veh | 0.346 | 0.613 | 0.559 | 0.336 | 0.88 | 0.13 | n/a |
| Original + tiles | video_0004 | ped | 0.130 | 0.347 | 0.113 | 0.122 | 0.72 | 0.38 | 0.01 |
| Original + tiles | video_0004 | veh | 0.367 | 0.865 | 0.685 | 0.352 | 1.00 | 0.63 | n/a |
| Original + tiles | video_0009 | ped | 0.124 | 0.427 | 0.106 | 0.088 | 0.74 | 0.24 | 0.09 |
| Original + tiles | video_0009 | veh | 0.317 | 0.728 | 0.638 | 0.282 | 1.00 | 0.35 | n/a |

Mean validation HOTA: primary 0.273, Tiny 0.249, tiled 0.235. The primary
stays first, as it was on development (0.238). Raw reports are in
`local/phase2/pie-track/eval/val-*/report.json`.

## What this means

- **Vehicles track well enough to count.** The primary configuration found
  94–95% of visible vehicle boxes, and association was strong (AssA 0.73–0.74,
  4 or fewer id switches per 30 s window). This matches the earlier crossing
  results.
- **Pedestrians at driving-scene distances do not.** On validation the
  primary configuration found only 31–38% of visible pedestrian boxes, against
  61–75% on development. The set06 pedestrians are smaller and farther away.
  This is a detector-scale problem, not a tracker problem.
- **Tiling fixes most of the scale gap but costs precision and speed.** Visible
  pedestrian recall rose to 0.72–0.74 and partly occluded recall roughly
  doubled. It also added many unlabelled detections, more id switches (77–87
  vs 26–31) and 3× detector time. Use it where missing a person costs more than
  a false alarm, such as safety zones, and not for counting.
- **Full occlusion is not handled.** Recall on fully occluded boxes is at most
  0.09 in every configuration. Ids survive a labelled occlusion span only
  9–35% of the time. The tracker extrapolates through short gaps (lost buffer),
  but nothing re-identifies a person who reappears. An appearance embedding
  (the same piece cross-camera re-ID needs) is the next step.
- **Tiny is a speed point for vehicles only.** It is about 3× faster and costs
  little on vehicles (mean HOTA 0.41 vs 0.44 on validation). It loses half of the
  pedestrian recall.

## Trajectories

The product path now writes `tracks.jsonl` (`72fcc36`). Each line is one frame
with every live track's id, class, confidence, reference point and box, keyed by
camera and epoch. `track_pie.py` writes the same shape per tracker. These files
are the input for path heatmaps, speed estimates and origin–destination counts.
None of those analytics is qualified yet.

## Reproduce

```sh
export LD_LIBRARY_PATH=<site-packages>/nvidia/cudnn/lib   # nvidia-cudnn-cu13 9.15.1.9
P=/tmp/visionflow-ort-gpu/bin/python
$P -m tools.fetch_pie_window set06/video_0004 9326 900 local/phase2/pie-track
$P -m tools.guard_gpu --no-thermal-stops --seconds 900 $P -m tools.track_pie \
  local/phase2/pie-track/set06-video_0004-9326.json local/production-corpus/pie/annotations.zip \
  local/phase2/pie-track/eval/val-set06-video_0004-9326-original \
  --weights <models>/yolox-fp32.onnx --input-size 640 [--tiles]
```

## Addendum: input size as the pedestrian range fix · 2026-12-18

The 640-pixel YOLOX ONNX graph was re-dimensioned to 960 and 1280 inputs (the
graph has no shape-dependent constants; box decoding happens in Python). These
were tuned on development only. A 960 "range mode" was frozen in
[tracking-frozen.json](tracking-frozen.json) at `b0d2d07`, before any
validation run.

| Input | Dev mean HOTA | Dev visible-ped recall | Detector p50 |
| --- | ---: | ---: | ---: |
| 640 | 0.238 | 0.61–0.75 | 25 ms |
| 960 | 0.235 | 0.87–0.91 | 50 ms |
| 1280 | 0.225 | 0.92–0.94 | 82 ms |
| 640 + tiles | 0.213 | 0.90–0.92 | 76–79 ms |

Validation, ByteTrack, run once:

| Config | Clip | Ped HOTA | Ped visible recall | Ped part-occl. recall | Veh HOTA | Veh visible recall | IDSW ped/veh |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 640 (primary) | video_0004 | 0.104 | 0.38 | 0.16 | 0.471 | 0.94 | 26 / 3 |
| 960 (range) | video_0004 | 0.124 | 0.63 | 0.28 | 0.407 | 0.99 | 49 / 6 |
| 640 (primary) | video_0009 | 0.117 | 0.31 | 0.06 | 0.400 | 0.95 | 31 / 4 |
| 960 (range) | video_0009 | 0.128 | 0.62 | 0.20 | 0.367 | 0.99 | 79 / 7 |

960 roughly doubles distant-pedestrian recall at 2× detector cost, which is
cheaper than tiling. Pedestrian HOTA rises a little, but vehicle HOTA falls,
because the extra detections are partly unlabelled. **Recommendation:** use
640 for vehicle counting and 960 where people at range matter. Tiling is now
dominated and is kept only for comparison. Pedestrian identity is still weak:
id switches double, and full occlusion remains unsolved.

## Addendum: appearance re-association of lost tracks · 2026-12-18

`visionflow/relink.py` (`363ae17`). When the tracker issues a new id, the
module compares it with ids of the same class lost within the last 90 frames.
A candidate must lie within 4 box sizes (the radius grows with the gap) and
have a Bhattacharyya distance of 0.25 or less between colour signatures. The
signature is an HSV 16×8 histogram of the trimmed box, averaged over its last
8 samples. A match inherits the old id. If both the original and the aliased
id are live together, the alias is undone. The module only looks at past
frames, so it runs online. The settings were tuned on development and frozen
before validation.

| Clip | Class | HOTA base → relink | AssA base → relink | Id kept across occlusion |
| --- | --- | --- | --- | --- |
| dev set01 | ped | 0.262 → 0.295 | 0.307 → 0.387 | 16 → 25 of 52 |
| dev set01 | veh | 0.266 → 0.267 | 0.300 → 0.302 | 1 → 3 of 21 |
| dev set02 | ped | 0.205 → 0.207 | 0.240 → 0.246 | 6 → 8 of 32 |
| dev set02 | veh | 0.220 → 0.249 | 0.206 → 0.258 | 2 → 6 of 19 |
| val video_0004 | ped | 0.104 → 0.105 | 0.103 → 0.105 | 5 → 7 of 21 |
| val video_0004 | veh | 0.471 → 0.471 | unchanged | none bracketed |
| val video_0009 | ped | 0.117 → 0.118 | 0.158 → 0.159 | 9 → 9 of 35 |
| val video_0009 | veh | 0.400 → 0.400 | unchanged | 1 → 1 of 3 |

Development improved by 0.017 mean HOTA, and no class or clip got worse. On
validation the effect was negligible. With the 640 detector, the set06
pedestrians are rarely detected (31–38%), so there are few lost-and-found
tracks to join, and the set06 vehicles were seldom occluded. An earlier
threshold of 0.35 merged different same-coloured cars, which is why 0.25
was chosen. The result: the relinker is safe, but its benefit is not yet
shown on held-out data. It stays opt-in. A learned re-ID embedding and a
detector with higher recall (960 range mode) are the next things to test.

### Range mode with re-association (frozen at `ad069dd`)

Development: 960 alone 0.235 → 960 + relink 0.240 mean HOTA. Validation, run once:

| Clip | Ped HOTA 960 → +relink | Veh HOTA 960 → +relink | Ped id survival |
| --- | --- | --- | --- |
| video_0004 | 0.124 → 0.124 | 0.407 → 0.400 | 1 → 2 of 28 |
| video_0009 | 0.128 → 0.131 | 0.367 → 0.367 | 10 → 12 of 82 |

The effect is again within noise. Conclusion: a colour-histogram signature is
too weak to re-identify PIE pedestrians after occlusion. A learned re-ID
embedding is the next step. Set06 has now been used for three frozen
configuration families. It should not drive further tuning: the next
held-out check needs set05 or new windows.
