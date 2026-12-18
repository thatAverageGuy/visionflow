# Fixed-camera evaluation against MOTChallenge ground truth · 2026-12-18

The owner had no fixed-camera footage, so this evaluation uses public
MOTChallenge sequences filmed from static cameras. MOTChallenge labels every
pedestrian with a persistent identity, and that makes this the first
VisionFlow counting check against **human-made ground truth**. Earlier counting
checks relied on AI review.

## Data and licence

- **MOT15 train:** TUD-Stadtmitte, PETS09-S2L1, Venice-2 and ADL-Rundle-6.
- **MOT20 train:** MOT20-01, a dense indoor crowd.
- **Licence:** CC BY-NC-SA 3.0, which is non-commercial. The owner accepted this
  for the showcase.
- **Download:** `tools/remote_zip.py` pulls only these sequences from the
  multi-GB archives with HTTP range requests, 520 MB in total. The data stays
  under `local/phase2/mot15` and `local/phase2/mot20`.

## Protocol

The protocol was frozen in `tracking-frozen.json` (`addendum_mot_2026-12-18`,
commits `a295841` and `c4f8d80`).

- **Lines:** a horizontal and a vertical line through the image centre, and a
  centre zone covering the middle half of each axis. Each point is the bottom
  of a box. This rule was fixed before any frame was viewed. The lines are
  synthetic; no site operator chose them.
- **Counting truth:** derived from the ground-truth trajectories with
  `derive_crossings`. A predicted event counts as matched when it is on the
  same line, in the same direction, and within 1.0 s.
- **Dev and test split:** TUD-Stadtmitte and PETS09-S2L1 were used for
  development. Venice-2, ADL-Rundle-6 and MOT20-01 were held out and run once
  with the frozen settings.
- **Dev findings:**
  - Crossing confirmation was set to 3 observed frames, because it cut
    jitter-driven extra counts on TUD from 17 to 7.
  - The deadband was rejected. Beyond about 2 px, the counter's 0.5 s side
    memory expires while a slow walker is still inside the band. At 7 FPS on
    PETS, matched crossings fell from 48 to 1. This is a real product
    interaction, now documented.

## Results: counting configuration (640 input, confirm 3)

| Sequence | Split | Vertical line: matched / truth (predicted) | Horizontal line: matched / truth (predicted) | Timing offset | Zone occupancy MAE (mean people) |
| --- | --- | --- | --- | --- | --- |
| TUD-Stadtmitte | dev | 2/2 (2) | 2/2 (9) | ±0.15 s | 0.22 (3.6) |
| PETS09-S2L1 | dev | 29/31 (30) | 18/32 (18) | ≤0.08 s | 0.25 (3.0) |
| Venice-2 | test | **10/12 (13)** | 0/0 (59) | ≤0.04 s | 2.39 (7.0) |
| ADL-Rundle-6 | test | **12/13 (14)** | 0/0 (8) | ≤0.03 s | 1.07 (3.1) |
| MOT20-01 (dense crowd) | test | **10/26 (10)** | 0/0 (0) | ≤0.06 s | 13.8 (22.0) |
| MOT20-01, 960 range mode | test | 16/26 (17) | 0/0 (6) | ≤0.03 s | 7.05 (22.0) |

Tracking metrics on the test sequences (primary configuration, 640):

| Sequence | HOTA | AssA | IDF1 | MOTA | Hybrid OSNet relink IDF1 | 960 range HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Venice-2 | 0.359 | 0.357 | 0.479 | 0.151 | 0.493 | 0.319 |
| ADL-Rundle-6 | 0.371 | 0.345 | 0.445 | 0.281 | 0.473 | 0.375 |
| MOT20-01 | 0.350 | 0.368 | 0.420 | 0.406 | 0.410 | 0.413 |

These are not challenge-leaderboard numbers. The detector is generic COCO
YOLOX with no MOT training, and the challenge's own evaluation filters are not
applied.

## Reading

- **Sparse to moderate scenes, line through the walking area.** On the
  held-out sequences, 22 of 25 true crossings were counted, with 27 events
  predicted. Crossing times landed within 0.06 s. Mean occupancy error was
  1.1–2.4 people. This is the measured basis for offering pedestrian line counting
  on sparse fixed cameras.
- **Horizontal lines placed on the horizon.** In Venice-2 and ADL-Rundle-6, the
  synthetic horizontal line runs along the far pavement. Distant pedestrians'
  feet jitter across it, and the ground truth does not label several of those
  people (checked visually on Venice-2 frame 300). The 59 and 8 unmatched events
  are partly real counts of unlabelled people and partly jitter. Either way, a
  counting line must cross the near walking area, not the horizon. That is a
  deployment rule, and it now goes into the setup guidance.
- **Dense crowd.** In MOT20-01, 640 input found only 10 of 26 crossings and
  undercounted occupancy by about 63%. The 960 range mode raised these to 16 of
  26 and a 32% undercount, at twice the detector cost. Crowd counting stays off
  the offer, as before.
- **OSNet relink.** IDF1 rose on Venice-2 and ADL-Rundle-6 (+0.014 and +0.028)
  and fragments fell by about 40%. HOTA was flat or slightly down, matching
  the PIE result.
- **Bottom anchor.** Crossing times on human-made ground truth sit within
  ±0.06 s on the test sequences, which confirms the anchor change made after
  the Ottawa AI review.

## Reproduce

```
python -m tools.remote_zip https://motchallenge.net/data/MOT15.zip extract MOT15/train/Venice-2/ local/phase2/mot15
python -m tools.track_mot local/phase2/mot15/MOT15/train/Venice-2 out/Venice-2 --weights yolox-fp32.onnx --confirm 3
```

Raw reports and events are in `local/phase2/mot-eval/{dev,test}`.
