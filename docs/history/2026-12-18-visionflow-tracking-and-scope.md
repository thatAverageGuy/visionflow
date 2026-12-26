# VisionFlow overnight: general counting, tracking, scheduling · 2026-12-18

Agent: Claude Code (active writer). Engineering checkout `~/Desktop/visionflow-phase2`,
branch `codex/phase2-performance`, head `a488d6d`, clean, 95 tests pass
(`/tmp/visionflow-env/bin/python -m pytest -q`). Local only, never pushed.
The owner widened scope to general counting and tracking of people and vehicles,
with tracking, occlusion, trajectories and single- and multi-camera operation.
The owner removed temperature limits; temperatures were still logged.

## Done

| Item | Commit | Result |
| --- | --- | --- |
| GPU-side scaling in decode | `2f7d76e` | Tiny 102.5 FPS headless; 4 cameras 145–152 FPS total, zero drops |
| MOT metrics (CLEAR, IDF1, HOTA) and PIE harness | `f37dfe0` | Unit-tested; evaluates per class with occlusion breakdown |
| Scheduling ablation, measurement clock with stride | (in `2428dbc` series) | Ottawa: stride 4 and adaptive 5 Hz keep 7/7 events at 25% and 5% of calls; Tokyo needs full cadence (5 Hz F1 0.53 vs full) |
| Tiled detection option | `bcc0584` | Raises occlusion recall, lowers HOTA, 3× cost; opt-in |
| Frozen tracking config before validation | `351c7aa` | Original YOLOX 640, ByteTrack, lost buffer 30 |
| PIE validation (set06, 2 × 30 s windows) | `e657b17` | Vehicles HOTA 0.40–0.47, 94–95% visible recall; pedestrians HOTA 0.10–0.12, 31–38% visible recall; full occlusion ≤0.09 |
| Trajectory export `tracks.jsonl` | `72fcc36` | On by default for service box-tracking jobs |
| FP16 ORT | `2b911c5` | Events identical, 25–30% slower; rejected |
| Crowd zone and line chatter study (Tokyo) | `2b911c5` | 32–55% of track-line pairs cross more than once; crowd counting not offered |
| Capability map, multi-camera and re-ID design | `2b911c5` | qualification/CAPABILITIES.md |
| Review packet documented | `a6611f3` | 8 source-only windows in `local/phase2/review-packet` |
| Case study and offering | `ad63deb` | Vehicle counting and tracking audit, 1–4 cameras per GPU host |

PIE set03 (test) was never opened. PIE labels are not exhaustive, so MOTA and
precision-side metrics are pessimistic; recall-side numbers are the reliable ones.

## Evidence (local, hashes only)

- PIE clips: set06/video_0004@9326 `d2dc72c3…`, set06/video_0009@10931 `f7a55252…`, set01 `0d66f01a…`.
- FP16 ledger `ec86dd732d0d99b4…`; demo ledger `4b43974fb0f3d59e…`; Tokyo chatter ledger `243f550dddcb67f7…`; review manifest `60aafc7dd4b131df…`.
- Reports: `local/phase2/pie-track/eval/*/report.json`, `local/phase2/schedule/*-v2/report.json`.

## Not done and why

- **Two-person independent event review.** No human is available. An AI review was done instead (see the update below), and it does not meet the requirement.
- **Cross-camera re-ID.** Designed only. No licensed multi-camera identity data is local, and the ~650 KB/s link rules out WILDTRACK or AI City.
- **TensorRT FP16 and RT-DETRv2 export.** The libraries are too large for the link; eager RT-DETRv2 is not viable (~31 ms CPU preprocessing).
- **Production qualification.** Still open: no admitted test corpus, and no review.

## Next actions (revised after learned re-ID, engineering `94d4542`)

1. Done: public fixed-camera evaluation against MOTChallenge ground truth (see update below). Next: vehicle counting against ground truth (UA-DETRAC-class data, if a small subset can be fetched).
2. Cross-camera re-ID: the embedding now exists; it needs an overlapping multi-camera dataset small enough for the link.
3. Crowd counting: foot-point reference, zone hysteresis, and a labelled fixed crowd clip.
4. Owner decides when to push the engineering repo to a private remote. Commits keep their true dates.

Done since the first list: range mode (item 2), appearance and learned re-association (item 3). Item 1 (two-person review) is replaced by AI review by owner decision.

## Update: AI event review (engineering `a488d6d`)

The owner said there is no human reviewer and asked Claude to do the review.
Claude labelled the full 20 s Ottawa clip frame by frame from the source,
without the model output displayed. It was not fully blind, because Claude had
already seen the model's event count. The counter matched all 7 crossings in
count and direction, with no false or missed events. Its times are a median
0.45 s later (range 0.24–0.68 s) because it anchors on the box centre, while
reviewers use bottom-centre; the model's own boxes confirm this. Tokyo was
rejected: it is an edited montage with hard cuts at 12.5, 30.7, 36.2, 39.1,
45.8, 49.4, 52.0 and 54.4 s, which also confounds the earlier crowd chatter
numbers. These labels are **AI-reviewed, not human-qualified**. They do not
meet the 400-event, two-person entrance requirement. See
`qualification/AI-REVIEW.md` and `qualification/labels/ottawa-ai-review.csv`.

Follow-up: a new `anchor: "bottom"` option puts all 7 Ottawa crossings within
0.15 s of the AI labels; the centre anchor lagged by 0.24–0.68 s (ledger
`0e2904d7c328ceff…`). Recommended for vehicle gates. 96 tests pass.

## Update: range mode, re-association, footage search (engineering `310c119`, 99 tests)

- **960-pixel range mode.** Frozen at `b0d2d07` before validation. Validation
  pedestrian visible recall rose from 0.31–0.38 to 0.62–0.63 and partly
  occluded recall from 0.06–0.16 to 0.20–0.28. Detector time doubled, and
  vehicle HOTA fell slightly (0.47/0.40 → 0.41/0.37). Use 640 for vehicles
  and 960 for people at range. It replaces tiling as the recall mode.
- **Appearance re-association (`relink.py`).** Frozen at `363ae17`. On
  development, mean HOTA rose from 0.238 to 0.255 and identity survival across
  occlusion rose 1.3–6×. On validation it made no measurable difference
  (HOTA ±0.001), so it stays opt-in.
- **Footage search.** Montreal and two CC BY-SA Chicago clips (Jane Byrne
  Interchange, Lake Shore Drive) all have camera motion, so none can be
  labelled for gate events. More AI review needs fixed-camera footage, which the
  owner will source.
- The engineering repository stays local with true commit dates, by owner
  instruction.
- **960 + relink** (frozen at `ad069dd`, engineering `d011fcb`). Development
  mean HOTA rose from 0.235 to 0.240. Validation changed by no more than
  ±0.007, which is within noise. Colour-histogram re-identification is too
  weak for this data, and a learned embedding is next. Set06 has now been
  reused three times; the next held-out check should use set05 or new windows.
- **Learned re-ID (OSNet-AIN x1.0)**, engineering `698ebae`. The owner accepted
  research-trained weights for showcase use. People are matched with OSNet and
  vehicles with the colour signature. The configurations were frozen before
  two fresh, never-used set06 windows were run. Pedestrian identity kept across
  full occlusion went from 3 of 21 spans to 10 of 21, IDF1 rose, and
  fragmented tracks halved. HOTA was mixed (+0.013 and −0.015). An earlier
  set05 window was inconclusive (only 4 pedestrians). The weights' licence
  status is recorded in TRACKING.md.

## Update: fixed-camera evaluation against human ground truth (engineering `c3824d8`, 101 tests)

The owner had no footage, so public MOTChallenge static-camera sequences were
used: MOT15 TUD-Stadtmitte, PETS09-S2L1, Venice-2 and ADL-Rundle-6, plus MOT20-01.
They are CC BY-NC-SA 3.0, which the owner accepted for the showcase. Only these
sequences were fetched (520 MB), by HTTP range requests (`tools/remote_zip.py`).
`tools/track_mot.py` scores tracking, line counting and zone occupancy against
the ground-truth tracks.

The protocol was frozen first: synthetic centre lines and a centre zone. TUD
and PETS were used for development, which set crossing confirmation to 3 frames
and rejected a wide deadband. Venice-2, ADL-Rundle-6 and MOT20-01 were each run
once as held-out tests.

- **Sparse scenes:** 22 of 25 true crossings counted, with 27 predicted. Timing
  was within 0.06 s, and occupancy error was 1.1–2.4 people.
- **Dense crowd (MOT20-01):** 10 of 26 crossings at 640 input and 16 of 26 at
  960. Occupancy was undercounted by 63% and 32%.
- **Horizon-placed lines:** horizontal lines that fell on the horizon drew
  jitter and counted unlabelled distant people. Rule: counting lines must cross
  the near walking area.
- **OSNet relink:** IDF1 rose by 0.014 and 0.028, and fragments fell by about
  40%. HOTA was flat.

This is the first VisionFlow counting result against human-made labels. It is
not a client-site qualification, because the lines are synthetic and the data
is non-commercial. Full detail: qualification/MOT-EVAL.md.
