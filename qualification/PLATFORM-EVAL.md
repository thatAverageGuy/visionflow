# Platform evaluation · 2026-12-26

Marks were set before each run. Failures stay in the tables. Protocols:
[vehicle-frozen.json](vehicle-frozen.json) (committed before any output, amended
once for contradictory labels before scoring that clip) and
[rules-frozen.json](rules-frozen.json).

## Summary

| Milestone | Test | Result |
| --- | --- | --- |
| 1. One engine | Same clip gives identical events live and recorded | Pass |
| 1. One engine | One model setup meets the accuracy mark on both unseen vehicle clips | **Fail**: one of two clips |
| 1. One engine | The same setup meets the speed target on the graphics card | Main model **failed** 0 of 3 with the machine busy, passed 3 of 3 on a quieter machine |
| 2. Live cameras | Two 720p cameras, 25 FPS, 99% processed, p95 commit 300 ms, reconnect 5 s, no saved event lost | Pass with motion detection. With the neural detector: small model passes 3 of 3, main model **failed** 3 of 3 busy, passed 3 of 3 quieter |
| 3. Rules | Every kind finds 80% of expected alerts and is silent in 90% of quiet places | **Fail**: two of five kinds pass |
| 3. Rules | Every alert opens its evidence | Pass: 14 of 14 in one live session |
| 4. Accuracy reports | Report matches the evaluation tools | Pass: 41 of 41 stored runs |
| 4. Accuracy reports | Flags the two horizon lines and the dense crowd | Pass, but not through the check meant for horizons |

## Vehicle counting

Shipped settings, both centre lines pooled, events matched within 1 s. Mark: 80%
of real crossings found and 80% of reports correct. Ranges are 95% Wilson.

| Clip | Model | Found | Correct | Result | HOTA | Identity switches |
| --- | --- | --- | --- | --- | --- | --- |
| AICC22 (US junction, 20 s) | YOLOX 640 | 17/18 (74–99%) | 17/21 (60–92%) | Pass | 0.557 | 0 |
| AICC22 | Tiny 416 | 17/18 (74–99%) | 17/19 (69–97%) | Pass | 0.437 | 6 |
| VNTraffic (Hanoi junction, 17 s) | YOLOX 640 | 22/23 (79–99%) | 22/29 (58–88%) | **Fail** | 0.582 | 80 |
| VNTraffic | Tiny 416 | 19/23 (63–93%) | 19/20 (76–99%) | Pass | 0.487 | 37 |

- The protocol warned that unlabelled motorcycles could explain extra reports on
  VNTraffic. Looking at the frames did not support that. At least five of the
  seven extras are identity swaps inside a group of motorcycles waiting on the
  line. This was an AI review.
- Tiny passed both clips. It was the declared secondary, so this suggests a
  choice for the next test. It does not turn the primary's failure into a pass.
- Objects inside the central area, VNTraffic: 12.6 on average. YOLOX 640 is off
  by 2.3 on average. Tiny reads 7.2 too low.
- These runs used OpenCV on the processor. Data: Zenodo 18195750, CC BY 4.0.

## Alert rules on labelled footage

The same rule engine ran on human labels (expected alerts) and on system output
(actual alerts), with no quiet time, over a 3x3 grid and two centre lines, on
157 s of video from four clips.

| Rule | Found | Correct | Quiet places kept quiet | Result |
| --- | --- | --- | --- | --- |
| Staying too long, 5 s | 74/88 (84%) | 74/97 | 18/20 (90%) | Pass |
| Too many inside, over 2 | 27/31 (87%) | 27/36 | 21/23 (91%) | Pass |
| Restricted area | 349/379 (92%) | 349/442 | 5/9 (56%) | **Fail** |
| Wrong way | 85/96 (89%) | 85/109 | 2/4 (50%) | **Fail** |
| Stopped object, 3 s | 27/34 (79%) | 27/42 | 18/20 (90%) | **Fail** |

- Restricted area and wrong way had only 9 and 4 quiet places, so those shares
  are rough. The number of extra alerts (93 and 24) shows the same problem.
- Extra alerts per camera-hour, grid and lines together and without quiet time:
  restricted area 2,130, loitering 527, wrong way 550, stopped 344, occupancy
  206. These are busy scenes with up to nine rules of a kind at once, so they are
  a stress figure and not a forecast for one rule on a quiet site. **No
  false-alert rate on a normal site has been measured.**
- New rules of the three failed kinds start paused in the console.
- PETS09-S2L1 and TUD-Stadtmitte are MOTChallenge clips (CC BY-NC-SA 3.0).

## Alert rules on new vehicle footage (SVMOT)

Protocol: [svmot-frozen.json](svmot-frozen.json), with one amendment made on
tuning data. SVMOT (Zenodo 19468203, CC BY-NC 4.0): fixed cameras over road
junctions, vehicles only. Four sequences for tuning, two from unseen scenes
scored once. Shipped settings, YOLOX 640.

| Rule | Unseen: found | Quiet places kept quiet | Extra | Result | Tuning: found, extra |
| --- | --- | --- | --- | --- | --- |
| Restricted area | 158/163 (97%) | 8/8 | 49 | Pass | 274/289, 72 |
| Staying too long | 35/37 (95%) | 11/11 | 5 | Pass | 35/43, 17 |
| Stopped object | 40/46 (87%) | 11/11 | 4 | Pass | 34/42, 18 |
| Too many inside | 15/21 (71%) | 14/14 | 0 | **Fail** | 13/14, 6 |
| Wrong way | 51/53 (96%) | 0/2 | 6 | **Fail** | 154/160, 17 |

- These passes do **not** repair the earlier failures. The product is unchanged
  and the footage is different: no people and no motorcycles. The earlier result
  on mixed footage above still stands. Only two quiet places exist for wrong way.
- Many extra alerts come from real vehicles at the horizon that SVMOT does not
  label, and from one vehicle reported twice.
- **Tried and removed.** A waiting object whose track id changed kept its visit.
  It cut extra alerts a little (unseen restricted area 49 to 44, others
  unchanged) with nothing newly missed on SVMOT, but lost 2 restricted-area and 2
  loitering matches on the earlier VNTraffic clip, where motorcycles wait close
  together (`33f0962`, reverted).
- Dropping partly covered duplicate boxes cut more extra alerts on tuning data
  and also lost some real ones. It was not adopted.
- Motorcycle overcounting in waiting groups is **not addressed**: these sequences
  contain no motorcycles, and both clips that show it are spent.
- The unseen sequences (seq_22, seq_26) are now used.

### Final code, with search records

Search added work to each camera process, so the main model ran again under the
frozen conditions.

| Runs | Code | Processed | p95 commit ms | Saved events lost | Result |
| --- | --- | --- | --- | --- | --- |
| final-1 to 3 | records saved one by one (`767c7f0`) | 100% | 666 to 840 | 0 | **Fail** |
| release-1 to 3 | records saved in one cheap commit (`8158e70`) | 100% | 106 to 124 | 0 | Pass |

All six held 25 FPS on both cameras. Load average was about 2 to 5.

## Clean install

From a fresh clone with the image and downloads removed, `./demo.sh` reached a
live camera with events in 93 s (base image layers were already present),
`--search` returned results, and `--verify` found 19 of 23 labelled crossings
with 19 of 20 counts real. The demo runs on the processor at 10 FPS. This was
the same laptop, not a second machine.

## Search

**Filters.** A test compares 200 random filter combinations with an independent
filter over every stored event; all match (`tests/test_search.py`).

**Search by description.** Protocol:
[text-search-frozen.json](text-search-frozen.json), queries committed before any
result. 168 vehicle pictures from the six SVMOT sequences, cut from labelled
boxes. Type is SVMOT's label; colour was labelled by AI review before the model
saw the pictures. CLIP ViT-B/32 on the processor. "Random" is the share a random
order would get right.

| Query | Matching pictures | Top 5 correct | Top 10 correct | Average precision | Random |
| --- | --- | --- | --- | --- | --- |
| a white car | 43 | 40% | 50% | 0.59 | 0.26 |
| a black car | 34 | 60% | 60% | 0.47 | 0.20 |
| a silver car | 55 | 60% | 60% | 0.40 | 0.33 |
| a red car | 9 | 80% | 56% | 0.58 | 0.05 |
| a blue car | 8 | 60% | 63% | 0.57 | 0.05 |
| a bus | 3 | 100% | 100% | 1.00 | 0.02 |
| a truck | 6 | 60% | 67% | 0.70 | 0.04 |
| a van | 5 | 20% | 40% | 0.21 | 0.03 |

- Top 10 is out of the number that could be right, when that is under 10.
- It is a way to shortlist, not an answer: in most queries four of the first ten
  are wrong. It always returns results, even when nothing matches.
- Not tested: people, motorcycles, night, system-made crops, or longer phrases.

## Live cameras

`tools/live_cameras.py`, two simulated 720p 25 FPS cameras over loopback RTSP,
motion detection, a training job sharing the machine.

| Run | Processed | p95 commit | Reconnect | Restart after kill | Saved events lost |
| --- | --- | --- | --- | --- | --- |
| 1 | 92.3%, 97.1% | 228, 220 ms | 3.16 s | 5.9 s | 0 of 179 |
| 2 | 97.0%, 96.7% | 223, 236 ms | 3.12 s | 6.05 s | 0 of 242 |
| 3 | 84.2%, 78.4% | 269, 285 ms | 3.32 s | 9.19 s | 0 of 206 |
| 4 | 100%, 100% | 75, 94 ms | 2.97 s | 5.54 s | 0 of 202 |
| 5 | 100%, 100% | 87, 83 ms | 1.94 s | 6.4 s | 0 of 201 |
| 6 | 100%, 100% | 84, 62 ms | 1.91 s | 5.83 s | 0 of 104 |

Runs 1 to 3 failed. Two things changed before run 4: motion is analyzed at 640
pixels wide, and four other heavy jobs on the machine had ended. The gain cannot
be split between them. Run 4 missed the frame-rate check only because the tool
divided by its own clock. Run 5 uses the camera's clock with the same mark. Each
run measured 25 s, so this is not an endurance test. The motion tracker's reach was widened before run 6,
which also cut the event count by half because objects break up less.

## Live cameras with the neural detector

Frozen in [live-model-frozen.json](live-model-frozen.json): two 720p 25 FPS
cameras, 60 s, ONNX Runtime CUDA graph, RTX 4050 laptop. The clip is used for
speed only. The main model decides. Values are camera 1, camera 2.

| Run | Model | FPS | Processed | p95 commit ms | Reconnect | Restart | Saved events lost | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary-3 | YOLOX 640 | 15.05, 14.76 | 60.2%, 59.0% | 357, 369 | 3.07 s | 5.97 s | 0 of 640 | **Fail** |
| primary-4 | YOLOX 640 | 21.38, 21.64 | 85.8%, 86.8% | 274, 269 | 2.14 s | 7.86 s | 0 of 798 | **Fail** |
| primary-5 | YOLOX 640 | 18.43, 18.14 | 73.7%, 72.6% | 329, 324 | 3.04 s | 9.32 s | 0 of 724 | **Fail** |
| secondary-1 | Tiny 416 | 24.88, 24.99 | 99.5%, 100% | 107, 107 | 3.05 s | 5.39 s | 0 of 399 | Pass |
| secondary-2 | Tiny 416 | 25.00, 25.00 | 100%, 100% | 77, 98 | 2.00 s | 5.75 s | 0 of 405 | Pass |
| secondary-3 | Tiny 416 | 25.00, 25.00 | 100%, 100% | 83, 80 | 2.01 s | 5.42 s | 0 of 402 | Pass |

- Marks: 99% processed, 24.7 FPS, p95 300 ms, reconnect 5 s, no saved event lost,
  evidence opens, other camera undisturbed. **The milestone 1 speed gate fails.**
- Two runs are not in the table. `primary-1` was stopped after about 26 s for
  another job. `primary-2` ran its 60 s but the tool crashed at the evidence check
  before writing results: on a busy scene the newest events share a clip that
  records for up to 30 s. The tool now waits up to 45 s for it to close
  (`fcd8573`, gates unchanged). The wait was 22 to 23 s in all six runs, so
  evidence for a fresh event is not viewable at once on a busy camera.
- In `primary-2` the supervisor also killed each camera process once, early on,
  as not responding. It did not happen in the six later runs. A cold first start
  is a guess; the cause is not known.
- Other programs were running on the laptop (15 minute load average 11.6 just
  after the last run), so the main model's spread, 15 to 22 FPS, may include
  competing processor load. The graphics card was 25 to 35% busy at the median,
  which suggests it is not the limit. Neither point was isolated.

### Repeat on a quieter machine

After the failures above, one diagnostic run (`dev-quiet-1`, passed) and three
more runs of the main model under the same frozen conditions, same day, same code.

| Run | FPS | Processed | p95 commit ms | Reconnect | Restart | Saved events lost | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quiet-1 | 24.86, 24.85 | 99.4%, 99.4% | 208, 213 | 2.06 s | 6.60 s | 0 of 781 | Pass |
| quiet-2 | 24.92, 24.87 | 99.5%, 99.3% | 185, 216 | 2.07 s | 5.90 s | 0 of 791 | Pass |
| quiet-3 | 25.00, 25.00 | 100%, 100% | 148, 134 | 2.04 s | 5.96 s | 0 of 768 | Pass |

- Both sets stand. The main model meets the gate on a lightly loaded machine and
  misses it, badly, when other programs compete. The margin is small: analysis of
  one frame costs about 28 ms of the 40 ms available with two cameras.
- The guard logs show no other process on the graphics card during the three
  failed runs, so processor competition is the likely cause. It was not isolated.
  Capacity on this laptop assumes the processor is mostly free.

## Accuracy reports

The "too small at the line" check was meant to catch horizon lines and missed
both. "Tracks break at the line" caught both, and stayed quiet on both good
lines. No threshold was changed. A sample was also recorded, marked and scored
through the console on the synthetic clip: 19 of 20 found, 2 extra, each
matching a known fault of motion detection.

## Reproduce

```sh
python -m tools.track_vehicles CLIP OUT --models MODELS --runtime opencv
python -m tools.check_rules CLIP OUT --models MODELS
python -m tools.live_cameras MEDIAMTX OUT --seconds 25
python -m tools.check_accuracy_reports
```

Reports (SHA-256 prefix), under `local/platform/`: vehicle-eval AICC22 primary
`6af96bccd65a2486`, secondary `0ec3e23c2c6e3d0a`, VNTraffic primary
`6c23d5d30a9053ef`, secondary `c7300065b60e6108`; rule-check AICC22
`e62029273ba6c294`, PETS09 `cbdbed9243815f52`, TUD `0c765b441ed63135`, VNTraffic
`2be1cc8bb418eb04`; live runs 4 to 6
`5477f063bd9dc096`, `4dc5bd219ec564b6`, `dc3253dc4f59a516`.
