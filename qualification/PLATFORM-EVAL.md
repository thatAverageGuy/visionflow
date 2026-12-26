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
| 1. One engine | The same setup meets the speed target on the graphics card | **Not run**: the card was in use |
| 2. Live cameras | Two 720p cameras, 25 FPS, 99% processed, p95 commit 300 ms, reconnect 5 s, no saved event lost | Pass with motion detection; **not run** with the neural detector |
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
