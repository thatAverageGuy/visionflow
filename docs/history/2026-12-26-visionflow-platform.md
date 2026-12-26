# VisionFlow platform, milestones 1 to 4 · 2026-12-26

Engineering: `~/Desktop/visionflow-phase2`, `codex/phase2-performance`, `25f8698`,
clean, local only. 247 tests pass. Written by Claude Code. The owner accepted the
[plan](visionflow-platform-plan.md) and asked for an optional
console on the same day.

## Built
- One engine for recorded and live video, with a parity test.
- Managed live cameras: setup, one supervised process each, restart, live view,
  sign-in with roles, retention, audit log.
- Five alert rules, schedules, webhook and MQTT delivery, evidence clips.
- Accuracy reports from blind marking of a recorded sample.
- `visionflow console`, a separate optional app. The service works without it.
- Container image: refuses to listen without a sign-in; tested with a job.

## Measured
| Test | Result |
| --- | --- |
| Vehicles, AICC22 (held out) | 17/18 found, 17/21 correct: pass |
| Vehicles, VNTraffic (held out) | 22/23 found, 22/29 correct: **fail** (mark 80%) |
| Two live 720p cameras, motion detection | 100% processed, 25 FPS, p95 commit 84 ms, reconnect 1.91 s, 0 saved events lost: pass |
| Alert rules on 157 s of labelled video | loitering and occupancy pass; restricted area, wrong way and stopped **fail** and start paused |
| Accuracy report against stored runs | 41/41 agree |

## Bugs found and fixed
- "Analyze every N frames" above 1 counted nothing.
- The live path ignored the box-bottom setting.
- Motion detection lost fast objects on 720p video.
- Checking a camera loaded the whole analysis stack and could time out.

## Not done
- Neural detector live, and the speed of the primary setup on several cameras:
  the GPU was running the owner's `inkflow/train.py`.
- No physical camera, real MQTT broker, long run, or normal-site false-alert rate.
- Both vehicle clips and the four rule clips are now used. Tuning needs new data.

Full tables, limits, commands and hashes: `qualification/PLATFORM-EVAL.md` in the
engineering repo.

## Live neural detector (added later on 2026-12-26)
Two 720p 25 FPS cameras, 60 s, three runs each, engineering `26343f5`.
- YOLOX 640, the deciding model: **fails 3 of 3**. 15–22 FPS, 59–87% processed, p95 commit 269–369 ms.
- Tiny 416: passes 3 of 3. 24.9–25 FPS, at least 99.5% processed, p95 77–107 ms. It is the less established choice on accuracy, having only been the declared secondary.
- No saved event lost in any of the six runs.
- One earlier run crashed in the test tool before writing results, and showed one unexplained restart of each camera. Other programs were also running on the laptop.

## Next
1. Owner decision: fix failed tests (main-model speed, overcounting in waiting groups, three alert rules), milestone 5, or document intelligence.

## Milestones 5 and 6 (added later on 2026-12-26), engineering `e676fb1`
- Search and trends: filters by object, place and time (tested against all stored events), hourly trends, heatmaps, and optional description search. Top 10 usually 50–67% correct for cars by colour (AI-labelled, 168 pictures).
- Showcase: `./demo.sh` (Docker) runs a live demo on public footage; `--verify` found 19/23 labelled crossings, 19/20 counts real. Tested from a fresh clone on the same laptop, not a second machine.
- Security review by a second agent: no critical or high findings; two medium and the low ones fixed, with tests.
- Speed on the final code: two 720p cameras pass 3/3 (25 FPS, p95 106–124 ms). An intermediate build failed this (666–840 ms) until search records were batched.
- 258 tests. Not published; engineering repo local only.
- Still open: motorcycle overcounting; "too many inside" and wrong way fail on new footage; earlier mixed-footage rule failures stand; no physical camera, long run or normal-site false-alert rate.
