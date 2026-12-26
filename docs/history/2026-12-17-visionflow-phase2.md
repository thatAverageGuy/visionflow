# VisionFlow Phase 2 · preflight and native-frame CPU baseline

Engineering checkpoint `ec12061`, branch `codex/phase2-performance`.
The worktree is `~/Desktop/visionflow-phase2`. Raw artifacts, including
all failed cases, per-frame timings, and publisher manifests, are under
`local/phase2` in that worktree. The native matrix ran at `759ad53` with
untracked trajectory work present. The measured pipeline source matched
the committed baseline.

## GPU admission

The passive preflight reproduced an active NVIDIA software thermal
slowdown flag at 33°C with a 54°C reported thermal margin. Reported power
was 590.01 W instantaneous and 1.00 W average. Hardware thermal and power
brake were inactive. Kernel logs from the same boot record firmware query
failures for platform power mode and target temperature. Owner authorization
is explicit. The monitor cannot establish reliable thermal or power
conditions from these signals. The run stopped before allocating a CUDA
context or launching compute. GPU runtime comparison and soak are pending.

## CPU baseline

The standard guard pinned CPU 8 and completed three fresh worker runs
per case. Each processed the same 12 full-cadence 1080p Ottawa frames,
rendered and saved H.264, and wrote final artifacts. The FFV1 fixture was
needed because the OpenCV build failed to decode the AV1 remux. Native
frame timestamps matched exactly. A separate first attempt failed
configuration validation. All corrected jobs completed, taking 108.82 s
with peak sampled tree RSS of 606,952 KiB.

| CPU case | Job FPS | Fresh worker FPS | Warm runtime median |
| --- | ---: | ---: | ---: |
| Tiny ORT | 3.08 | 2.39 | 190 ms |
| Tiny OpenVINO | 2.78 | 2.21 | 202 ms |
| Original FP32 ORT | 1.08 | 0.98 | 782 ms |
| Original FP32 OpenVINO | 0.98 | 0.90 | 853 ms |

This short full-resolution screen cannot qualify counting or the separate
480p CPU edge gate. The engineering report records startup, tails, RSS,
fixture limitations and commands. The raw run ledger hashes to
`2f4053d05c83066e9313c7a90c69a7c55576f7a3c72b7de10a6302f620e40ad7`.

## Corpus and next experiment

- Verified the CC BY 4.0 public-building occupancy sample against
  publisher MD5. Independently reproduced all four derived crossings from
  one camera with an axis-aligned rational calculation. Sample contains
  coordinates and timestamps and provides no visual detector evidence.
- Added blind human-review instructions and a return template. No
  independent reviews completed and no untouched test groups were opened.
- Recorded code and checkpoint licensing evidence separately for eight
  detector families or family groups. Downloaded the pinned publisher
  RT-DETRv2 R18 checkpoint and verified upstream SHA-256. Next run a
  local export-parity check and matched development comparison against
  the YOLOX controls after securing camera review and the RTMDet candidate.
- 79 software tests passed. VisionFlow remains the active project, with
  no production-qualified profile.
