# RTX 4050 end-to-end GPU pipeline · 2026-12-17

Claude Code continued the monitored GPU pilot after Codex stopped. The owner
directed that the recurring software thermal-slowdown flag and implausible
instantaneous power reading are telemetry faults and must not stop work, and
set the GPU temperature stop at 86°C. The guard still stops on 85°C CPU
package, new CPU throttle events, AC loss, hardware slowdown or brake bits,
driver Xid and expired budgets. Every job ran under `tools.guard_gpu`, pinned
to CPU 8, three rotated fresh-worker repetitions per case.

## Why the first ORT CUDA run failed

The system cuDNN is the JIT-only 9.25 package (`cudnn9-jit-cuda-13`). It has
no precompiled convolution sublibraries, so every Conv node failed with
`CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE`. The pip download of
`nvidia-cudnn-cu13` timed out repeatedly at about 650 KiB/s. The runs used the
already-installed `nvidia-cudnn-cu13==9.15.1.9` libraries from another local
environment via `LD_LIBRARY_PATH` (`libcudnn.so.9` SHA-256 `7ee289e5…d616d456`).
No system packages or drivers changed. A clean environment should pin that wheel.

## Results

YOLOX models as in Phase 2: Tiny at 416, original FP32 at 640. ONNX Runtime GPU
1.27.0, CUDA EP, TF32 off, heuristic cuDNN search, CPU fallback disabled.
Driver 595.112.07, FFmpeg 6.1.1. "Job FPS" covers analysis, rendering, H.264
encode and finalization; "warm" excludes the first frame.

12-frame native 1080p excerpt (same frames as the CPU baseline):

| Case | Job FPS | Warm model call p50 ms |
| --- | ---: | ---: |
| Tiny ORT CPU (Phase 2 baseline) | 3.08 | 190 |
| Original ORT CPU (baseline) | 1.08 | 782 |
| Tiny ORT CUDA, OpenCV FFV1 decode | 4.98 | 4.3 |
| Original ORT CUDA, OpenCV FFV1 decode | 4.71 | 9.2 |

The model was no longer the bottleneck. FFV1 decode took 68 ms of each
~81 ms warm frame. Short runs are also dominated by ~0.35 s model load and a
~0.5 s first call.

600-frame native 1080p AV1 excerpt (10.0 s at 59.94 FPS, stream copy):

| Case | Job FPS | Fresh worker FPS | Warm frame p50 / p95 / p99 ms (decode + detector) | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| Tiny CUDA, FFmpeg CPU decode, libx264 | 14.60 | 14.16 | 20.6 / 27.5 / 31.2 | 1055 |
| Tiny CUDA, NVDEC, libx264 | 16.75 | 16.17 | 18.7 / 22.4 / 23.5 | 1055 |
| Original CUDA, NVDEC, libx264 | 15.73 | 15.22 | 26.4 / 29.9 / 31.9 | 1063 |
| **Tiny CUDA, NVDEC, NVENC** | **37.62** | **34.85** | 12.2 / 13.6 / 16.3 | 1056 |
| **Original CUDA, NVDEC, NVENC** | **30.80** | **28.92** | 18.3 / 20.4 / 22.1 | 1063 |

With libx264, annotated-video encoding on the shared pinned core cost ~28 ms
per frame, more than decode and detection together. A standalone 300-frame
1080p encode took 11.4 s with libx264 veryfast and 1.9 s with NVENC from BGR.
GPU utilization stayed near 23% during NVENC runs. Peak readings across all
600-frame matrices: GPU 58°C, CPU package 80°C. No drops; all 600 frames
were written to H.264 Main yuv420p.

Every repetition of every 600-frame case produced the same three
`negative_to_positive` crossings (Tiny 2.59/5.28/8.45 s, original
2.61/5.29/8.43 s). This is consistency evidence only: these 600 frames have no
independent labels and the clip is one daylight camera.

## Decoder and encoder changes

- `visionflow.video.ffmpeg_frames` decodes through an FFmpeg child with
  `ffmpeg-cpu` or `ffmpeg-nvdec`. Timestamps come from demuxed packet PTS and
  the frame count must equal the packet count. NVDEC's NV12 is repacked to
  planar 4:2:0 so the same software YUV-to-BGR path runs. On the Ottawa
  excerpt, OpenCV (FFV1), FFmpeg CPU (AV1) and NVDEC (AV1) produced
  byte-identical BGR for all 12 frames. Without the repack, NVDEC differed by
  up to 23 levels. OpenCV cannot decode the AV1 source at all.
- `H264Encoder` accepts `nvenc` (H.264 Main, `p4`, BGR input converted on GPU).
- Requests take optional `decoder` and `encoder`. Defaults are unchanged.
- Guard budgets may extend to 900 s. 84 tests pass.

## Limits

One 10-second daylight clip and one camera. No accuracy claim, no untouched
test corpus, no multi-camera or sustained soak, no TensorRT or FP16/INT8 yet.
Pinned to one CPU core; decode and encode children share it. Power telemetry
is unusable, so no energy figures. The NVENC output is tagged BT.601.

## Reproduction

```sh
export LD_LIBRARY_PATH=<site-packages>/nvidia/cudnn/lib   # nvidia-cudnn-cu13 9.15.1.9
P=/tmp/visionflow-ort-gpu/bin/python   # onnxruntime-gpu 1.27.0, nvidia-ml-py 13.580.82
ffmpeg -nostdin -v error -n -i local/production-corpus/ottawa.webm -map 0:v:0 -an \
  -c copy -frames:v 600 local/phase2/ottawa-native-600.webm
$P -m tools.guard_gpu --seconds 900 $P -m tools.qualify_cpu \
  local/phase2/gpu-pilot/nvenc-600-matrix.json local/phase2/gpu-pilot/nvenc-600
```

Matrices are under `local/phase2/gpu-pilot/*-matrix.json`. Ledger SHA-256:
ort-native-v2 `221b9758…dd977e7`, decode-12 `236003b6…49654363`,
decode-600 `7c6f9718…013491f2`, nvenc-600 `061b13ff…7391ca`.
