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

## Host CPU reduction and multi-camera capacity · later 2026-12-17

**Box decoding** (`333e5de`): the per-anchor Python loop is vectorized. A
regression test pins equality with the original loop. 4.9 → 1.2 ms per decode
on dense synthetic outputs.

**CUDA graphs** (`a74cc27`, runtime `ort-cuda-graph`): eager ORT CUDA spun the
host thread for the whole call (CPU time equalled wall time). Graph replay
through fixed device buffers with `cudaDeviceScheduleBlockingSync` produced
bit-identical outputs. Host CPU per model call: Tiny 3.86 → 1.58 ms,
original 8.83 → 3.46 ms. Blocking sync alone saved little on Tiny because
launch overhead dominates.

600-frame single camera, NVDEC + NVENC, three fresh workers:

| Case | Job FPS | Warm p50 ms | Guard CPU-seconds, 6 runs |
| --- | ---: | ---: | ---: |
| Tiny, eager CUDA | 37.62 | 12.2 | 118.8 (both models) |
| Tiny, CUDA graph | **43.89** | 7.7 | 96.2 (both models) |
| Original, eager CUDA | 30.80 | 18.3 | |
| Original, CUDA graph | **31.41** | 17.3 | |

Every crossing, timestamp and confidence matched the eager runs exactly.

**Multi-camera** (`tools/multi_stream.py`, one worker per E-core 8–11):

| Streams × model | Aggregate FPS | Per stream | Outcome |
| --- | ---: | ---: | --- |
| 1 × Tiny eager | 34.9 | 37.7 | ok |
| 2 × Tiny eager | 56.3 | 30.1 / 30.0 | ok; 3 streams hit CPU stop |
| 2 × Tiny graph | **66.6** | 36.5 / 35.9 | ok; repeat 2 hit CPU stop |
| 2 × original eager | 42.2 | 22.2 / 22.2 | ok; repeat 2 hit CPU stop |

All completed runs had zero drops and the same three crossings per stream.
The GPU never exceeded 66°C or about 56% utilization. Every stop was the
85°C CPU-package gate (one package-throttle event also recorded during the
first 3-stream attempt). **Capacity on this laptop is limited by CPU
thermals, not by the GPU.** Remaining host work per frame is roughly
NVDEC download plus YUV→BGR (~7 ms CPU in the decode child), packed-BGR
pipe transfer to NVENC (~3 ms), and ~12 ms in the Python host (ORT call
~1.6–3.5 ms, preprocessing ~2 ms, tracking, rendering, pipe copies).
Next levers: GPU-side resize/normalize and colour conversion so full
1080p BGR frames never cross the host, which would also remove most pipe
traffic.

## RT-DETRv2 R18 eager PyTorch (`tools/benchmark_rtdetr_gpu.py`)

Fixed the class import (`RTDetrV2ForObjectDetection`). torch 2.9.1+cu130,
transformers 4.57.3, TF32 off, 12 native 1080p FFV1 frames, warm repeat:

| Precision / batch | Model ms per frame | HF preprocess ms | Peak torch MiB |
| --- | ---: | ---: | ---: |
| FP32 b1 | 23.3 | 30.6 | 198 |
| FP32 b4 | 17.4 | 30.9 | 516 |
| FP16 autocast b1 | 30.1 | 30.7 | 195 |
| FP16 autocast b4 | 12.8 | 30.7 | 440 |

Eager RT-DETRv2 is 2.5–5× slower per frame than YOLOX original on ORT CUDA.
FP16 autocast only helps with batching. The Hugging Face image processor alone
costs about 31 ms of CPU per frame, so it is unusable in the production path as
is. An ONNX/TensorRT export with GPU preprocessing is required before any fair
comparison. No accuracy comparison: there are no labels for these frames.
TensorRT libraries are not installed. ORT lists the TensorRT EP, but
`libnvinfer` is absent.

## Headless (events-only) capacity · `3eb215f`

`"encoder": "none"` skips the annotated video (default unchanged). Tiny,
CUDA graph, NVDEC, 600 native 1080p frames per stream, one E-core per
stream, cooled to ≤55°C CPU before each level, one repetition:

| Streams | Aggregate FPS | Per stream | Peak CPU / GPU °C | GPU util | Outcome |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 57.7 | 65.7 | 71 / 46 | 32% | ok |
| 2 | 93.8 | 52.7 / 52.4 | 77 / 54 | 49% | ok |
| 3 | **115.6** | 42.2 / 42.3 / 42.8 | 83 / 58 | 59% | ok |
| 4 | | | 84+ / 62 | 63% | CPU 85°C stop |

Zero drops, three identical crossings per stream. Each level lasted only
10–15 s, so the 3-stream result is not a sustained rating. At 83°C it would
likely trip the CPU stop under continuous load. Single repetitions only.

## Headless soak without temperature stops · `d839499`

On 2026-12-17 the owner removed the CPU and GPU temperature limits. The guard
flag `--no-thermal-stops` logs temperature, CPU throttle count and GPU
clock-event masks without stopping. Driver Xid, AC loss and time budget still
stop runs. Six back-to-back repetitions, 600 native 1080p frames per stream,
Tiny + CUDA graph + NVDEC, no annotated video:

| Streams | Aggregate FPS per repetition | Per stream | Wall | Peak CPU / GPU °C | CPU throttle events | Drops |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 117.6, 115.9, 119.1, 116.0, 119.6, 117.4 | 31.1–32.9 | 123 s | 93 / 69 | 401 | 0 |
| 3 | 115.5, 117.3, 114.5, 116.2, 115.4, 114.6 | 41.9–43.6 | 94 s | 93 / 70 | 1291 | 0 |

Throughput stayed flat across repetitions despite package throttling.
Aggregate output plateaus near 115–120 FPS whether 3 or 4 E-cores are used,
so the host CPU (thermal and power budget) is the ceiling. The GPU peaked at
69–70% utilization. Every stream counted the same three crossings. Four
1080p streams each ran above 30 FPS. This is about two minutes of load, not a
long-duration soak. Ledgers: soak-x4 `2f2a40e76b6784d9…`, soak-x3 `ef760ff2be3687d0…`.

## GPU-side scaling to detector size · `2f7d76e`

Headless runs can ask NVDEC to letterbox-scale with `scale_cuda` (bilinear)
before download (`"decoder_scale": "detector"`). Only a 416×234 or 640×360
frame crosses the host, and boxes map back to 1080p coordinates. Three
fresh workers, 600 native frames, CUDA graph:

| Case | Job FPS | Warm p50 ms | Crossings (time s, confidence) |
| --- | ---: | ---: | --- |
| Tiny, full 1080p NVDEC | 65.88 | 7.5 | 2.59/.891, 5.28/.866, 8.45/.853 |
| Tiny, NVDEC + GPU scale | **102.53** | 5.7 | 2.59/.891, 5.28/.865, 8.45/.853 |
| Tiny, CPU decode + CPU scale | 52.28 | 8.1 | 2.59/.893, 5.28/.863, 8.45/.854 |
| Original, full 1080p NVDEC | 41.90 | 16.4 | 2.61/.896, 5.29/.888, 8.43/.908 |
| Original, NVDEC + GPU scale | **46.61** | 17.1 | 2.61/.899, 5.28/.882, 8.43/.904 |

GPU bilinear scaling and OpenCV `INTER_LINEAR` produce slightly different
pixels. Crossing times moved by at most one frame and confidences by at
most 0.006. Treat it as a separate profile, not a byte-equivalent one.

Four headless Tiny streams with GPU scaling, no temperature stops, one
E-core each: repetition aggregates 93.4 (first, cold), 145.2, 148.7 and
152.1 FPS, about 42 FPS per stream. Zero drops, identical crossings.
CPU peaked at 92°C, GPU at 69°C and 78% utilization. That is up from
~117 FPS without GPU scaling.

## FP16 ONNX Runtime · 2026-12-18 (negative result)

Both YOLOX models were converted with onnxconverter-common 1.16.0
(`keep_io_types`, onnx 1.23.2): `yolox-tiny-fp16.onnx` SHA-256 `1ea3f05eb82006e2…`,
`yolox-fp32-fp16.onnx` `602291ad634763d7…`. Headless, NVDEC with GPU scaling,
CUDA graph, 600 native Ottawa frames, three repetitions
(`local/phase2/gpu-pilot/fp16-matrix.json`, ledger `ec86dd732d0d99b4…`).

| Model | Precision | Core FPS | Detector p50 |
| --- | --- | ---: | ---: |
| Tiny 416 | FP32 | 112.1–113.3 | 5.69–5.75 ms |
| Tiny 416 | FP16 | 79.0–81.9 | 8.21–8.41 ms |
| Original 640 | FP32 | 46.0–48.5 | 17.16–18.35 ms |
| Original 640 | FP16 | 38.7–39.8 | 20.95–21.65 ms |

Crossing frames, tracks and directions were identical, and the largest
confidence difference was 0.0005. FP16 under the ORT CUDA EP is 25–30% slower
here, most likely due to cast nodes and FP16 kernels that cuDNN's heuristic
search does not favour. FP16 stays off. TensorRT FP16 remains the expected speed-up;
its libraries could not be downloaded over the current link.
