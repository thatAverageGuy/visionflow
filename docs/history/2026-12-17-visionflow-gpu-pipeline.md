# VisionFlow Phase 2 · end-to-end RTX 4050 pipeline

Agent: Claude Code, taking over from Codex (out of quota). Engineering repo
`~/Desktop/visionflow-phase2`, branch `codex/phase2-performance`, commits
`611c18e` (guard 86°C), `5aab581` (FFmpeg/NVDEC decoders), `bb51e55` (NVENC
encoder), `c0bed6d` (report `qualification/GPU-PIPELINE.md`). Clean tree.
Raw evidence stays local under `local/phase2/gpu-pilot`.

## Authorization

The owner directed on 2026-12-17 that the software thermal-slowdown flag and
590 W instantaneous power reading are false telemetry and must not stop GPU
work, and set the GPU stop at 86°C. The guard keeps the 85°C CPU stop,
throttle, AC, hardware-brake and Xid checks.

## Findings

- Codex's ORT CUDA failure was the JIT-only system cuDNN 9.25, which lacks the
  convolution sublibraries. Used an existing local `nvidia-cudnn-cu13 9.15.1.9`
  through `LD_LIBRARY_PATH`. No system or driver changes.
- On CUDA the model call fell from 190 ms to 4.3 ms (Tiny) and 782 ms to 9.2 ms
  (original). End-to-end speed barely moved (4.98 job FPS) because decode
  (68 ms) and then libx264 encode (~28 ms per frame) dominated the pinned core.
- Added FFmpeg CPU and NVDEC decoders with byte-identical BGR to OpenCV, and an
  NVENC encoder option. 84 tests pass.

| 600 native 1080p AV1 frames, one pinned CPU core | Job FPS | Warm p50 ms |
| --- | ---: | ---: |
| Tiny ORT CPU (12-frame Phase 2 baseline) | 3.08 | 190 (model) |
| Tiny CUDA, NVDEC, libx264 | 16.75 | 18.7 |
| Tiny CUDA, NVDEC, NVENC | 37.62 | 12.2 |
| Original CUDA, NVDEC, NVENC | 30.80 | 18.3 |

Three fresh repetitions each, zero drops, peak GPU 58°C and CPU 80°C, GPU
utilization about 23%. Every run counted the same three crossings, within
0.02 s between models. That is consistency only. These frames have no
independent labels.

The proposed 25–30 FPS 1080p GPU target is met on this one clip for both
models. That is not production qualification. Gaps: one daylight camera, no
accuracy evidence, no multi-camera or sustained soak, no TensorRT/FP16/INT8,
energy unknown.

Ledger SHA-256: nvenc-600 `061b13ff55b5f56ec4a973a38c0e6d98034481109a9c34de9b3557a3347391ca`,
decode-600 `7c6f971819295d6c0ca247ab313514d960e771281c7207f3dcc8fc58013491f2`.

## Next

1. Multi-camera capacity on the GPU path (2–4 concurrent streams, drops, fairness), since one stream uses about 23% of the GPU.
2. TensorRT FP16 and RT-DETRv2 (PyTorch env install was still downloading).
3. Accuracy on labelled native-cadence footage before any profile is promoted.

## Update — CPU reduction, multi-camera, RT-DETRv2 (engineering `d721962`)

- Vectorized YOLOX box decoding (exact parity test) and added a CUDA-graph ORT
  runtime with blocking sync. Detections, crossings and confidences are
  bit-identical. Single camera: **Tiny 43.9 FPS** (from 37.6), original 31.4.
  Host CPU per run fell 19%. 86 tests pass.
- Multi-camera: **2 Tiny cameras at 66.6 FPS total (36 each)**, 2 original at
  42.2. Three or more cameras, and repeated two-camera runs, trip the **85°C CPU
  package stop**. GPU stayed ≤66°C and ≤56% busy. On this laptop, capacity is
  limited by CPU thermals, not the GPU.
- RT-DETRv2 R18 eager PyTorch: 12.8–30 ms per frame model time, and the
  HF preprocessor adds ~31 ms CPU. Not production-viable without an
  ONNX/TensorRT export and GPU preprocessing. TensorRT libraries are absent.
- Next: move resize/normalize/colour conversion to the GPU so 1080p BGR stops
  crossing the host (main CPU lever), export RT-DETRv2 to ONNX, then labelled
  accuracy.

## Update — headless events-only profile (engineering `e34f865`)

Added `"encoder": "none"` (no annotated video). Tiny + CUDA graph + NVDEC,
600 native 1080p frames per stream, one E-core each: 1 camera 65.7 FPS;
2 cameras 93.8 FPS total; **3 cameras 115.6 FPS total (42 each)**, CPU 83°C;
4 cameras tripped the 85°C CPU stop. Zero drops, identical crossings. Short
single-repetition runs (10–15 s each), so this is not a sustained rating.

## Update — temperature stops removed, 4-camera soak (engineering `607c98e`)

The owner removed the CPU and GPU temperature limits on 2026-12-17. Temperatures
are still logged. Driver-fault, AC-loss and time-budget stops remain.
Headless Tiny + CUDA graph + NVDEC, six back-to-back repetitions:
**4 cameras held 116–120 FPS total (31–33 each)** for 123 s, and 3 cameras held
114–117 FPS (42–44 each). Zero drops, identical crossings. CPU peaked at 93°C
with package throttling, GPU at 70°C and ≤70% utilization. Aggregate
throughput plateaus near 117 FPS, bound by host CPU. That's about two minutes
of load, not a long-duration soak.

## Update — GPU-side scaling (engineering `f37dfe0`)

Headless runs can scale frames to detector size on the GPU (`scale_cuda`)
before download. Tiny single camera: **102.5 FPS** (from 65.9). Original:
46.6 FPS. Crossing times moved by at most one frame and confidences by at most
0.006, so this is a separate profile. Four headless Tiny cameras: **145–152 FPS
total (42 each)** after a cold first repetition (93 FPS). Zero drops. CPU
92°C, GPU 69°C at 78% utilization.
