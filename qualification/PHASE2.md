# Phase 2 native-frame CPU baseline

The existing CPU guard admitted the workload at CPU 8 with one inference
thread. Three rotated repetitions used fresh worker processes and the same
12 consecutive 1920×1080 frames from the already exposed Ottawa recording.
The original and derivative presentation timestamps matched exactly for all
12 frames. The source was roughly 59.94 FPS. The FFV1 excerpt preserves
resolution and timing, and its CPU decoding cost is specific to this fixture.
The job rendered and encoded annotated H.264 and finalized artifacts.

| YOLOX configuration | Job FPS | Fresh worker FPS | Explicit load ms | First runtime call ms | Warm runtime p50 / p95 / p99 ms | Peak worker RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiny 416 FP32 / ORT | 3.08 | 2.39 | 112 | 195 | 190 / 195 / 197 | 294 |
| Tiny 416 FP32 / OpenVINO | 2.78 | 2.21 | 377 | 208 | 202 / 203 / 204 | 330 |
| Original 640 FP32 / ORT | 1.08 | 0.98 | 161 | 798 | 782 / 793 / 799 | 368 |
| Original 640 FP32 / OpenVINO | 0.98 | 0.90 | 427 | 864 | 853 / 859 / 860 | 405 |

FPS and first-call figures are medians across workers. RSS is the highest
worker high-water mark across repetitions. Runtime-call percentiles pool
33 warmed calls per configuration using nearest rank. The p99 is the sample
maximum. Job FPS includes hardware-independent analysis, rendering, encoding
and output finalization. Fresh worker FPS also includes launching the
process and importing dependencies. FFV1 decode medians were 66–68 ms.
Tiny ORT spent approximately 67 ms decoding for each 190 ms in the warmed
runtime call. This fixture shows why reducing model time would make decode
a larger part of the pipeline. The excerpt provides no event-accuracy
evidence and the model comparison changes capacity and input size together.

The initial matrix omitted the required rate. A corrected AV1 remux passed
FFprobe but the product OpenCV build decoded zero frames. The FFV1 comparison
completed all 12 jobs in 108.82 seconds with sampled peak process-tree RSS
606,952 KiB. The matrix runner now returns a failing status if any cell
fails while preserving individual logs.

## Reproduction

Run from the engineering repository root with the previous qualification
environment and existing licensed Ottawa and model assets. Use a fresh
output directory.

```sh
mkdir -p local/phase2
ffmpeg -nostdin -v error -n -threads 1 -i local/production-corpus/ottawa.webm \
  -map 0:v:0 -vf format=bgr0 -fps_mode passthrough -c:v ffv1 -threads 1 \
  -frames:v 12 local/phase2/ottawa-native-prefix.mkv
python guard.py --seconds 120 python -m tools.qualify_cpu \
  qualification/matrices/phase2-native-cpu.json local/phase2/native-cpu-reproduction
```

The retained baseline uses ORT 1.23.2, OpenVINO 2025.4.0 and OpenCV 4.12.0.
Retained raw evidence includes requests, environment, per-frame stage
samples, per-job summaries, GPU wake sample and kernel records. See
[the sources ledger](PHASE2-SOURCES.md) and [human review packet](REVIEW.md).

## GPU preflight

Passive NVML telemetry via nvidia-smi woke the RTX 4050 before any CUDA
context or workload. Driver 595.112.07 reported 33°C, 54°C available thermal
margin, an active SW Thermal Slowdown flag, inactive hardware thermal and
power-brake flags, 590.01 W instantaneous and 1.00 W average power. Kernel
logs from the same boot contain SBIOS platform power-mode and target-
temperature query failures. Treat power and thermal telemetry as
unverified. GPU workloads stayed gated at preflight. A clean monitored
preflight with meaningful telemetry is required before model timing.

[NVIDIA telemetry field definitions](https://docs.nvidia.com/deploy/nvidia-smi/)
