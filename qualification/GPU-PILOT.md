# RTX 4050 monitored GPU pilot

The owner authorized work with the recurring software thermal slowdown flag
and implausible instantaneous power reading treated as telemetry anomalies.
The experiment logs both raw signals. The watchdog stops on an 86°C GPU (owner-set limit, raised from 70°C on 2026-12-17)
reading, 85°C CPU package temperature, a new CPU throttle event, AC loss,
hardware slowdown, hardware thermal or power brake, a driver Xid, loss of
telemetry, or an expired run budget. It contains and reaps child processes.
GPU power readings are unsuitable for estimating energy from this pilot.

The CUDA smoke test passed and returned 81 from a device kernel. The same
GPU performed decode, CUDA resize and hardware H.264 encode on a known
AV1 source. The sensor reached 37°C during that short media run.

| Ottawa 1080p AV1 operation | Frames | FFmpeg elapsed | Effective FPS |
| --- | ---: | ---: | ---: |
| NVDEC to null sink | 120 | 0.192 s | 625.0 |
| Single-thread dav1d to host NV12 plus frame SHA-256 | 120 | 3.192 s | 37.6 |
| NVDEC to host NV12 plus frame SHA-256 | 120 | 2.100 s | 57.1 |
| NVDEC + CUDA scale to 640×360 + NVENC H.264 | 120 | 6.874 s | 17.5 |

The two host-NV12 outputs had identical presentation timestamps and
frame SHA-256 checksums for all 120 frames. The single-run throughput
numbers include FFmpeg's measured stage window and are sensitive to cold
initialization and host activity. NVDEC's null sink has no frame hashing,
tracking or neural inference. The 17.5 FPS media-chain result includes
startup and encoder flush. It cannot establish sustained capacity.

## Reproduction

The guard uses `nvidia-ml-py==13.580.82` and the host kernel journal. Run from
the engineering repository. Set `gpu_python` to the GPU environment Python.

```sh
/usr/local/cuda/bin/nvcc -arch=sm_89 local/phase2/gpu-pilot/cuda-smoke.cu \
  -o /tmp/visionflow-cuda-smoke
"$gpu_python" -m tools.guard_gpu --seconds 15 /tmp/visionflow-cuda-smoke
"$gpu_python" -m tools.guard_gpu --seconds 25 ffmpeg -nostdin -hide_banner -benchmark \
  -hwaccel cuda -hwaccel_output_format cuda -c:v av1_cuvid -threads 1 \
  -i local/production-corpus/ottawa.webm -map 0:v:0 -an -frames:v 120 \
  -fps_mode passthrough -vf scale_cuda=640:360 -c:v h264_nvenc -preset p4 -f null -
```

For byte parity, use `-pix_fmt nv12 -threads 1 -f framehash` as the sink
instead, preserving native presentation timestamps with `-fps_mode
passthrough`. Run the CPU reference with `-c:v libdav1d -threads 1` and
the hardware decoder with `-hwaccel cuda -c:v av1_cuvid -threads 1`.

CUDA EP setup follows the [ONNX Runtime CUDA provider requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
