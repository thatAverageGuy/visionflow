"""CPU-only recorded video ingestion and a classical motion detector."""
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import cv2
from numpy import ndarray

from .tracking import Detection


class Detector(Protocol):
    def detect(self, image: ndarray) -> tuple[Detection, ...]: ...


class Motion:
    """Background motion. Wide frames are analyzed at ``max_width`` to keep up live."""

    def __init__(self, min_area: int = 30, warmup: int = 8, max_width: int = 640):
        self.model = cv2.createBackgroundSubtractorMOG2(
            history=100, varThreshold=16, detectShadows=False)
        self.min_area, self.remaining, self.max_width = min_area, warmup, max_width

    def detect(self, image: ndarray) -> tuple[Detection, ...]:
        scale = max(1.0, image.shape[1]/self.max_width)
        if scale > 1:
            image = cv2.resize(image, None, fx=1/scale, fy=1/scale, interpolation=cv2.INTER_AREA)
        mask = self.model.apply(image, learningRate=0.01)
        if self.remaining:
            self.remaining -= 1
            return ()
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        # Pixel centres sit at +0.5, so scale around that to avoid a half-pixel shift.
        return tuple(Detection(tuple(float((v+.5)*scale-.5) for v in centers[i])) for i in range(1, count)
                     if self.min_area <= stats[i, cv2.CC_STAT_AREA] < mask.size / 4)


def frames(path: Path) -> Iterator[tuple[int, float, ndarray]]:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        if not capture.isOpened():
            raise OSError(f"could not open {path}")
        index, previous = 0, -1.0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if timestamp <= previous:
                raise ValueError(f"nonmonotonic decoder timestamp at frame {index}")
            yield index, timestamp, image
            index += 1
            previous = timestamp
    finally:
        capture.release()


DECODERS = ("opencv", "ffmpeg-cpu", "ffmpeg-nvdec")
NVDEC_CODECS = {"av1": "av1_cuvid", "h264": "h264_cuvid", "hevc": "hevc_cuvid",
                "vp9": "vp9_cuvid", "vp8": "vp8_cuvid", "mpeg4": "mpeg4_cuvid"}


def probe(path: Path) -> tuple[str, int, int, list[float]]:
    """Return codec, size and sorted presentation times from demuxed packets."""
    import json
    import subprocess

    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height:packet=pts_time", "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    stamps = sorted(float(p["pts_time"]) for p in data.get("packets", ())
                    if p.get("pts_time") not in (None, "N/A"))
    return stream["codec_name"], int(stream["width"]), int(stream["height"]), stamps


def ffmpeg_frames(path: Path, decoder: str = "ffmpeg-cpu",
                  scale: tuple[int, int] | None = None) -> Iterator[tuple[int, float, ndarray]]:
    """Decode with an FFmpeg child into BGR24, optionally on NVDEC.

    With ``scale`` the frame is resized before leaving the decoder: on the GPU
    with ``scale_cuda`` for NVDEC, otherwise with software bilinear scaling.
    Only the small frame crosses the host, for headless detector-only paths.

    Timestamps come from the demuxed packet presentation times, so no decoder
    clock is trusted. The frame count must match the packet count exactly.
    """
    import subprocess

    import numpy

    if decoder not in DECODERS[1:]:
        raise ValueError(f"unknown FFmpeg decoder {decoder}")
    codec, width, height, stamps = probe(path)
    if not stamps:
        raise OSError(f"no video packets in {path}")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1"]
    if scale is not None:
        width, height = scale
        if width < 2 or height < 2 or width % 2 or height % 2:
            raise ValueError("decoder scale must be even and positive")
    if decoder == "ffmpeg-nvdec":
        if codec not in NVDEC_CODECS:
            raise ValueError(f"NVDEC does not support {codec}")
        command += ["-hwaccel", "cuda"]
        if scale is not None:
            command += ["-hwaccel_output_format", "cuda"]
        command += ["-c:v", NVDEC_CODECS[codec]]
    if scale is None:
        filters = "format=yuv420p"
    elif decoder == "ffmpeg-nvdec":
        filters = f"scale_cuda={width}:{height}:interp_algo=bilinear,hwdownload,format=nv12,format=yuv420p"
    else:
        filters = f"scale={width}:{height}:flags=bilinear,format=yuv420p"
    # Repack NVDEC's NV12 losslessly to planar 4:2:0 so both decoders share
    # the software YUV-to-BGR path that OpenCV uses; NV12 input converts differently.
    command += ["-i", str(path), "-map", "0:v:0", "-an", "-fps_mode", "passthrough",
                "-filter_threads", "1", "-vf", filters,
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-threads", "1", "pipe:1"]
    size = width*height*3
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    index, previous = 0, -1.0
    try:
        while True:
            buffer = bytearray(size)
            view, filled = memoryview(buffer), 0
            while filled < size:
                read = process.stdout.readinto(view[filled:])
                if not read:
                    break
                filled += read
            if filled == 0:
                break
            if filled != size:
                raise ValueError(f"truncated frame {index} from FFmpeg")
            if index >= len(stamps):
                raise ValueError("FFmpeg produced more frames than demuxed packets")
            stamp = stamps[index]
            if stamp <= previous:
                raise ValueError(f"nonmonotonic packet timestamp at frame {index}")
            yield index, stamp, numpy.frombuffer(buffer, numpy.uint8).reshape(height, width, 3)
            index += 1
            previous = stamp
        code = process.wait()
        if code != 0:
            raise OSError(f"FFmpeg decode failed: {process.stderr.read().decode(errors='replace')[-500:]}")
        if index != len(stamps):
            raise ValueError(f"FFmpeg decoded {index} frames for {len(stamps)} packets")
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdout.close()
        process.stderr.close()


def open_frames(path: Path, decoder: str = "opencv",
                scale: tuple[int, int] | None = None) -> Iterator[tuple[int, float, ndarray]]:
    if decoder == "opencv":
        if scale is not None:
            raise ValueError("OpenCV decoding does not scale in the decoder")
        return frames(path)
    return ffmpeg_frames(path, decoder, scale)
