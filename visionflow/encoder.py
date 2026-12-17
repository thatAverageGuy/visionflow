"""Stream annotated pixels to H.264 with one FFmpeg encoder thread."""
from pathlib import Path
import subprocess

from numpy import ndarray


ENCODERS = {
    "libx264": ["-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
    # NVENC takes packed BGR and converts to 4:2:0 on the GPU; output stays H.264 Main yuv420p.
    "nvenc": ["-c:v", "h264_nvenc", "-preset", "p4", "-pix_fmt", "bgr0"],
}


class H264Encoder:
    def __init__(self, target: Path, fps: float, codec: str = "libx264"):
        if codec not in ENCODERS:
            raise ValueError(f"unknown video encoder {codec}")
        self.target = target
        self.fps = fps
        self.codec = codec
        self.process: subprocess.Popen | None = None

    def __enter__(self):
        return self

    def __exit__(self, kind, _value, _traceback):
        process = self.process
        if process is None:
            return
        if kind is not None:
            process.kill()
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            code = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            if kind is None:
                raise RuntimeError("video encoder did not finish")
        else:
            if kind is None and code != 0:
                raise RuntimeError("video encoder failed")

    def __call__(self, image: ndarray):
        if self.process is None:
            h, w = image.shape[:2]
            self.process = subprocess.Popen(
                ["ffmpeg", "-nostdin", "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "pipe:0", "-an",
                 "-filter_threads", "1", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 *ENCODERS[self.codec], "-movflags", "+faststart", str(self.target)],
                stdin=subprocess.PIPE, bufsize=0)
        frame = memoryview(image).cast("B") if image.flags.c_contiguous else memoryview(image.tobytes())
        while frame:
            written = self.process.stdin.write(frame)
            if not written:
                raise RuntimeError("video encoder stopped receiving frames")
            frame = frame[written:]
