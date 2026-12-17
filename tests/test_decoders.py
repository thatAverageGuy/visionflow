import shutil
import subprocess

import numpy
import pytest

from visionflow.video import ffmpeg_frames, open_frames

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg required")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("decode") / "clip.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=160x96:rate=25", "-frames:v", "9", "-pix_fmt", "yuv420p",
                    "-c:v", "ffv1", str(path)], check=True)
    return path


def test_ffmpeg_cpu_matches_opencv_pixels_and_times(clip):
    reference = list(open_frames(clip, "opencv"))
    candidate = list(open_frames(clip, "ffmpeg-cpu"))
    assert [row[0] for row in candidate] == list(range(9))
    assert len(reference) == len(candidate)
    for (_, left_time, left), (_, right_time, right) in zip(reference, candidate):
        assert right_time == pytest.approx(left_time, abs=1e-6)
        assert numpy.array_equal(left, right)


def test_unknown_decoder_is_rejected(clip):
    with pytest.raises(ValueError):
        next(ffmpeg_frames(clip, "opencv"))


def test_nvdec_rejects_unsupported_codec(clip):
    with pytest.raises(ValueError, match="NVDEC does not support ffv1"):
        next(ffmpeg_frames(clip, "ffmpeg-nvdec"))


def test_early_close_reaps_decoder(clip):
    source = ffmpeg_frames(clip, "ffmpeg-cpu")
    next(source)
    source.close()


def test_unknown_encoder_is_rejected(tmp_path):
    from visionflow.encoder import H264Encoder

    with pytest.raises(ValueError):
        H264Encoder(tmp_path / "out.mp4", 25, "vp9")


def test_ffmpeg_cpu_scale_returns_detector_sized_frames(clip):
    rows = list(open_frames(clip, "ffmpeg-cpu", (80, 48)))
    assert len(rows) == 9 and rows[0][2].shape == (48, 80, 3)
    with pytest.raises(ValueError):
        next(open_frames(clip, "ffmpeg-cpu", (81, 48)))
    with pytest.raises(ValueError):
        open_frames(clip, "opencv", (80, 48))


def test_prescaled_detector_rejects_mismatched_frames():
    from visionflow.detection import YoloX

    detector = YoloX.__new__(YoloX)
    detector.input_size, detector.prescaled_from = 416, (1920, 1080)
    assert detector.scaled_size(1920, 1080) == (416, 234)
    with pytest.raises(ValueError, match="prescaled frame"):
        detector.detect(numpy.zeros((1080, 1920, 3), numpy.uint8))
