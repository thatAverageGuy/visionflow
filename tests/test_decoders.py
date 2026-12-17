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
