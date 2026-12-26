"""Build detectors and relinkers from one validated description, with fallback.

A profile names the model setup. ``runtime="auto"`` tries the CUDA graph
runtime and falls back to CPU ONNX Runtime, then OpenCV; the runtime that was
actually chosen is always reported so results never hide a fallback.
"""
from dataclasses import dataclass
import logging
from pathlib import Path

from .detection import YoloX
from .nanodet import NanoDet
from .relink import Relinker, SplitRelinker

log = logging.getLogger(__name__)
RUNTIMES = ("auto", "opencv", "ort", "openvino", "ort-cuda", "ort-cuda-graph")
AUTO = ("ort-cuda-graph", "ort", "opencv")


@dataclass(frozen=True)
class ModelProfile:
    weights: Path
    runtime: str = "opencv"
    input_size: int = 640
    threshold: float = .1
    model: str = "yolox"
    reid: Path | None = None

    def __post_init__(self):
        if self.runtime not in RUNTIMES:
            raise ValueError(f"unknown detector runtime {self.runtime}")
        if self.model not in ("yolox", "nanodet"):
            raise ValueError("unsupported detector model")
        if not 0 < self.threshold < 1:
            raise ValueError("invalid model confidence threshold")


def read_profile(record: dict) -> ModelProfile:
    """Rebuild a profile from the JSON sent to a worker process."""
    return ModelProfile(**record | {"weights": Path(record["weights"]),
                                    "reid": Path(record["reid"]) if record.get("reid") else None})


def build_detector(profile: ModelProfile):
    """Return (detector, runtime actually used)."""
    def build(runtime):
        if profile.model == "nanodet":
            return NanoDet(profile.weights, profile.threshold, runtime=runtime)
        return YoloX(profile.weights, profile.threshold, runtime=runtime, input_size=profile.input_size)

    if profile.runtime != "auto":
        return build(profile.runtime), profile.runtime
    for runtime in AUTO[:-1]:
        try:
            return build(runtime), runtime
        except Exception as exc:  # any provider failure means "try the next one"
            log.warning("Detector runtime %s is unavailable (%s)", runtime, type(exc).__name__)
    return build(AUTO[-1]), AUTO[-1]


def build_relinker(fps: float, reid: Path | None):
    """Return a factory: OSNet for people when weights exist, colour otherwise.

    Thresholds are the frozen development choices in tracking-frozen.json.
    """
    gap = max(1, round(3*fps))
    colour = dict(max_gap=gap, max_appearance=.25)
    people = colour
    if reid is not None:
        from .reid import OsnetEmbedder, cosine_distance
        people = dict(max_gap=gap, embed=OsnetEmbedder(reid), compare=cosine_distance, max_appearance=.25)

    def create():
        return SplitRelinker(Relinker(**people), Relinker(**colour))

    return create
