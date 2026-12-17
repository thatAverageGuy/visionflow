"""Read source-bound detection caches with per-record validation."""
from contextlib import contextmanager
import json
from math import isfinite
from pathlib import Path

from .cache import Box

LEGACY_LIMIT = 32 * 1024 * 1024
LINE_LIMIT = 1024 * 1024


def _line(source):
    value = source.readline(LINE_LIMIT+1)
    if len(value) > LINE_LIMIT:
        raise ValueError("detection cache record exceeds 1 MiB")
    return value


@contextmanager
def open_cache(path: Path, video_hash: str):
    if path.suffix.lower() == ".jsonl":
        with path.open("rb") as source:
            header = json.loads(_line(source))
            if header.get("schema") != "visionflow.detections/v1":
                raise ValueError("unsupported detection cache schema")
            if header.get("video_sha256") != video_hash:
                raise ValueError("detection cache video hash mismatch")

            def rows():
                while line := _line(source):
                    yield json.loads(line)

            yield rows()
    else:
        if path.stat().st_size > LEGACY_LIMIT:
            raise ValueError("legacy JSON cache exceeds 32 MiB; use JSONL")
        cached = json.loads(path.read_bytes())
        if cached.get("video_sha256") != video_hash:
            raise ValueError("detection cache video hash mismatch")
        yield iter(cached["rows"])


def read_boxes(row, frame: int, timestamp: float) -> tuple[Box, ...]:
    if row is None:
        raise ValueError("detection cache ended before video")
    if (row["frame"] != frame or not isfinite(row["time"])
            or abs(row["time"]-timestamp) > 1e-6):
        raise ValueError(f"detection cache alignment error: frame {frame}")
    if len(row["boxes"]) > 2048:
        raise ValueError(f"too many detections at frame {frame}")
    boxes = tuple(Box(**box) for box in row["boxes"])
    if any(
        not all(map(isfinite, (b.x, b.y, b.width, b.height, b.score)))
        or b.width <= 0 or b.height <= 0 or not 0 <= b.score <= 1
        or type(b.category) is not int or not -1 <= b.category <= 79
        for b in boxes
    ):
        raise ValueError(f"invalid detection box at frame {frame}")
    return boxes
