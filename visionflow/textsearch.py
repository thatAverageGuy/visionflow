"""Find objects by description, with CLIP run on the processor.

Needs a folder with ``vision_model.onnx``, ``text_model.onnx`` and
``tokenizer.json`` (the ONNX export of CLIP ViT-B/32). Scores rank pictures
against a query; they are not probabilities and there is no "no match" line.
"""
import logging
from pathlib import Path
from threading import Event, Lock, Thread

import cv2
import numpy as np

log = logging.getLogger(__name__)
SIZE, TOKENS = 224, 77
MEAN = np.array((0.48145466, 0.4578275, 0.40821073), np.float32)
STD = np.array((0.26862954, 0.26130258, 0.27577711), np.float32)
FILES = ("vision_model.onnx", "text_model.onnx", "tokenizer.json")


def square(image):
    """Pad to a square, so a long vehicle keeps both ends, then resize."""
    height, width = image.shape[:2]
    side = max(height, width)
    canvas = np.full((side, side, 3), (MEAN[::-1]*255).round().astype(np.uint8), np.uint8)
    top, left = (side-height)//2, (side-width)//2
    canvas[top:top+height, left:left+width] = image
    rgb = cv2.cvtColor(cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32)/255-MEAN)/STD).transpose(2, 0, 1)


def unit(rows):
    return rows/np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


class TextSearch:
    def __init__(self, directory: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = Path(directory)
        missing = [name for name in FILES if not (directory / name).is_file()]
        if missing:
            raise ValueError(f"search model folder lacks {', '.join(missing)}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.vision, self.text = (ort.InferenceSession(str(directory / name), options,
                                                       providers=["CPUExecutionProvider"])
                                  for name in FILES[:2])
        self.tokenizer = Tokenizer.from_file(str(directory / FILES[2]))
        self.tokenizer.enable_truncation(TOKENS)
        self.lock = Lock()

    def images(self, pictures):
        batch = np.stack([square(picture) for picture in pictures])
        return unit(self.vision.run(["image_embeds"], {"pixel_values": batch})[0])

    def query(self, text):
        ids = np.array([self.tokenizer.encode(text).ids], np.int64)
        names = {item.name for item in self.text.get_inputs()}
        feed = {"input_ids": ids} | ({"attention_mask": np.ones_like(ids)} if "attention_mask" in names else {})
        with self.lock:
            return unit(self.text.run(["text_embeds"], feed)[0])[0]


def rank(vector, rows, limit):
    """Order object rows carrying ``embedding`` bytes by similarity to ``vector``."""
    rows = [row for row in rows if row["embedding"]]
    if not rows:
        return []
    scores = np.frombuffer(b"".join(row["embedding"] for row in rows), np.float32).reshape(len(rows), -1) @ vector
    best = np.argsort(-scores, kind="stable")[:limit]
    return [{k: v for k, v in rows[i].items() if k != "embedding"} | {"score": round(float(scores[i]), 4)}
            for i in best]


class Indexer(Thread):
    """Turn new object pictures into search vectors, away from the camera processes."""

    def __init__(self, store, model, directory: Path, *, every=2.0):
        super().__init__(name="search-indexer", daemon=True)
        self.store, self.model, self.directory, self.every = store, model, directory, every
        self.stop = Event()

    def step(self):
        pending = self.store.unindexed()
        found = []
        for row in pending:
            picture = cv2.imread(str(self.directory / row["camera"] / "objects" / f"{row['id']}.jpg"))
            if picture is None:
                self.store.set_embedding(row["id"], b"")
            else:
                found.append((row["id"], picture))
        if found:
            vectors = self.model.images([picture for _, picture in found])
            for (key, _), vector in zip(found, vectors):
                self.store.set_embedding(key, vector.astype(np.float32).tobytes())
        return len(pending)

    def run(self):
        while not self.stop.is_set():
            try:
                busy = self.step()
            except Exception:
                log.exception("Search indexing step failed")
                busy = 0
            if not busy:
                self.stop.wait(self.every)

    def close(self):
        self.stop.set()
        if self.is_alive():
            self.join(30)
