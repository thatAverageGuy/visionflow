# VisionFlow

CPU-only directional crossing experiments for recorded video. The synthetic
suite generates four 160×100 MJPG clips with independently declared event
labels and emits frame-by-frame timing, events, clip hashes, and scores.

```sh
uv venv .venv
uv pip sync requirements.txt
taskset -c 8 .venv/bin/python -m pytest -q
taskset -c 8 .venv/bin/python evaluate.py local/synthetic-v1
```

CPU 8 was verified as an efficiency core on the development laptop. Select a
suitable core on other hosts. Use the host safety guard for sustained runs.
The code and clips are generated locally. See [DESIGN.md](DESIGN.md) for data
provenance, failure modes, and the real-video evaluation protocol.

Run the small profiling suite under the laptop guard and replay the generated
baseline clip through the JSON Lines entry point.

```sh
.venv/bin/python guard.py .venv/bin/python evaluate.py local/synthetic-v1
taskset -c 8 .venv/bin/python cli.py local/synthetic-v1/opposite.avi --camera demo --line 80 10 80 90
```

Pass `--mot-detections path/to/det.txt` to replay cached MOT-format detections.
The parser accepts normalized scores in [0, 1] and converts the one-based
frame and pixel coordinates to the native zero-based convention.
