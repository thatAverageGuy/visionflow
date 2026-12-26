"""Run the product engine on the demo clips and keep its tracks and events."""
import argparse
from pathlib import Path

from tools.demo_scenes import ROOT, SCENES, config
from visionflow.detection import YoloX
from visionflow.pipeline import Config, process

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("weights", type=Path)
parser.add_argument("--runtime", default="ort-cuda-graph")
args = parser.parse_args()
model = YoloX(args.weights, runtime=args.runtime, input_size=640)
for key in SCENES:
    out = ROOT / "runs" / key
    out.mkdir(parents=True, exist_ok=True)
    with (out/"events.jsonl").open("w") as events, (out/"tracks.jsonl").open("w") as tracks:
        process(ROOT/"clips"/f"{key}.mp4", Config.model_validate(config(key)), box_detector=model,
                sink=events, track_sink=tracks, collect=False)
    print(key, len((out/"events.jsonl").read_text().splitlines()), "crossings")
