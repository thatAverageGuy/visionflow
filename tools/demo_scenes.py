"""Scenes of the demo video: public clips, their credits and the camera setup used for them."""
from pathlib import Path

ROOT = Path("local/demo-video")
SCENES = {
    "ottawa": {
        "name": "Riverside road", "source": "Temporary traffic signal at Colonel By Drive, 137a, CC0 1.0",
        "gates": [{"name": "Southbound", "start": [90, 440], "end": [620, 440]}],
        "zones": [{"name": "Signal queue", "vertices": [[680, 500], [1040, 500], [1270, 719], [680, 719]]}]},
    "market": {
        "name": "Market Street", "source": "Street traffic, YouTube Editor, CC BY 3.0",
        "gates": [{"name": "Inbound", "start": [40, 640], "end": [1240, 640]}], "zones": []},
    "ljubljana": {
        "name": "Old town", "source": "Pedestrian area - during delivery time, Sounds of Changes, CC BY 3.0",
        "gates": [{"name": "Corner", "start": [520, 400], "end": [520, 710]}], "zones": []},
}


def config(key, fps=25):
    scene = SCENES[key]
    return {"camera": scene["name"], "method": "bytetrack", "fps": fps, "anchor": "bottom", "confirm_crossing": 3,
            "group_enclosed_vehicles": True, "gates": scene["gates"], "zones": scene["zones"]}
