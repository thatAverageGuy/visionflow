"""Serve two demo clips as live cameras to the real service and console, until interrupted."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import sleep

import httpx

from tools.demo_scenes import ROOT, SCENES, config
from tools.rtsp_loopback import free_port, stop

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mediamtx", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("search_model", type=Path)
parser.add_argument("--port", type=int, default=8790)
args = parser.parse_args()
live = ROOT / "live"
if live.exists():
    shutil.rmtree(live)
live.mkdir()
rtsp = free_port()
(live/"relay.yml").write_text(f"rtsp: yes\nrtspAddress: 127.0.0.1:{rtsp}\nrtspTransports: [tcp]\n"
                              "rtmp: no\nhls: no\nwebrtc: no\nsrt: no\npaths:\n  all_others:\n")
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
with ExitStack() as stack:
    def spawn(name, *command):
        log = stack.enter_context((live/f"{name}.log").open("w"))
        process = subprocess.Popen([str(c) for c in command], stdout=log, stderr=subprocess.STDOUT)
        stack.callback(stop, process)

    spawn("relay", args.mediamtx.resolve(), live/"relay.yml")
    sleep(1)
    keys = ("ottawa", "ljubljana")
    for key in keys:
        clip = ROOT/"clips"/f"{key}-live.mp4"
        spawn(key, "ffmpeg", "-nostdin", "-v", "error", "-re", "-stream_loop", "-1",
              "-i", clip if clip.exists() else ROOT/"clips"/f"{key}.mp4", "-an", "-c", "copy",
              "-f", "rtsp", "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:{rtsp}/{key}")
    spawn("service", sys.executable, "-m", "visionflow", "serve", "--workspace", live/"workspace", "--port", args.port,
          "--camera-host", "127.0.0.1", "--weights", args.weights, "--runtime", "ort-cuda-graph",
          "--input-size", 640, "--search-model", args.search_model)
    spawn("console", sys.executable, "-m", "visionflow", "console", "--service", f"http://127.0.0.1:{args.port}",
          "--port", args.port+1)
    api = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{args.port}/api/v1", timeout=40))
    for _ in range(100):
        try:
            if api.get("/session").is_success:
                break
        except httpx.TransportError:
            sleep(.2)
    cameras = []
    for key in keys:
        reply = api.post("/cameras", json={"name": SCENES[key]["name"], "url": f"rtsp://127.0.0.1:{rtsp}/{key}"})
        reply.raise_for_status()
        camera = reply.json()
        rules = [{"id": "1"*32, "name": "Waiting at the signal", "kind": "loitering", "zone": "Signal queue",
                  "seconds": 5, "cooldown_s": 60}] if key == "ottawa" else []
        api.patch(f"/cameras/{camera['id']}", json={"revision": camera["revision"], "config": config(key, camera["fps"]),
                                                   "rules": rules, "enabled": True}).raise_for_status()
        cameras.append(camera["id"])
    print(f"Console: http://127.0.0.1:{args.port+1}", flush=True)
    while True:
        sleep(10)
        for camera in cameras:
            s = api.get(f"/cameras/{camera}").json()["status"]
            print({k: s.get(k) for k in ("state", "fps", "processed", "commit_p95_ms", "events", "runtime")}, flush=True)
