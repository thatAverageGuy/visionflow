"""Qualify live cameras through the real service, supervisor and a local relay.

Publishes looped clips to a loopback MediaMTX relay, adds them as cameras over
HTTP, and measures the milestone 2 gates: share of offered frames processed,
receipt-to-commit latency, reconnect time after a publisher outage, and events
surviving a SIGKILL of a camera process.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
from time import monotonic, sleep

import cv2
import httpx
import numpy as np

from tools.rtsp_loopback import free_port, stop


def fixture(path: Path, seconds=12, fps=25):
    """720p clip with four large objects crossing the centre in both directions."""
    process = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720",
         "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2",
         "-pix_fmt", "yuv420p", "-g", str(fps), "-bf", "0", str(path)], stdin=subprocess.PIPE)
    base = np.random.default_rng(4).integers(60, 90, (90, 160, 3), np.uint8)
    base = cv2.resize(base, (1280, 720), interpolation=cv2.INTER_CUBIC)
    total = seconds*fps
    for index in range(total):
        image = base.copy()
        for lane, (y, way, shift) in enumerate(((120, 1, 0), (280, -1, .25), (440, 1, .5), (600, -1, .75))):
            x = ((index/total*3+shift) % 1)*1500-110
            x = x if way > 0 else 1280-x
            cv2.rectangle(image, (round(x-55), y-35), (round(x+55), y+35), (40+50*lane, 220, 240-50*lane), -1)
        process.stdin.write(image.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError("fixture encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mediamtx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cameras", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--seconds", type=int, default=30, help="steady-state measurement window")
    parser.add_argument("--clip", type=Path, help="25 FPS H.264 clip to publish instead of the fixture")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--runtime", default="auto")
    parser.add_argument("--input-size", type=int, default=640)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    root = args.output.resolve()
    rtsp, web = free_port(), free_port()
    (root / "relay.yml").write_text(f"rtsp: yes\nrtspAddress: 127.0.0.1:{rtsp}\nrtspTransports: [tcp]\n"
                                    "rtmp: no\nhls: no\nwebrtc: no\nsrt: no\npaths:\n  all_others:\n")
    clip = args.clip
    if clip is None:
        clip = root / "fixture.mp4"
        fixture(clip)
    with ExitStack() as stack:
        def spawn(name, *command):
            log = stack.enter_context((root / f"{name}.log").open("a"))
            process = subprocess.Popen([str(c) for c in command], stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, process)
            return process

        def publish(name):
            return spawn(f"publish-{name}", "ffmpeg", "-nostdin", "-v", "error", "-re", "-stream_loop", "-1",
                         "-i", clip, "-an", "-c", "copy", "-f", "rtsp", "-rtsp_transport", "tcp",
                         f"rtsp://127.0.0.1:{rtsp}/{name}")

        spawn("relay", args.mediamtx.resolve(), root / "relay.yml")
        sleep(1)
        names = [f"cam{index}" for index in range(args.cameras)]
        publishers = {name: publish(name) for name in names}
        model = (["--weights", args.weights, "--runtime", args.runtime, "--input-size", args.input_size]
                 if args.weights else [])
        spawn("service", sys.executable, "-m", "visionflow", "serve", "--workspace", root / "workspace",
              "--port", web, "--camera-host", "127.0.0.1", *model)
        api = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{web}/api/v1", timeout=40))

        def until(check, limit, what):
            deadline = monotonic()+limit
            while monotonic() < deadline:
                try:
                    if (value := check()):
                        return value
                except httpx.TransportError:
                    pass
                sleep(.1)
            raise RuntimeError(f"timed out waiting for {what}")

        until(lambda: api.get("/session").is_success, 20, "the service")
        sleep(1)
        cameras = {}
        for name in names:
            response = api.post("/cameras", json={"name": name, "url": f"rtsp://127.0.0.1:{rtsp}/{name}"})
            response.raise_for_status()
            camera = response.json()
            w, h = camera["width"], camera["height"]
            config = {"camera": name, "method": "bytetrack" if args.weights else "motion", "fps": camera["fps"],
                      "gates": [{"name": "Centre line", "start": [w/2, 0], "end": [w/2, h]}],
                      "zones": [{"name": "Middle", "vertices": [[w/4, h/4], [3*w/4, h/4], [3*w/4, 3*h/4],
                                                                [w/4, 3*h/4]]}]}
            if args.weights:
                config |= {"anchor": "bottom", "confirm_crossing": 3, "group_enclosed_vehicles": True}
            response = api.patch(f"/cameras/{camera['id']}",
                                 json={"revision": camera["revision"], "config": config, "enabled": True})
            response.raise_for_status()
            cameras[name] = camera["id"]

        def status(name):
            return api.get(f"/cameras/{cameras[name]}").json()["status"]

        for name in names:
            until(lambda: status(name)["state"] == "online" and status(name).get("frames", 0) > 50, 60, name)
        sleep(6)
        before = {name: status(name) for name in names}
        started = monotonic()
        sleep(args.seconds)
        after = {name: status(name) for name in names}
        elapsed = monotonic()-started
        result = {"cameras": args.cameras, "clip": clip.name, "measured_seconds": round(elapsed, 1),
                  "detector": args.weights.name if args.weights else "motion", "input_size": args.input_size,
                  "steady": {}}
        for name in names:
            done = after[name]["frames"]-before[name]["frames"]
            lost = after[name]["dropped"]-before[name]["dropped"]
            # Status is a periodic snapshot, so divide by its own clock, not ours.
            window = after[name]["heartbeat"]-before[name]["heartbeat"]
            result["steady"][name] = {"fps": round(done/window, 2), "processed": round(done/(done+lost), 4),
                                      "commit_p95_ms": after[name]["commit_p95_ms"], "events": after[name]["events"],
                                      "slowest_frame_ms": after[name]["slowest_frame_ms"],
                                      "runtime": after[name]["runtime"]}
        first = names[0]
        # Outage: stop one publisher, bring it back, and time recovery from its return.
        stop(publishers[first])
        until(lambda: status(first)["state"] == "reconnecting", 15, "outage detection")
        others = {name: status(name)["reconnects"] for name in names[1:]}
        publishers[first] = publish(first)
        returned = monotonic()
        until(lambda: status(first)["state"] == "online", 20, "reconnect")
        result["reconnect_s"] = round(monotonic()-returned, 2)
        result["others_undisturbed"] = all(status(n)["reconnects"] == v for n, v in others.items())
        # Crash: kill the camera process outright and compare committed events.
        sleep(5)
        db = sqlite3.connect(root / "workspace" / "platform.sqlite3")
        stack.callback(db.close)

        def committed():
            return dict(db.execute("SELECT event_id,payload FROM outbox WHERE stream=?", (cameras[first],)))

        victim = status(first)["pid"]
        saved = committed()
        os.kill(victim, signal.SIGKILL)
        killed = monotonic()
        until(lambda: _restarted(status(first), victim), 60, "restart")
        result["restart_s"] = round(monotonic()-killed, 2)
        sleep(6)
        kept = committed()
        result["events_before_kill"] = len(saved)
        result["events_lost"] = sum(kept.get(key) != value for key, value in saved.items())
        result["events_after_restart"] = len(kept)-len(saved)
        result["integrity"] = db.execute("PRAGMA integrity_check").fetchone()[0]
        clips = db.execute("SELECT state,COUNT(*) FROM clips GROUP BY state").fetchall()
        result["clips"] = dict(clips)
        # A busy scene keeps one clip open for up to 30 s, so wait for one of these events' clips to close.
        asked = monotonic()
        event = until(lambda: next((row for row in api.get(f"/cameras/{cameras[first]}/events").json()[5:]
                                    if row["clip"] and row["clip"]["state"] == "ready"), None), 45, "a finished clip")
        result["evidence_wait_s"] = round(monotonic()-asked, 1)
        result["hang_kills"] = (root / "service.log").read_text().count("stopped responding")
        media = api.get(f"/clips/{event['clip']['id']}.mp4")
        result["evidence_opens"] = media.is_success and media.content[4:8] == b"ftyp"
        gates = {"processed_99pct": all(row["processed"] >= .99 for row in result["steady"].values()),
                 "full_rate": all(row["fps"] >= 24.7 for row in result["steady"].values()),
                 "commit_p95_300ms": all((row["commit_p95_ms"] or 1e9) <= 300 for row in result["steady"].values()),
                 "reconnect_5s": result["reconnect_s"] <= 5, "no_event_lost": result["events_lost"] == 0
                 and result["integrity"] == "ok" and result["events_after_restart"] > 0,
                 "evidence_opens": result["evidence_opens"], "isolation": result["others_undisturbed"]}
        result["gates"] = gates
    (root / "result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=1))
    return 0 if all(gates.values()) else 1


def _restarted(status, victim):
    return status["state"] == "online" and status.get("pid", victim) != victim and status.get("frames", 0) > 0


if __name__ == "__main__":
    raise SystemExit(main())
