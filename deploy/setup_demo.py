"""Add the demo camera through the public API, the way the console does."""
from http.cookiejar import CookieJar
import json
import os
import sys
from time import sleep
import urllib.request

API = "http://visionflow:8000/api/v1/"
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))


def call(method, path, data=None):
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(API+path, body, {"Content-Type": "application/json"}, method=method)
    with opener.open(request, timeout=30) as reply:
        return json.load(reply)


call("POST", "session", {"name": "admin", "password": os.environ["DEMO_PASSWORD"]})
camera = next((c for c in call("GET", "cameras") if c["name"] == "Demo junction"), None)
if camera is None:
    camera = call("POST", "cameras", {"name": "Demo junction", "url": "rtsp://relay:8554/demo"})
    w, h = camera["width"], camera["height"]
    config = {"camera": "Demo junction", "method": "bytetrack", "fps": camera["fps"], "anchor": "bottom",
              "confirm_crossing": 3, "group_enclosed_vehicles": True,
              "gates": [{"name": "Centre line", "start": [0, h/2], "end": [w, h/2]}],
              "zones": [{"name": "Junction", "vertices": [[w/4, h/4], [3*w/4, h/4], [3*w/4, 3*h/4], [w/4, 3*h/4]]}]}
    rules = [{"id": "1"*32, "name": "Waiting in the junction", "kind": "loitering", "zone": "Junction",
              "seconds": 5, "cooldown_s": 60}]
    call("PATCH", f"cameras/{camera['id']}", {"revision": camera["revision"], "config": config,
                                              "rules": rules, "enabled": True})
for _ in range(120):
    status = call("GET", f"cameras/{camera['id']}")["status"]
    events = call("GET", f"cameras/{camera['id']}/events")
    if status.get("state") == "online" and events:
        print(f"Live: {status['frames']} frames analyzed, {status.get('events', len(events))} events.")
        sys.exit(0)
    sleep(2)
sys.exit(f"The camera did not report events: {status}")
