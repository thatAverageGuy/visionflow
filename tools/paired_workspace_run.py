"""Run and verify a paired replay study through the durable workspace API."""
import argparse
from pathlib import Path
from time import monotonic, sleep
import json

from fastapi.testclient import TestClient

from visionflow.api import Settings, create_app
from visionflow.fingerprint import digest


def checked(response):
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("video", "cache", "workspace", "report"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.workspace.exists() or args.report.exists():
        parser.error("choose fresh study destinations")
    app = create_app(Settings(args.workspace, allowed_hosts=("testserver",), timeout=60))
    with TestClient(app) as client:
        assets = {}
        for kind in ("video", "cache"):
            path = getattr(args, kind)
            response = client.post(f"/api/v1/assets/{kind}", content=path.read_bytes(),
                                   headers={"X-Filename":path.name})
            assets[kind] = checked(response)["id"]
        config = dict(camera="cobble",method="sort",fps=5,expected_frames=60,classes=[1,2,3,5,7],
                      gates=[dict(name="gate", start=[225,150], end=[225,250])])
        runs={}
        for name, values in (("baseline",{}),("grouped",{"group_enclosed_vehicles":True}),
                             ("stride2",{"group_enclosed_vehicles":True,"detect_every":2})):
            payload=dict(video_id=assets["video"],cache_id=assets["cache"],config=config | values)
            job=checked(client.post("/api/v1/jobs",json=payload))
            endpoint=f"/api/v1/jobs/{job['id']}"
            deadline=monotonic()+30
            while monotonic()<deadline:
                job=checked(client.get(endpoint))
                if job["status"] in {"succeeded","failed","canceled"}:
                    break
                sleep(.1)
            if job["status"]!="succeeded":
                raise RuntimeError(f"{name}: {job['status']} {job['error']}")
            manifest=checked(client.get(endpoint+"/artifacts/manifest.json"))
            assert manifest["inputs"]["video"]==digest(args.video)
            assert manifest["inputs"]["cache"]==digest(args.cache)
            runs[name]={"job":job,"events":checked(client.get(endpoint+"/events")),
                        "manifest":manifest}
        comparisons={}
        for name in ("grouped","stride2"):
            comparisons[name]=checked(client.get("/api/v1/compare",params={
                "baseline":runs["baseline"]["job"]["id"],"candidate":runs[name]["job"]["id"]}))
            assert comparisons[name]["same_cache"]
    args.report.write_text(json.dumps({"runs":runs,"comparisons":comparisons},indent=2)+"\n")
    print(json.dumps({name:{"frames":r["job"]["summary"]["frames"],
                           "detection_frames":r["job"]["summary"]["detection_frames"],
                           "events":r["job"]["summary"]["events_count"],
                           "core_fps":r["job"]["summary"]["core_fps"]}
                      for name,r in runs.items()}))


if __name__=="__main__":
    main()
