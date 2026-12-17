"""Exercise the live prototype through a loopback-only MediaMTX fixture."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

import cv2

from visionflow.outbox import EventOutbox
from visionflow.sample import SAMPLE, generate


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mediamtx",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--parallel", action="store_true", help="keep a second RTSP feed active across the outage")
    args=parser.parse_args()
    args.output.mkdir(parents=True)
    root=args.output.resolve()
    port=free_port()
    cfg=root/"relay.yml"
    cfg.write_text(f"""rtsp: yes
rtspAddress: 127.0.0.1:{port}
rtspTransports: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
paths:
  all_others:
""")
    sample=root/"sample.avi"
    cv2.setNumThreads(1)
    generate(sample)
    url=f"rtsp://127.0.0.1:{port}/fixture"
    input_cfg=root/"camera.json"
    input_cfg.write_text(json.dumps(SAMPLE))
    endpoint=root/"url.txt"
    endpoint.write_text(url+"\n")
    journal=root/"events.sqlite3"
    started=monotonic()
    with ExitStack() as stack:
        def spawn(log,*command):
            handle=stack.enter_context((root/log).open("w"))
            process=subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT)
            stack.callback(stop,process)
            return process

        relay=spawn("relay.log",str(args.mediamtx.resolve()),str(cfg))
        deadline=monotonic()+5
        while monotonic()<deadline:
            try:
                with socket.create_connection(("127.0.0.1",port),timeout=.2):
                    break
            except OSError:
                sleep(.05)
        else:
            raise RuntimeError("loopback relay did not start")
        def publish(name, suffix="fixture"):
            return spawn(name,"ffmpeg","-nostdin","-v","error","-re","-stream_loop","-1",
                         "-threads","1","-i",str(sample),"-an","-c:v","libx264","-threads","1",
                         "-preset","ultrafast","-tune","zerolatency","-g","10",
                         "-f","rtsp","-rtsp_transport","tcp",f"rtsp://127.0.0.1:{port}/{suffix}")
        steady = None
        if args.parallel:
            steady_url = root/"steady-url.txt"
            steady_url.write_text(f"rtsp://127.0.0.1:{port}/steady\n")
            publish("publisher-steady.log","steady")
            sleep(.35)
            steady=spawn("steady.log",sys.executable,"-m","tools.live_local","steady",str(steady_url),
                         str(input_cfg),str(journal),"--allow-host","127.0.0.1","--seconds","17")
        first=publish("publisher-first.log")
        sleep(.6)
        client=spawn("client.log",sys.executable,"-m","tools.live_local","fixture",str(endpoint),
                     str(input_cfg),str(journal),"--allow-host","127.0.0.1","--seconds","14")
        sleep(5.2)
        stop(first)
        sleep(1.15)
        publish("publisher-second.log")
        code=client.wait(timeout=19)
        if code or steady is not None and steady.wait(timeout=8) != 0:
            raise RuntimeError("live reader did not exit cleanly")
    lines=[json.loads(line) for line in (root/"client.log").read_text().splitlines() if line.startswith("{")]
    events=EventOutbox(journal).events("fixture")
    epochs=sorted({row["event"]["epoch"] for row in events})
    if len(epochs)<2 or len({event["event_id"] for event in events})!=len(events):
        raise RuntimeError("could not reproduce committed events on both sides of reconnect")
    result=dict(epochs=epochs,events=len(events),wall_seconds=monotonic()-started,
                statuses=[row["status"] for row in lines if row["kind"]=="ingest"],
                reader=next(row for row in lines if row["kind"]=="summary"))
    latency=[row["receipt_to_commit_ms"] for row in lines if row["kind"]=="event"]
    result["receipt_to_commit_ms"] = latency
    transitions=[row for row in lines if row["kind"]=="ingest" and row["status"] in {"connected","reconnecting"}]
    first_disconnect=next(row["monotonic_ns"] for row in transitions if row["status"]=="reconnecting")
    recovered=next(row["monotonic_ns"] for row in transitions
                   if row["status"]=="connected" and row["monotonic_ns"]>first_disconnect)
    result["disconnect_to_reconnect_s"] = (recovered-first_disconnect)/1e9
    if args.parallel:
        other=EventOutbox(journal).events("steady")
        if not other or {row["event"]["epoch"] for row in other}!={0}:
            raise RuntimeError("unaffected stream did not preserve its epoch")
        steady_rows=[json.loads(line) for line in (root/"steady.log").read_text().splitlines()
                     if line.startswith("{")]
        result["steady_events"]=len(other)
        result["steady_reader"]=next(row for row in steady_rows if row["kind"]=="summary")
    (root/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
