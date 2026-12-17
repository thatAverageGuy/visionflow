"""Exercise one configured RTSP stream with a bounded local CPU session."""
import argparse
from concurrent.futures import Future
import json
from pathlib import Path
import signal
from threading import Event, Thread
from time import monotonic, monotonic_ns

import cv2

from visionflow.detection import YoloX
from visionflow.nanodet import NanoDet
from visionflow.live import FrameQueue, check_source, read_rtsp
from visionflow.outbox import EventOutbox
from visionflow.pipeline import Config
from visionflow.stream_analytics import StreamAnalytics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream_id")
    parser.add_argument("url_file",type=Path,help="local file containing the operator-approved RTSP URL")
    parser.add_argument("config",type=Path)
    parser.add_argument("journal",type=Path)
    parser.add_argument("--allow-host",action="append",required=True)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--runtime",choices=("opencv","ort","openvino"),default="opencv")
    parser.add_argument("--model",choices=("yolox","nanodet"),default="yolox")
    parser.add_argument("--input-size",type=int,default=640)
    parser.add_argument("--seconds",type=int,choices=range(1,121),default=20)
    args=parser.parse_args()
    url=args.url_file.read_text().strip()
    check_source(url,frozenset(args.allow_host))
    cfg=Config.model_validate_json(args.config.read_text())
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    outbox=EventOutbox(args.journal)
    model=None
    if args.weights:
        model=(YoloX(args.weights,runtime=args.runtime,input_size=args.input_size)
               if args.model=="yolox" else NanoDet(args.weights,runtime=args.runtime))
    engine=StreamAnalytics(args.stream_id,cfg,outbox,model.detect if model else None)
    stop=Event()
    queue=FrameQueue(live=True)
    reader=Future()

    def report(value):
        print(json.dumps({"kind":"ingest","stream":args.stream_id,"status":value,"monotonic_ns":monotonic_ns()}),flush=True)

    def ingest():
        try:
            read_rtsp(url,args.stream_id,lambda:outbox.next_epoch(args.stream_id),queue,stop,
                      allowed_hosts=args.allow_host,on_status=report)
        except Exception as exc:
            reader.set_exception(exc)
        else:
            reader.set_result(None)
        finally:
            queue.close()

    previous_term=signal.signal(signal.SIGTERM, lambda *_: stop.set())
    thread=Thread(target=ingest,daemon=True)
    thread.start()
    until=monotonic()+args.seconds
    try:
        while monotonic() < until and not stop.is_set() and not reader.done():
            frame=queue.get(.1)
            if frame is not None:
                for cursor in engine.accept(frame):
                    print(json.dumps({"kind":"event","cursor":cursor,
                                      "receipt_to_commit_ms":(monotonic_ns()-frame.received_ns)/1e6}),flush=True)
    finally:
        stop.set()
        queue.close()
        thread.join(6)
        signal.signal(signal.SIGTERM,previous_term)
    engine.end_observation()
    print(json.dumps({"kind":"summary","frames":engine.frames,"sequence_gaps":engine.gaps,
                      "detector_calls":engine.inferences,"queue_drops":queue.dropped}),flush=True)
    if thread.is_alive():
        report("shutdown_timeout")
        return 1
    if reader.exception() is not None:
        report(type(reader.exception()).__name__)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
