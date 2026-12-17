from dataclasses import replace
from threading import Thread

import numpy as np
import pytest

from visionflow.core import Event
from visionflow.live import Frame, FrameQueue, check_source
from visionflow.outbox import EventOutbox


def frame(index):
    return Frame("camera",0,index,index/10,0,np.zeros((4,4,3),dtype=np.uint8))


def test_slow_live_consumer_drops_oldest_and_other_stream_keeps_its_frames():
    a,b=FrameQueue(live=True),FrameQueue(live=True)
    a.put(frame(0)); a.put(frame(1)); a.put(frame(2))
    b.put(frame(0))
    assert a.dropped==1 and [a.get().sequence,a.get().sequence]==[1,2]
    assert b.dropped==0 and b.get().sequence==0


def test_blocked_recorded_producer_wakes_on_shutdown():
    queue=FrameQueue(live=False,capacity=1)
    assert queue.put(frame(0))
    results=[]
    thread=Thread(target=lambda:results.append(queue.put(frame(1))))
    thread.start()
    queue.close()
    thread.join(1)
    assert not thread.is_alive() and results==[False]
    assert queue.get().sequence==0 and queue.get() is None


def test_outbox_replays_and_deduplicates_after_restart(tmp_path):
    path=tmp_path/"stream.sqlite3"
    ledger=EventOutbox(path)
    epoch=ledger.next_epoch("camera")
    event=Event("camera",epoch,2,"gate","positive_to_negative",8,1.6,.95)
    cursor=ledger.append("camera",event)
    reopened=EventOutbox(path)
    assert reopened.append("camera",event)==cursor
    assert reopened.events("camera",cursor)==[]
    assert len(reopened.events("camera"))==1
    assert reopened.next_epoch("camera")==epoch+1
    assert reopened.append("camera",replace(event,epoch=epoch+1))>cursor
    with pytest.raises(ValueError,match="differs"):
        reopened.append("camera",replace(event,confidence=.8))


def test_rtsp_endpoint_allowlist():
    allowed=frozenset({"127.0.0.1"})
    check_source("rtsp://127.0.0.1:8554/camera",allowed)
    for value in ("file:///dev/video0","rtsp://example.invalid/feed","rtsp://127.0.0.1:99999/camera"):
        with pytest.raises(ValueError):
            check_source(value,allowed)


def test_two_streams_process_independent_crossings_and_reject_old_epoch(tmp_path):
    from visionflow.cache import Box
    from visionflow.pipeline import Config
    from visionflow.stream_analytics import StreamAnalytics

    def detect(image):
        x=int(image[0,0,0])
        return (Box(x,20,20,30,.99,2),)
    cfg=Config(camera="cam",method="sort",fps=10,
               gates=[dict(name="gate",start=(45,0),end=(45,100),deadband=1)])
    ledger=EventOutbox(tmp_path/"live.sqlite3")
    engines={name:StreamAnalytics(name,cfg,ledger,detect) for name in ("one","two")}
    for i in range(10):
        for name, engine in engines.items():
            image=np.full((100,120,3),15+i*5,dtype=np.uint8)
            engine.accept(Frame(name,0,i,i/10,0,image))
    assert [len(ledger.events(name)) for name in engines]==[1,1]
    engines["one"].accept(Frame("one",1,0,0,0,image))
    assert engines["one"].accept(Frame("one",0,99,9.9,0,image))==[]
    assert engines["two"].epoch==0
