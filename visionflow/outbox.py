"""Transactional event journal for local restart and delivery replay."""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import time

from .core import Event
from .workspace import encode
from .zones import ZoneEvent


class EventOutbox:
    def __init__(self,path: Path):
        self.path=path
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS epochs (stream TEXT PRIMARY KEY, epoch INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS outbox (
                    cursor INTEGER PRIMARY KEY, event_id TEXT UNIQUE NOT NULL,
                    stream TEXT NOT NULL, epoch INTEGER NOT NULL,
                    payload TEXT NOT NULL, committed REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS stream_cursor ON outbox(stream,cursor);
            """)

    def connect(self):
        db=sqlite3.connect(self.path,timeout=5)
        db.row_factory=sqlite3.Row
        return db

    def next_epoch(self,stream: str):
        with closing(self.connect()) as db, db:
            return db.execute("""INSERT INTO epochs(stream,epoch) VALUES (?,0)
                ON CONFLICT(stream) DO UPDATE SET epoch=epoch+1 RETURNING epoch""",
                              (stream,)).fetchone()[0]

    def append(self,stream: str, event: Event):
        return self.append_frame(stream,event.epoch,event.frame,(event,))[0]

    def append_frame(self, stream: str, epoch: int, frame: int,
                     crossings: tuple[Event,...]=(), zones: tuple[ZoneEvent,...]=()):
        """Commit every transition from a frame in one SQLite transaction."""
        return self.append_batch([(stream,epoch,frame,crossings,zones)])[0]

    @staticmethod
    def records(stream, epoch, frame, crossings, zones):
        rows=[]
        for event in crossings:
            if event.epoch != epoch or event.frame != frame:
                raise ValueError("crossing belongs to another frame")
            rows.append(([stream,epoch,frame,event.track,event.line,event.direction],asdict(event)))
        for event in zones:
            rows.append((["zone",stream,epoch,frame,event.track,event.zone,event.kind],
                         dict(asdict(event),epoch=epoch,frame=frame)))
        return rows

    def append_batch(self, frames) -> list[list[int]]:
        """Commit several frames together; each commit costs a disk flush."""
        batch=[(item[0],item[1],self.records(*item)) for item in frames]
        if not any(rows for _,_,rows in batch):
            return [[] for _ in batch]
        result=[]
        with closing(self.connect()) as db, db:
            committed=time()
            for stream, epoch, rows in batch:
                cursors=[]
                for key, event in rows:
                    event_id=sha256(encode(key).encode()).hexdigest()
                    payload=encode(event)
                    db.execute("""INSERT INTO outbox(event_id,stream,epoch,payload,committed)
                        VALUES (?,?,?,?,?) ON CONFLICT(event_id) DO NOTHING""",
                               (event_id,stream,epoch,payload,committed))
                    existing=db.execute("SELECT payload,cursor FROM outbox WHERE event_id=?",(event_id,)).fetchone()
                    if existing["payload"] != payload:
                        raise ValueError("replayed event differs from durable record")
                    cursors.append(existing["cursor"])
                result.append(cursors)
        return result

    def events(self,stream: str,after: int=0,limit: int=100):
        if after < 0 or not 1 <= limit <= 250:
            raise ValueError("invalid event cursor or limit")
        with closing(self.connect()) as db:
            return [{"cursor":row["cursor"],"event_id":row["event_id"],"event":json.loads(row["payload"]),
                     "committed":row["committed"]}
                    for row in db.execute(
                        "SELECT * FROM outbox WHERE stream=? AND cursor>? ORDER BY cursor LIMIT ?",
                        (stream,after,limit))]
