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
        key=[stream,event.epoch,event.frame,event.track,event.line,event.direction]
        event_id=sha256(encode(key).encode()).hexdigest()
        payload=encode(asdict(event))
        with closing(self.connect()) as db, db:
            db.execute("""INSERT INTO outbox(event_id,stream,epoch,payload,committed)
                VALUES (?,?,?,?,?) ON CONFLICT(event_id) DO NOTHING""",
                       (event_id,stream,event.epoch,payload,time()))
            existing=db.execute("SELECT payload,cursor FROM outbox WHERE event_id=?",(event_id,)).fetchone()
            if existing["payload"] != payload:
                raise ValueError("replayed event differs from durable record")
            return existing["cursor"]

    def events(self,stream: str,after: int=0,limit: int=100):
        if after < 0 or not 1 <= limit <= 250:
            raise ValueError("invalid event cursor or limit")
        with closing(self.connect()) as db:
            return [{"cursor":row["cursor"],"event_id":row["event_id"],"event":json.loads(row["payload"]),
                     "committed":row["committed"]}
                    for row in db.execute(
                        "SELECT * FROM outbox WHERE stream=? AND cursor>? ORDER BY cursor LIMIT ?",
                        (stream,after,limit))]
