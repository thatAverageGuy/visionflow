"""SQLite ledger for live cameras, rules, alerts, evidence, users and audit.

One WAL database is shared by the web service and one process per camera. The
event outbox lives in the same file so retention and queries see one truth.
"""
from contextlib import closing, contextmanager
from hashlib import scrypt, sha256
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
from time import time
from uuid import uuid4

import numpy as np

from .delivery import DeliveryQueue, Destination
from .outbox import EventOutbox
from .workspace import Conflict, Missing, encode

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, url TEXT NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL, fps REAL NOT NULL,
    config TEXT, rules TEXT NOT NULL DEFAULT '[]', enabled INTEGER NOT NULL DEFAULT 0,
    event_days INTEGER NOT NULL DEFAULT 90, evidence_days INTEGER NOT NULL DEFAULT 14,
    revision INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, camera TEXT NOT NULL,
    rule TEXT NOT NULL, kind TEXT NOT NULL, epoch INTEGER NOT NULL, stamp REAL NOT NULL,
    wall REAL NOT NULL, payload TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'open'
        CHECK(state IN ('open','confirmed','false_alarm')),
    note TEXT NOT NULL DEFAULT '', reviewed REAL, reviewer TEXT
);
CREATE INDEX IF NOT EXISTS alerts_camera ON alerts(camera, seq);
CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY, camera TEXT NOT NULL, epoch INTEGER NOT NULL,
    start REAL NOT NULL, finish REAL NOT NULL, wall REAL NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('recording','ready','interrupted'))
);
CREATE INDEX IF NOT EXISTS clips_lookup ON clips(camera, epoch, start);
CREATE TABLE IF NOT EXISTS objects (
    id TEXT PRIMARY KEY, camera TEXT NOT NULL, epoch INTEGER NOT NULL, track INTEGER NOT NULL,
    category INTEGER NOT NULL, first REAL NOT NULL, last REAL NOT NULL,
    first_wall REAL NOT NULL, last_wall REAL NOT NULL, places TEXT NOT NULL,
    thumb INTEGER NOT NULL, embedding BLOB
);
CREATE INDEX IF NOT EXISTS objects_time ON objects(camera, first_wall);
CREATE INDEX IF NOT EXISTS objects_track ON objects(camera, epoch, track);
CREATE TABLE IF NOT EXISTS heat (
    camera TEXT NOT NULL, hour INTEGER NOT NULL, cells BLOB NOT NULL, PRIMARY KEY(camera, hour)
);
CREATE TABLE IF NOT EXISTS users (
    name TEXT PRIMARY KEY, role TEXT NOT NULL CHECK(role IN ('admin','viewer')),
    salt BLOB NOT NULL, hash BLOB NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY, user TEXT NOT NULL REFERENCES users(name) ON DELETE CASCADE,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, wall REAL NOT NULL, user TEXT NOT NULL,
    action TEXT NOT NULL, target TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS destinations (
    id TEXT PRIMARY KEY, payload TEXT NOT NULL, secret TEXT, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS assessments (
    id TEXT PRIMARY KEY, job TEXT NOT NULL, camera TEXT NOT NULL, reviewer TEXT NOT NULL,
    labels TEXT NOT NULL, report TEXT NOT NULL, created REAL NOT NULL
);
"""
SESSION_SECONDS = 12*3600


def password_hash(password: str, salt: bytes) -> bytes:
    return scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64*1024**2)


def camera_row(row):
    result = dict(row)
    result["config"] = json.loads(result["config"]) if result["config"] else None
    result["rules"] = json.loads(result["rules"])
    result["enabled"] = bool(result["enabled"])
    return result


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / "platform.sqlite3"

    def prepare(self):
        self.root.mkdir(parents=True, exist_ok=True)
        # Camera URLs can carry credentials, so only the service account reads this.
        os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        self.path.chmod(0o600)
        self.outbox = EventOutbox(self.path)
        self.deliveries = DeliveryQueue(self.path)
        with closing(self.connect()) as db:
            db.executescript(SCHEMA)

    def connect(self, *, durable=True):
        """Non-durable commits survive a process crash but may be lost on power failure."""
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        if not durable:
            db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def transaction(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def rows(self, query, *values):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(query, values)]

    # Cameras -----------------------------------------------------------------
    def add_camera(self, name, url, width, height, fps):
        key = uuid4().hex
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM cameras WHERE name=?", (name,)).fetchone():
                raise Conflict("a camera with this name already exists")
            db.execute("INSERT INTO cameras (id,name,url,width,height,fps,created) VALUES (?,?,?,?,?,?,?)",
                       (key, name, url, width, height, fps, time()))
        return self.camera(key)

    def cameras(self):
        return [camera_row(row) for row in self.rows("SELECT * FROM cameras ORDER BY created,id")]

    def camera(self, key):
        rows = self.rows("SELECT * FROM cameras WHERE id=?", key)
        if not rows:
            raise Missing("camera does not exist")
        return camera_row(rows[0])

    def update_camera(self, key, revision, **fields):
        allowed = {"config", "rules", "enabled", "event_days", "evidence_days"}
        if not fields or fields.keys()-allowed:
            raise ValueError("unsupported camera fields")
        values = [encode(v) if k in ("config", "rules") else v for k, v in fields.items()]
        with self.transaction() as db:
            row = db.execute("SELECT revision FROM cameras WHERE id=?", (key,)).fetchone()
            if row is None:
                raise Missing("camera does not exist")
            if row["revision"] != revision:
                raise Conflict("camera changed; refresh before updating")
            # Field names come from the fixed set above.
            db.execute(f"UPDATE cameras SET {','.join(k+'=?' for k in fields)},revision=revision+1 WHERE id=?",
                       (*values, key))
        return self.camera(key)

    def delete_camera(self, key):
        """Remove a camera and every record derived from it. Files are the caller's."""
        with self.transaction() as db:
            if not db.execute("DELETE FROM cameras WHERE id=?", (key,)).rowcount:
                raise Missing("camera does not exist")
            db.execute("DELETE FROM alerts WHERE camera=?", (key,))
            db.execute("DELETE FROM clips WHERE camera=?", (key,))
            db.execute("DELETE FROM objects WHERE camera=?", (key,))
            db.execute("DELETE FROM heat WHERE camera=?", (key,))
            db.execute("DELETE FROM outbox WHERE stream=? AND cursor<(SELECT MAX(cursor) FROM outbox)", (key,))

    def set_status(self, key, state, detail):
        """Health is disposable, so it stays out of the database and its write lock."""
        path = self.root / "cameras" / key / "status.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"status-{os.getpid()}.tmp")
        temporary.write_text(encode({**detail, "state": state, "heartbeat": time()}))
        temporary.replace(path)

    def status(self, key):
        try:
            return json.loads((self.root / "cameras" / key / "status.json").read_text())
        except FileNotFoundError:
            return {}

    # Events and alerts -------------------------------------------------------
    def counts(self, camera, since, until, bucket=3600, shift=0):
        """Crossings per time bucket, line, direction and class.

        ``shift`` is seconds east of UTC, so buckets start on local hours and days.
        """
        return self.rows("""SELECT CAST((committed+?)/? AS INTEGER)*?-? AS bucket,
                json_extract(payload,'$.line') AS line, json_extract(payload,'$.direction') AS direction,
                json_extract(payload,'$.category') AS category, COUNT(*) AS count
            FROM outbox WHERE stream=? AND committed>=? AND committed<?
                AND json_extract(payload,'$.line') IS NOT NULL
            GROUP BY 1,2,3,4 ORDER BY 1,2,3,4""", shift, bucket, bucket, shift, camera, since, until)

    def recent_events(self, camera, before=None, limit=50):
        rows = self.rows("""SELECT cursor,epoch,payload,committed FROM outbox
            WHERE stream=? AND (? IS NULL OR cursor<?) ORDER BY cursor DESC LIMIT ?""",
                         camera, before, before, limit)
        return [{"cursor": r["cursor"], "event": json.loads(r["payload"]), "wall": r["committed"],
                 "clip": self.clip_for(camera, r["epoch"], json.loads(r["payload"])["time"])} for r in rows]

    def add_alert(self, camera, epoch, alert, destinations=()):
        """Persist an alert once and queue its notifications.

        A crash between the two commits keeps the alert but may skip its message."""
        key = sha256(encode([camera, epoch, alert["rule_id"], alert["frame"], alert["track"],
                             alert["place"]]).encode()).hexdigest()[:32]
        with self.transaction() as db:
            added = db.execute("""INSERT INTO alerts (id,camera,rule,kind,epoch,stamp,wall,payload)
                VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
                               (key, camera, alert["rule_name"], alert["kind"], epoch, alert["stamp"],
                                alert["wall_time"], encode(alert))).rowcount
            name = db.execute("SELECT name FROM cameras WHERE id=?", (camera,)).fetchone()
        for destination in destinations if added else ():
            self.deliveries.enqueue(key, destination, {
                "schema": "visionflow.alert/v1", "alert_id": key, "camera_id": camera,
                "camera": name["name"] if name else None, "epoch": epoch, **alert})
        return key if added else None

    def add_destination(self, destination):
        secret = destination.secret.get_secret_value() if destination.secret else None
        with closing(self.connect()) as db:
            db.execute("INSERT INTO destinations VALUES (?,?,?,?)",
                       (destination.id, encode(destination.model_dump(mode="json")), secret, time()))

    def destinations(self):
        return [Destination.model_validate(json.loads(row["payload"]) | {"secret": row["secret"]})
                for row in self.rows("SELECT * FROM destinations ORDER BY created")]

    def destination(self, key):
        return next((d for d in self.destinations() if d.id == key), None)

    def delete_destination(self, key):
        with closing(self.connect()) as db:
            if not db.execute("DELETE FROM destinations WHERE id=?", (key,)).rowcount:
                raise Missing("destination does not exist")

    def alert(self, key):
        rows = self.alerts(key=key, limit=1)
        if not rows:
            raise Missing("alert does not exist")
        return rows[0]

    def alerts(self, *, camera=None, state=None, before=None, key=None, limit=50):
        rows = self.rows("""SELECT a.*,c.name AS camera_name FROM alerts a JOIN cameras c ON c.id=a.camera
            WHERE (? IS NULL OR a.camera=?) AND (? IS NULL OR a.state=?) AND (? IS NULL OR a.seq<?)
                AND (? IS NULL OR a.id=?) ORDER BY a.seq DESC LIMIT ?""",
                         camera, camera, state, state, before, before, key, key, limit)
        for row in rows:
            row["payload"] = json.loads(row["payload"])
            row["clip"] = self.clip_for(row["camera"], row["epoch"], row["stamp"])
        return rows

    def review_alert(self, key, state, note, user):
        with closing(self.connect()) as db:
            if not db.execute("UPDATE alerts SET state=?,note=?,reviewed=?,reviewer=? WHERE id=?",
                              (state, note, time() if state != "open" else None, user, key)).rowcount:
                raise Missing("alert does not exist")
        return self.alert(key)

    # Evidence ----------------------------------------------------------------
    def open_clip(self, key, camera, epoch, start, finish, wall):
        with closing(self.connect(durable=False)) as db:
            db.execute("INSERT INTO clips VALUES (?,?,?,?,?,?,'recording')",
                       (key, camera, epoch, start, finish, wall))

    def update_clip(self, key, finish, state):
        with closing(self.connect(durable=False)) as db:
            db.execute("UPDATE clips SET finish=?,state=? WHERE id=?", (finish, state, key))

    def recover_clips(self, camera):
        with closing(self.connect()) as db:
            db.execute("UPDATE clips SET state='interrupted' WHERE camera=? AND state='recording'", (camera,))

    def clip(self, key):
        rows = self.rows("SELECT * FROM clips WHERE id=?", key)
        if not rows:
            raise Missing("evidence clip does not exist")
        return rows[0]

    def clip_for(self, camera, epoch, stamp):
        rows = self.rows("""SELECT id,start,finish,state FROM clips WHERE camera=? AND epoch=?
            AND start<=? AND finish>=? ORDER BY start DESC LIMIT 1""", camera, epoch, stamp, stamp)
        return {"id": rows[0]["id"], "state": rows[0]["state"],
                "offset": max(0, stamp-rows[0]["start"])} if rows else None

    def expire(self, now=None):
        """Apply retention. Returns the (camera, clip) files the caller must delete."""
        now = now or time()
        stale = []
        with self.transaction() as db:
            for cam in db.execute("SELECT id,event_days,evidence_days FROM cameras").fetchall():
                stale += [(cam["id"], row["id"]) for row in db.execute(
                    "SELECT id FROM clips WHERE camera=? AND wall<? AND state!='recording'",
                    (cam["id"], now-cam["evidence_days"]*86400))]
                cutoff = now-cam["event_days"]*86400
                # The newest row stays so SQLite never reissues a cursor a client has seen.
                db.execute("""DELETE FROM outbox WHERE stream=? AND committed<?
                              AND cursor<(SELECT MAX(cursor) FROM outbox)""", (cam["id"], cutoff))
                db.execute("DELETE FROM alerts WHERE camera=? AND wall<?", (cam["id"], cutoff))
            db.executemany("DELETE FROM clips WHERE id=?", [(key,) for _, key in stale])
            db.execute("DELETE FROM sessions WHERE expires<?", (now,))
        return stale

    # Search ------------------------------------------------------------------
    def save_observations(self, camera, records=(), heat=()):
        """Write object records and add to the hourly grids in one cheap commit.

        It does not wait for the disk: these can be lost on power failure, and
        they must never hold up the commit of an event."""
        with closing(self.connect(durable=False)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany("""INSERT INTO objects (id,camera,epoch,track,category,first,last,first_wall,
                    last_wall,places,thumb) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET category=excluded.category,last=excluded.last,
                    last_wall=excluded.last_wall,places=excluded.places,thumb=excluded.thumb""",
                           [(r["id"], camera, r["epoch"], r["track"], r["category"], r["first"], r["last"],
                             r["first_wall"], r["last_wall"], encode(r["places"]), r["thumb"]) for r in records])
            for hour, cells in heat:
                row = db.execute("SELECT cells FROM heat WHERE camera=? AND hour=?", (camera, hour)).fetchone()
                if row is not None:
                    cells = cells+np.frombuffer(row["cells"], np.uint32).reshape(cells.shape)
                db.execute("INSERT OR REPLACE INTO heat VALUES (?,?,?)",
                           (camera, hour, cells.astype(np.uint32).tobytes()))
            db.execute("COMMIT")

    def save_object(self, camera, record):
        self.save_observations(camera, records=(record,))

    def add_heat(self, camera, hour, cells):
        """Add to an hour's grid of where objects stood."""
        self.save_observations(camera, heat=((hour, cells),))

    def heatmap(self, camera, since, until, shape):
        total = np.zeros(shape, np.int64)
        for row in self.rows("SELECT cells FROM heat WHERE camera=? AND hour>=? AND hour<=?",
                             camera, int(since//3600), int(until//3600)):
            total += np.frombuffer(row["cells"], np.uint32).reshape(shape)
        return total

    def search_events(self, *, camera=None, kind=None, place=None, categories=None, direction=None,
                      since=None, until=None, before=None, limit=50):
        """Stored events matching every given filter, newest first.

        Area events carry no object class, so it comes from the object's record.
        """
        query = """SELECT * FROM (
            SELECT e.cursor, e.stream AS camera, e.epoch, e.committed AS wall, e.payload,
                COALESCE(json_extract(e.payload,'$.kind'), 'crossing') AS kind,
                COALESCE(json_extract(e.payload,'$.line'), json_extract(e.payload,'$.zone')) AS place,
                json_extract(e.payload,'$.direction') AS direction, o.id AS object, o.thumb,
                COALESCE(json_extract(e.payload,'$.category'), o.category) AS category
            FROM outbox e LEFT JOIN objects o ON o.id=(
                SELECT id FROM objects WHERE camera=e.stream AND epoch=e.epoch
                    AND track=json_extract(e.payload,'$.track')
                    AND json_extract(e.payload,'$.time') BETWEEN first-1 AND last+3
                ORDER BY first DESC LIMIT 1)
            WHERE (:camera IS NULL OR e.stream=:camera) AND (:since IS NULL OR e.committed>=:since)
                AND (:until IS NULL OR e.committed<:until) AND (:before IS NULL OR e.cursor<:before)
            ) WHERE (:kind IS NULL OR kind=:kind) AND (:place IS NULL OR place=:place)
                AND (:direction IS NULL OR direction=:direction)"""
        values = dict(camera=camera, kind=kind, place=place, direction=direction, since=since,
                      until=until, before=before, limit=limit)
        if categories:
            names = [f"c{i}" for i in range(len(categories))]
            query += f" AND category IN ({','.join(':'+n for n in names)})"
            values |= dict(zip(names, categories))
        with closing(self.connect()) as db:
            rows = [dict(r) for r in db.execute(query+" ORDER BY cursor DESC LIMIT :limit", values)]
        for row in rows:
            row["event"] = json.loads(row.pop("payload"))
            row["clip"] = self.clip_for(row["camera"], row["epoch"], row["event"]["time"])
        return rows

    def objects(self, *, camera=None, place=None, categories=None, since=None, until=None, before=None,
                limit=50, key=None, with_embedding=False):
        """Objects in view at any moment of the time window, newest first."""
        query = f"""SELECT rowid AS cursor, id, camera, category, epoch, first, last, first_wall, last_wall, places, thumb
            {", embedding" if with_embedding else ""} FROM objects WHERE (:camera IS NULL OR camera=:camera)
            AND (:since IS NULL OR last_wall>=:since) AND (:until IS NULL OR first_wall<:until)
            AND (:before IS NULL OR rowid<:before) AND (:key IS NULL OR id=:key)
            AND (:place IS NULL OR EXISTS (SELECT 1 FROM json_each(places) WHERE value=:place))"""
        values = dict(camera=camera, place=place, since=since, until=until, before=before, key=key, limit=limit)
        if categories:
            names = [f"c{i}" for i in range(len(categories))]
            query += f" AND category IN ({','.join(':'+n for n in names)})"
            values |= dict(zip(names, categories))
        if with_embedding:
            query += " AND embedding IS NOT NULL"
        with closing(self.connect()) as db:
            rows = [dict(r) for r in db.execute(query+" ORDER BY rowid DESC LIMIT :limit", values)]
        for row in rows:
            row["places"], row["thumb"] = json.loads(row["places"]), bool(row["thumb"])
        return rows

    def trends(self, camera, since, shift=0):
        """Objects first seen per local day, hour of day and class."""
        return self.rows("""SELECT CAST((first_wall+?)/86400 AS INTEGER)*86400-? AS day,
                CAST((first_wall+?)/3600 AS INTEGER)%24 AS hour, category, COUNT(*) AS count
            FROM objects WHERE camera=? AND first_wall>=? GROUP BY 1,2,3 ORDER BY 1,2,3""",
                         shift, shift, shift, camera, since)

    def unindexed(self, limit=32):
        """Objects with a picture but no search vector, once they have left view."""
        return self.rows("""SELECT id,camera FROM objects WHERE thumb=1 AND embedding IS NULL
            AND last_wall<? LIMIT ?""", time()-5, limit)

    def set_embedding(self, key, vector):
        """An empty vector marks a picture that cannot be read."""
        with closing(self.connect()) as db:
            db.execute("UPDATE objects SET embedding=? WHERE id=? AND thumb=1", (vector, key))

    def expire_objects(self, now=None):
        """Records follow event retention; pictures follow the shorter evidence retention."""
        now = now or time()
        stale = []
        with self.transaction() as db:
            for cam in db.execute("SELECT id,event_days,evidence_days FROM cameras").fetchall():
                records, pictures = now-cam["event_days"]*86400, now-cam["evidence_days"]*86400
                stale += [(cam["id"], row["id"]) for row in db.execute(
                    "SELECT id FROM objects WHERE camera=? AND thumb=1 AND (last_wall<? OR last_wall<?)",
                    (cam["id"], records, pictures))]
                db.execute("DELETE FROM objects WHERE camera=? AND last_wall<?", (cam["id"], records))
                db.execute("DELETE FROM heat WHERE camera=? AND hour<?", (cam["id"], int(records//3600)))
                db.execute("UPDATE objects SET thumb=0,embedding=NULL WHERE camera=? AND last_wall<?",
                           (cam["id"], pictures))
        return stale

    # Accuracy ----------------------------------------------------------------
    def add_assessment(self, job, camera, reviewer, labels, report):
        key = uuid4().hex
        with closing(self.connect()) as db:
            db.execute("INSERT INTO assessments VALUES (?,?,?,?,?,?,?)",
                       (key, job, camera, reviewer, encode(labels), encode(report), time()))
        return self.assessments(key=key)[0]

    def assessments(self, job=None, camera=None, key=None):
        rows = self.rows("""SELECT * FROM assessments WHERE (? IS NULL OR job=?) AND (? IS NULL OR camera=?)
            AND (? IS NULL OR id=?) ORDER BY created DESC LIMIT 200""", job, job, camera, camera, key, key)
        for row in rows:
            row["labels"], row["report"] = json.loads(row["labels"]), json.loads(row["report"])
        return rows

    # Access ------------------------------------------------------------------
    def set_user(self, name, password, role):
        if not name or len(name) > 60 or role not in ("admin", "viewer"):
            raise ValueError("invalid user name or role")
        if len(password) < 10:
            raise ValueError("use a password of at least 10 characters")
        salt = secrets.token_bytes(16)
        with self.transaction() as db:
            db.execute("DELETE FROM sessions WHERE user=?", (name,))
            db.execute("""INSERT INTO users VALUES (?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET
                          role=excluded.role,salt=excluded.salt,hash=excluded.hash""",
                       (name, role, salt, password_hash(password, salt), time()))

    def delete_user(self, name):
        with self.transaction() as db:
            if not db.execute("DELETE FROM users WHERE name=?", (name,)).rowcount:
                raise Missing("user does not exist")

    def has_users(self):
        return bool(self.rows("SELECT 1 FROM users LIMIT 1"))

    def sign_in(self, name, password):
        rows = self.rows("SELECT * FROM users WHERE name=?", name)
        # Hash even for unknown names so timing does not reveal which users exist.
        salt, expected = (rows[0]["salt"], rows[0]["hash"]) if rows else (b"0"*16, b"0"*64)
        if not hmac.compare_digest(password_hash(password, salt), expected) or not rows:
            return None
        token = secrets.token_urlsafe(32)
        with closing(self.connect()) as db:
            db.execute("INSERT INTO sessions VALUES (?,?,?)",
                       (sha256(token.encode()).hexdigest(), name, time()+SESSION_SECONDS))
        return token

    def session(self, token):
        rows = self.rows("""SELECT u.name,u.role FROM sessions s JOIN users u ON u.name=s.user
            WHERE s.token=? AND s.expires>?""", sha256(token.encode()).hexdigest(), time())
        return rows[0] if rows else None

    def sign_out(self, token):
        with closing(self.connect()) as db:
            db.execute("DELETE FROM sessions WHERE token=?", (sha256(token.encode()).hexdigest(),))

    def log(self, user, action, target=""):
        with closing(self.connect()) as db:
            db.execute("INSERT INTO audit (wall,user,action,target) VALUES (?,?,?,?)",
                       (time(), user, action, target))
