"""SQLite-backed local jobs, immutable artifacts, and review history."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import time
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
    suffix TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL,
    metadata TEXT NOT NULL, created REAL NOT NULL, UNIQUE(kind, sha256)
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, request_id TEXT UNIQUE, fingerprint TEXT NOT NULL,
    video_id TEXT NOT NULL REFERENCES assets(id), cache_id TEXT REFERENCES assets(id),
    config TEXT NOT NULL, status TEXT NOT NULL
        CHECK(status IN ('queued','running','succeeded','failed','canceled')),
    created REAL NOT NULL, started REAL, finished REAL, cancel INTEGER NOT NULL DEFAULT 0,
    progress TEXT, summary TEXT, error TEXT,
    parent TEXT REFERENCES jobs(id)
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, created, id);
CREATE TABLE IF NOT EXISTS events (
    job TEXT NOT NULL REFERENCES jobs(id), seq INTEGER NOT NULL,
    gate TEXT NOT NULL, direction TEXT NOT NULL, category INTEGER NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY(job, seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS reviews (
    job TEXT NOT NULL, seq INTEGER NOT NULL, revision INTEGER NOT NULL,
    decision TEXT NOT NULL CHECK(decision IN ('accepted','rejected','open')),
    note TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(job, seq, revision),
    FOREIGN KEY(job, seq) REFERENCES events(job, seq)
) WITHOUT ROWID;
PRAGMA user_version=1;
"""

ARTIFACTS = {
    "annotated.mp4": "video/mp4",
    "events.jsonl": "application/x-ndjson",
    "events.csv": "text/csv",
    "profile.jsonl": "application/x-ndjson",
    "profile_detail.jsonl": "application/x-ndjson",
    "zone_events.jsonl": "application/x-ndjson",
    "tracks.jsonl": "application/x-ndjson",
    "manifest.json": "application/json",
}


class Missing(Exception):
    pass


class Conflict(Exception):
    pass


class QueueFull(Exception):
    pass


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def asset_row(row):
    result = dict(row)
    result["metadata"] = json.loads(result["metadata"])
    return result


def job_row(row):
    result = dict(row)
    for field in ("config", "progress", "summary"):
        if result[field] is not None:
            result[field] = json.loads(result[field])
    result["cancel"] = bool(result["cancel"])
    result.pop("fingerprint")
    return result


@dataclass(frozen=True)
class Workspace:
    root: Path
    max_active: int = 16

    def prepare(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("assets", "runs", "staging"):
            (self.root / name).mkdir(exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            if db.execute("PRAGMA user_version").fetchone()[0] not in (0, 1):
                raise RuntimeError("workspace schema is newer than this application")
            db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(self.root / "workspace.sqlite3", timeout=10, isolation_level=None, check_same_thread=False)
        db.row_factory = sqlite3.Row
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

    def _get(self, table, key):
        # Internal callers only use these two fixed table names.
        query = {"assets": "SELECT * FROM assets WHERE id=?",
                 "jobs": "SELECT * FROM jobs WHERE id=?"}[table]
        with closing(self.connect()) as db:
            row = db.execute(query, (key,)).fetchone()
        if row is None:
            raise Missing(f"{table.removesuffix('s')} does not exist")
        return row

    def asset(self, key):
        return asset_row(self._get("assets", key))

    def asset_path(self, asset):
        return self.root / "assets" / (asset["id"]+asset["suffix"])

    def assets(self, limit):
        with closing(self.connect()) as db:
            return [asset_row(r) for r in db.execute(
                "SELECT * FROM assets ORDER BY created DESC,id DESC LIMIT ?", (limit,))]

    def register(self, temporary, *, kind, name, suffix, digest, size, metadata):
        with self.transaction() as db:
            existing = db.execute("SELECT * FROM assets WHERE kind=? AND sha256=?",
                                  (kind, digest)).fetchone()
            if existing:
                return asset_row(existing)
            key = uuid4().hex
            temporary.rename(self.asset_path({"id": key, "suffix": suffix}))
            db.execute("INSERT INTO assets VALUES (?,?,?,?,?,?,?,?)",
                       (key, kind, name, suffix, digest, size, encode(metadata), time()))
            return asset_row(db.execute("SELECT * FROM assets WHERE id=?", (key,)).fetchone())

    def job(self, key):
        return job_row(self._get("jobs", key))

    def jobs(self, limit, before=None):
        with closing(self.connect()) as db:
            if before is None:
                rows = db.execute("SELECT * FROM jobs ORDER BY created DESC,id DESC LIMIT ?", (limit,))
            else:
                cursor = db.execute("SELECT created,id FROM jobs WHERE id=?", (before,)).fetchone()
                if cursor is None:
                    raise Missing("job cursor does not exist")
                rows = db.execute(
                    "SELECT * FROM jobs WHERE (created,id)<(?,?) ORDER BY created DESC,id DESC LIMIT ?",
                    (*cursor, limit))
            return [job_row(r) for r in rows]

    def submit(self, video, cache, config, request_id=None, parent=None):
        spec = encode([video, cache, config, parent])
        fingerprint = sha256(spec.encode()).hexdigest()
        with self.transaction() as db:
            if request_id:
                old = db.execute("SELECT * FROM jobs WHERE request_id=?", (request_id,)).fetchone()
                if old:
                    if old["fingerprint"] != fingerprint:
                        raise Conflict("request ID already belongs to different inputs")
                    return job_row(old)
            active = db.execute(
                "SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            if active >= self.max_active:
                raise QueueFull("pending job limit reached")
            for asset, kind in ((video, "video"), (cache, "cache")):
                if asset is not None and not db.execute(
                    "SELECT 1 FROM assets WHERE id=? AND kind=?", (asset, kind)).fetchone():
                    raise Missing(f"{kind} asset does not exist")
            key = uuid4().hex
            db.execute("""INSERT INTO jobs (id,request_id,fingerprint,video_id,cache_id,config,
                          status,created,parent) VALUES (?,?,?,?,?,?,'queued',?,?)""",
                       (key, request_id, fingerprint, video, cache, encode(config), time(), parent))
            return job_row(db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone())

    def claim(self):
        with self.transaction() as db:
            row = db.execute(
                "SELECT id FROM jobs WHERE status='queued' ORDER BY created,id LIMIT 1").fetchone()
            if row is None:
                return None
            key = row["id"]
            db.execute("UPDATE jobs SET status='running',started=? WHERE id=?", (time(), key))
            return job_row(db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone())

    def update_progress(self, key, record):
        with closing(self.connect()) as db:
            db.execute("UPDATE jobs SET progress=? WHERE id=? AND status='running'", (encode(record), key))

    def cancel(self, key):
        with self.transaction() as db:
            row = db.execute("SELECT status FROM jobs WHERE id=?", (key,)).fetchone()
            if row is None:
                raise Missing("job does not exist")
            if row["status"] == "queued":
                db.execute("UPDATE jobs SET status='canceled',cancel=1,finished=? WHERE id=?", (time(), key))
            elif row["status"] == "running":
                db.execute("UPDATE jobs SET cancel=1 WHERE id=?", (key,))
            elif row["status"] != "canceled":
                raise Conflict("job is already finished")
            return job_row(db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone())

    def fail(self, key, message):
        with closing(self.connect()) as db:
            db.execute("""UPDATE jobs SET status=CASE cancel WHEN 1 THEN 'canceled' ELSE 'failed' END,
                       finished=?,error=CASE cancel WHEN 1 THEN NULL ELSE ? END
                       WHERE id=? AND status='running'""", (time(), message, key))

    def recover(self):
        """Called under the service lock, before accepting work."""
        with closing(self.connect()) as db:
            db.execute("""UPDATE jobs SET status=CASE cancel WHEN 1 THEN 'canceled' ELSE 'failed' END,
                       finished=?,error=CASE cancel WHEN 1 THEN NULL ELSE 'Worker interrupted' END
                       WHERE status='running'""", (time(),))

    def publish(self, key, staging, summary):
        with self.transaction() as db:
            row = db.execute("SELECT status,cancel FROM jobs WHERE id=?", (key,)).fetchone()
            if row is None or row["status"] != "running" or row["cancel"]:
                raise Conflict("job is no longer publishable")
            with (staging / "events.jsonl").open() as source:
                db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)", (
                    (key, index, event["line"], event["direction"], event["category"], line)
                    for index, line in enumerate(source) for event in [json.loads(line)]))
            staging.rename(self.root / "runs" / key)
            db.execute("UPDATE jobs SET status='succeeded',finished=?,summary=? WHERE id=?",
                       (time(), encode(summary), key))

    def artifact(self, key, name):
        if name not in ARTIFACTS or self.job(key)["status"] != "succeeded":
            raise Missing("artifact is unavailable")
        path = self.root / "runs" / key / name
        if not path.is_file():
            raise Missing("artifact is unavailable")
        return path

    def events(self, key, after, limit, gate=None, direction=None):
        self.job(key)
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT e.seq,e.payload,r.revision,r.decision,r.note
                FROM events AS e LEFT JOIN reviews AS r
                    ON r.job=e.job AND r.seq=e.seq AND r.revision=
                        (SELECT MAX(revision) FROM reviews WHERE job=e.job AND seq=e.seq)
                WHERE e.job=? AND e.seq>? AND (? IS NULL OR e.gate=?)
                    AND (? IS NULL OR e.direction=?)
                ORDER BY e.seq LIMIT ?""",
                              (key, after, gate, gate, direction, direction, limit))
            return [{"sequence": row["seq"], "event": json.loads(row["payload"]),
                     "review": {"revision": row["revision"] or 0,
                                "decision": row["decision"] or "open", "note": row["note"] or ""}}
                    for row in rows]

    def review(self, key, seq, revision, decision, note):
        with self.transaction() as db:
            if not db.execute("SELECT 1 FROM events WHERE job=? AND seq=?", (key, seq)).fetchone():
                raise Missing("event does not exist")
            latest = db.execute("SELECT MAX(revision) FROM reviews WHERE job=? AND seq=?",
                                (key, seq)).fetchone()[0] or 0
            if revision != latest:
                raise Conflict("review changed; refresh before updating")
            db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?)",
                       (key, seq, revision+1, decision, note, time()))
        return {"revision": revision+1, "decision": decision, "note": note}

    def review_history(self, key, seq):
        with closing(self.connect()) as db:
            if not db.execute("SELECT 1 FROM events WHERE job=? AND seq=?", (key, seq)).fetchone():
                raise Missing("event does not exist")
            return [dict(row) for row in db.execute(
                "SELECT revision,decision,note,created FROM reviews WHERE job=? AND seq=? "
                "ORDER BY revision DESC LIMIT 100", (key, seq))]

    def export_review(self, key):
        """Stream a consistent snapshot of reviewed events."""
        with closing(self.connect()) as db:
            cursor = db.execute("""SELECT e.seq,e.payload,r.revision,r.decision,r.note,r.created
                FROM events AS e JOIN reviews AS r
                    ON r.job=e.job AND r.seq=e.seq AND r.revision=
                        (SELECT MAX(revision) FROM reviews WHERE job=e.job AND seq=e.seq)
                WHERE e.job=? ORDER BY e.seq""", (key,))
            for row in cursor:
                yield encode({"sequence": row["seq"], "event": json.loads(row["payload"]),
                              "review": {field: row[field] for field in
                                         ("revision", "decision", "note", "created")}})+"\n"

    def compare(self, baseline_id, candidate_id):
        baseline, candidate = self.job(baseline_id), self.job(candidate_id)
        if baseline["status"] != "succeeded" or candidate["status"] != "succeeded":
            raise Conflict("comparison requires two completed runs")
        if baseline["video_id"] != candidate["video_id"]:
            raise Conflict("comparison requires the same source video")
        def gates(job):
            return sorted(job["config"]["gates"], key=lambda gate: gate["name"])
        if gates(baseline) != gates(candidate):
            raise Conflict("comparison requires matching gate configurations")
        def counts(job):
            result = {}
            for row in job["summary"]["counts"]:
                key = row["gate"], row["direction"]
                result[key] = result.get(key, 0)+row["count"]
            return result
        left, right = counts(baseline), counts(candidate)
        return {"baseline_id": baseline_id, "candidate_id": candidate_id,
                "same_cache": baseline["cache_id"] is not None and baseline["cache_id"] == candidate["cache_id"],
                "baseline_core_fps": baseline["summary"]["core_fps"],
                "candidate_core_fps": candidate["summary"]["core_fps"],
                "counts": [{"gate": gate, "direction": direction,
                            "baseline": left.get((gate,direction),0),
                            "candidate": right.get((gate,direction),0),
                            "delta": right.get((gate,direction),0)-left.get((gate,direction),0)}
                           for gate,direction in sorted(left.keys()|right.keys())]}
