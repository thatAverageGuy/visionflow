"""Durable at-least-once alert delivery to webhooks and MQTT brokers.

Receivers must deduplicate on ``alert_id``: a crash between the remote accept
and the local commit sends the same alert again.
"""
from collections.abc import Callable, Collection
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
import hashlib
import hmac
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re
from secrets import token_hex
import socket
import sqlite3
import ssl
import struct
from threading import Event, Thread, Timer
from time import time
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .workspace import encode

TIMEOUT_S = 5.0
MAX_BACKOFF_S = 300
GIVE_UP_S = 24*3600
# Longer than one send can take. A crashed claim becomes due again after this.
LEASE_S = 60


class DeliveryError(Exception):
    """Failure text is stored and shown, so it never quotes URLs, secrets or replies."""


class Destination(BaseModel):
    """``secret`` is the webhook HMAC key or the MQTT password.

    It is excluded from dumps, so callers must store it separately.
    """
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    id: str = Field(pattern=r"^[0-9a-f]{32}$")
    name: str = Field(min_length=1, max_length=100)
    kind: Literal["webhook", "mqtt"]
    # Many webhook URLs are themselves credentials.
    url: str | None = Field(default=None, max_length=2048, repr=False)
    host: str | None = Field(default=None, min_length=1, max_length=253)
    port: int | None = Field(default=None, ge=1, le=65535)
    topic: str | None = Field(default=None, min_length=1, max_length=1024)
    username: str | None = Field(default=None, min_length=1, max_length=256)
    secret: SecretStr | None = Field(default=None, exclude=True, repr=False)
    enabled: bool = True

    @model_validator(mode="after")
    def validate_kind(self):
        if self.secret is not None and not 1 <= len(self.secret.get_secret_value()) <= 1024:
            raise ValueError("secret must have 1 to 1024 characters")
        if self.kind == "webhook":
            if self.url is None or any(v is not None for v in (self.host, self.port, self.topic, self.username)):
                raise ValueError("a webhook needs a url and no broker settings")
            split_url(self.url)
            return self
        if self.url is not None or self.host is None or self.topic is None:
            raise ValueError("an MQTT destination needs a host and topic and no url")
        if re.search(r"[+#\x00]", self.topic):
            raise ValueError("a publish topic cannot contain wildcards")
        if self.secret is not None and self.username is None:
            raise ValueError("an MQTT password needs a username")
        self.port = self.port or 1883
        return self


def split_url(url: str):
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError("invalid webhook url") from None
    # Characters outside printable ASCII, and backslashes, are where parsers disagree.
    if (parts.scheme not in ("http", "https") or not parts.hostname or port == 0
            or parts.fragment or not re.fullmatch(r"[!-\[\]-~]+", url)):
        raise ValueError("invalid webhook url")
    if "@" in parts.netloc:
        raise ValueError("webhook url must not contain credentials")
    return parts


def check_destination(destination: Destination, allowed_hosts: Collection[str]) -> tuple[str, int]:
    """Return the exact host and port to dial, or refuse a host outside the allowlist."""
    if destination.kind == "webhook":
        parts = split_url(destination.url)
        host, port = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
    else:
        host, port = destination.host.lower(), destination.port
    if host not in {allowed.lower() for allowed in allowed_hosts}:
        raise DeliveryError("destination host is outside the configured allowlist")
    return host, port


@contextmanager
def connection(host: str, port: int, timeout: float, *, tls: bool = False):
    """Connect, then cap the whole exchange: socket timeouts alone never stop a slow drip."""
    sock = socket.create_connection((host, port), timeout=timeout)
    timer = None
    try:
        if tls:
            sock = ssl.create_default_context().wrap_socket(
                sock, server_hostname=host, do_handshake_on_connect=False)

        def expire():
            with suppress(OSError):
                socket.socket.shutdown(sock, socket.SHUT_RDWR)

        timer = Timer(timeout, expire)
        timer.daemon = True
        timer.start()
        if tls:
            sock.do_handshake()
        yield sock
    finally:
        if timer is not None:
            timer.cancel()
        sock.close()


def send_webhook(destination: Destination, body: str, allowed_hosts: Collection[str], *,
                 timeout: float = TIMEOUT_S, clock: Callable[[], float] = time) -> None:
    """POST a JSON body. Only a 2xx status counts; redirects are never followed."""
    host, port = check_destination(destination, allowed_hosts)
    parts, data = split_url(destination.url), body.encode()
    headers = {"Content-Type": "application/json", "User-Agent": "visionflow", "Connection": "close"}
    if destination.secret is not None:
        stamp = str(int(clock()))
        digest = hmac.new(destination.secret.get_secret_value().encode(),
                          stamp.encode()+b"."+data, hashlib.sha256).hexdigest()
        headers |= {"X-VisionFlow-Timestamp": stamp, "X-VisionFlow-Signature": f"sha256={digest}"}
    default = 443 if parts.scheme == "https" else 80
    literal = f"[{host}]" if ":" in host else host
    headers["Host"] = literal if port == default else f"{literal}:{port}"
    try:
        with connection(host, port, timeout, tls=parts.scheme == "https") as sock:
            http = HTTPConnection(host, port, timeout=timeout)
            http.sock = sock
            http.request("POST", (parts.path or "/")+(f"?{parts.query}" if parts.query else ""),
                         data, headers)
            with http.getresponse() as response:
                status = response.status
    except (OSError, HTTPException, ValueError) as exc:
        raise DeliveryError(f"webhook request failed ({type(exc).__name__})") from None
    if not 200 <= status < 300:
        raise DeliveryError(f"webhook returned HTTP {status}")


def mqtt_text(value: str | bytes) -> bytes:
    data = value.encode() if isinstance(value, str) else value
    return struct.pack("!H", len(data))+data


def mqtt_packet(header: int, body: bytes) -> bytes:
    length, size = len(body), bytearray()
    while True:
        length, digit = divmod(length, 128)
        size.append(digit | (128 if length else 0))
        if not length:
            return bytes((header,))+bytes(size)+body


def read_exact(sock, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = sock.recv(size-len(data))
        if not chunk:
            raise ConnectionError("broker closed the connection")
        data += chunk
    return data


def send_mqtt(destination: Destination, body: str, allowed_hosts: Collection[str], *,
              timeout: float = TIMEOUT_S) -> None:
    """Publish once at QoS 1 over MQTT 3.1.1 and wait for the broker's PUBACK."""
    host, port = check_destination(destination, allowed_hosts)
    # A fresh client id keeps two senders from disconnecting each other.
    flags, credentials = 0x02, mqtt_text("visionflow-"+token_hex(4))
    if destination.username is not None:
        flags |= 0x80
        credentials += mqtt_text(destination.username)
    if destination.secret is not None:
        flags |= 0x40
        credentials += mqtt_text(destination.secret.get_secret_value())
    try:
        with connection(host, port, timeout) as sock:
            sock.sendall(mqtt_packet(0x10, mqtt_text("MQTT")+struct.pack("!BBH", 4, flags, 30)+credentials))
            reply = read_exact(sock, 4)
            if reply[:2] != b"\x20\x02":
                raise DeliveryError("unexpected MQTT reply to CONNECT")
            if reply[3]:
                raise DeliveryError(f"MQTT broker refused the connection (code {reply[3]})")
            sock.sendall(mqtt_packet(0x32, mqtt_text(destination.topic)+b"\x00\x01"+body.encode()))
            if read_exact(sock, 4) != b"\x40\x02\x00\x01":
                raise DeliveryError("unexpected MQTT reply to PUBLISH")
            # The broker owns the message now, so a failed goodbye is not a failure.
            with suppress(OSError):
                sock.sendall(b"\xe0\x00")
    except (OSError, ValueError) as exc:
        raise DeliveryError(f"MQTT publish failed ({type(exc).__name__})") from None


@dataclass(frozen=True)
class Delivery:
    id: int
    alert_id: str
    destination_id: str
    payload: str
    attempts: int
    created: float


class DeliveryQueue:
    """SQLite queue. A claim is a lease, so work in flight at a crash is retried."""

    def __init__(self, path: Path, *, clock: Callable[[], float] = time):
        self.path, self.clock = path, clock
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS deliveries (
                    id INTEGER PRIMARY KEY, alert_id TEXT NOT NULL, destination_id TEXT NOT NULL,
                    payload TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL,
                    due REAL NOT NULL, finished REAL, error TEXT,
                    UNIQUE(alert_id,destination_id)
                );
                CREATE INDEX IF NOT EXISTS state_due ON deliveries(state,due);
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def enqueue(self, alert_id: str, destination_id: str, payload: dict) -> bool:
        """Return False when this alert was already queued; the first payload is kept."""
        if not alert_id or payload.get("alert_id", alert_id) != alert_id:
            raise ValueError("payload carries another alert id")
        body, now = encode(payload | {"alert_id": alert_id}), self.clock()
        with closing(self.connect()) as db, db:
            return db.execute("""INSERT INTO deliveries(alert_id,destination_id,payload,created,due)
                VALUES (?,?,?,?,?) ON CONFLICT(alert_id,destination_id) DO NOTHING""",
                              (alert_id, destination_id, body, now, now)).rowcount == 1

    def claim(self) -> Delivery | None:
        """Lease one due delivery. Fewest attempts first, so a dead endpoint cannot starve others."""
        now = self.clock()
        with closing(self.connect()) as db, db:
            rows = db.execute("""UPDATE deliveries SET due=?, attempts=attempts+1 WHERE id=(
                    SELECT id FROM deliveries WHERE state='pending' AND due<=?
                    ORDER BY attempts,due,id LIMIT 1)
                RETURNING id,alert_id,destination_id,payload,attempts,created""",
                              (now+LEASE_S, now)).fetchall()
        return Delivery(**rows[0]) if rows else None

    def success(self, delivery: Delivery) -> None:
        with closing(self.connect()) as db, db:
            db.execute("UPDATE deliveries SET state='delivered', finished=?, error=NULL WHERE id=?",
                       (self.clock(), delivery.id))

    def failure(self, delivery: Delivery, error: str) -> None:
        """Back off 1 s doubling to 5 min; give up once the alert is a day old."""
        now = self.clock()
        expired = now-delivery.created >= GIVE_UP_S
        delay = min(MAX_BACKOFF_S, 2**min(delivery.attempts-1, 16))
        with closing(self.connect()) as db, db:
            # The attempt number guards against a sender whose lease ran out.
            db.execute("""UPDATE deliveries SET state=?, due=?, finished=?, error=?
                WHERE id=? AND state='pending' AND attempts=?""",
                       ("failed" if expired else "pending", now+delay, now if expired else None,
                        error[:200], delivery.id, delivery.attempts))

    def deliveries(self, limit: int = 100) -> list[dict]:
        """Newest first, for a status view."""
        with closing(self.connect()) as db:
            return [dict(row) | {"payload": json.loads(row["payload"])} for row in db.execute(
                "SELECT * FROM deliveries ORDER BY id DESC LIMIT ?", (limit,))]

    def prune(self, before: float) -> int:
        """Delete finished rows. Their alert ids can then be queued again."""
        with closing(self.connect()) as db, db:
            return db.execute("DELETE FROM deliveries WHERE state!='pending' AND finished<?",
                              (before,)).rowcount


class Dispatcher:
    """One background thread draining the queue. ``lookup`` maps an id to its destination."""

    def __init__(self, queue: DeliveryQueue, lookup: Callable[[str], Destination | None],
                 allowed_hosts: Collection[str], *, poll_s: float = .5, timeout: float = TIMEOUT_S):
        self.queue, self.lookup = queue, lookup
        self.allowed_hosts, self.poll_s, self.timeout = frozenset(allowed_hosts), poll_s, timeout
        self.stop = Event()
        self.last_error: str | None = None
        self.thread = Thread(target=self._run, name="visionflow-delivery", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self, timeout: float = 2*TIMEOUT_S) -> bool:
        """Finish the current send and stop. False means the thread is still busy."""
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout)
        return not self.thread.is_alive()

    def run_once(self) -> bool:
        """Attempt one due delivery; False when nothing was due."""
        delivery = self.queue.claim()
        if delivery is None:
            return False
        try:
            destination = self.lookup(delivery.destination_id)
            # Retried like any failure, so re-enabling within a day still delivers.
            if destination is None or not destination.enabled:
                raise DeliveryError("destination is missing or disabled")
            send = send_webhook if destination.kind == "webhook" else send_mqtt
            send(destination, delivery.payload, self.allowed_hosts, timeout=self.timeout)
        except DeliveryError as exc:
            self.queue.failure(delivery, str(exc))
        except Exception as exc:
            # Foreign exception text can contain credentials.
            self.queue.failure(delivery, f"delivery failed ({type(exc).__name__})")
        else:
            self.queue.success(delivery)
        return True

    def _run(self):
        while not self.stop.is_set():
            try:
                busy = self.run_once()
                self.last_error = None
            except Exception as exc:
                # A locked or full database must not end delivery for good.
                self.last_error, busy = type(exc).__name__, False
            if not busy:
                self.stop.wait(self.poll_s)
