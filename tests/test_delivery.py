import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import socket
from threading import Event, Thread
from time import monotonic

import pytest
from pydantic import ValidationError

from visionflow.delivery import (GIVE_UP_S, LEASE_S, DeliveryError, DeliveryQueue, Destination, Dispatcher,
                                 mqtt_packet, send_mqtt, send_webhook)

LOCAL = {"127.0.0.1"}
SECRET = "hunter2-very-secret"
ID = "a"*32


class Clock:
    now = 1_800_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def web():
    """Local endpoint: ``statuses`` are replied in turn, then 200."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.server.requests.append((self.path, dict(self.headers), body))
            status = self.server.statuses.pop(0) if self.server.statuses else 200
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/elsewhere")
            self.end_headers()
            self.server.received.set()

        do_GET = do_POST

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.statuses, server.received = [], [], Event()
    server.url = f"http://127.0.0.1:{server.server_port}/hook?room=1"
    Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def read_packet(stream):
    header = stream.read(1)
    if not header:
        return None
    length = shift = 0
    while True:
        digit = stream.read(1)[0]
        length |= (digit & 127) << shift
        shift += 7
        if digit < 128:
            return header[0], stream.read(length)


@pytest.fixture
def broker():
    """One-connection-at-a-time MQTT broker that records decoded packets."""
    listener = socket.create_server(("127.0.0.1", 0))

    class Broker:
        port = listener.getsockname()[1]
        connack, puback = b"\x20\x02\x00\x00", b"\x40\x02\x00\x01"
        packets: list = []
        closed = Event()

    state = Broker()
    state.packets = []

    def serve():
        while True:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            with client, client.makefile("rb") as stream:
                while (packet := read_packet(stream)) is not None:
                    state.packets.append(packet)
                    reply = {0x10: state.connack, 0x32: state.puback}.get(packet[0])
                    if reply is not None:
                        client.sendall(reply)
                    if reply == b"":
                        break
            state.closed.set()

    Thread(target=serve, daemon=True).start()
    yield state
    listener.shutdown(socket.SHUT_RDWR)
    listener.close()


def hook(url, **fields):
    return Destination(**{"id": ID, "name": "hook", "kind": "webhook", "url": url} | fields)


def mqtt(port, **fields):
    return Destination(**{"id": ID, "name": "bus", "kind": "mqtt", "host": "127.0.0.1", "port": port,
                          "topic": "site/alerts"} | fields)


# Destinations

@pytest.mark.parametrize("url", [
    "ftp://host/x", "http://user:pw@host/x", "http://user@host/", "http://", "http://host:99999/",
    "http://host:0/", "http://host/a b", "http://host/\r\nX: y", "http://host\\@evil/", "http://höst/",
    "http://host/#part"])
def test_unsafe_urls_are_rejected_without_quoting_them(url):
    with pytest.raises(ValidationError) as caught:
        hook(url)
    assert url not in str(caught.value) and "pw" not in str(caught.value)


@pytest.mark.parametrize("fields", [
    {"topic": "a/#"}, {"topic": "a/+"}, {"topic": None}, {"host": None}, {"url": "http://host/"},
    {"secret": SECRET}])
def test_invalid_mqtt_destinations(fields):
    with pytest.raises(ValidationError) as caught:
        mqtt(1883, **fields)
    assert SECRET not in str(caught.value)


def test_secret_is_absent_from_dumps_and_repr():
    target = hook("http://host/T0KEN", secret=SECRET)
    for text in (repr(target), str(target), target.model_dump_json(), str(target.model_dump())):
        assert SECRET not in text
    assert "T0KEN" not in repr(target)
    assert mqtt(None).port == 1883


def test_allowlist_is_enforced_before_any_connection(web, broker, monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("connected")

    monkeypatch.setattr(socket, "create_connection", refuse)
    for allowed in (set(), {"localhost"}, {"127.0.0.1.example"}, {"0.0.1"}):
        with pytest.raises(DeliveryError, match="allowlist"):
            send_webhook(hook(web.url), "{}", allowed)
        with pytest.raises(DeliveryError, match="allowlist"):
            send_mqtt(mqtt(broker.port), "{}", allowed)


# Webhook

def test_webhook_signs_the_exact_body(web):
    clock = Clock()
    send_webhook(hook(web.url, secret=SECRET), '{"alert_id":"1"}', LOCAL, clock=clock)
    (path, headers, body), = web.requests
    stamp = headers["X-VisionFlow-Timestamp"]
    assert path == "/hook?room=1" and body == b'{"alert_id":"1"}' and stamp == str(int(clock.now))
    assert headers["Content-Type"] == "application/json"
    assert headers["Host"] == f"127.0.0.1:{web.server_port}"
    expected = hmac.new(SECRET.encode(), stamp.encode()+b"."+body, hashlib.sha256).hexdigest()
    assert headers["X-VisionFlow-Signature"] == f"sha256={expected}"
    send_webhook(hook(web.url), "{}", LOCAL)
    assert not any(name.startswith("X-VisionFlow") for name in web.requests[1][1])


def test_redirect_is_a_failure_and_is_not_followed(web):
    web.statuses = [302]
    with pytest.raises(DeliveryError, match="HTTP 302"):
        send_webhook(hook(web.url), "{}", LOCAL)
    assert [path for path, _, _ in web.requests] == ["/hook?room=1"]


def test_slow_drip_reply_hits_the_total_deadline():
    listener, done = socket.create_server(("127.0.0.1", 0)), Event()

    def drip():
        client, _ = listener.accept()
        with client:
            try:
                while not done.wait(.05):
                    client.sendall(b"a")
            except OSError:
                pass

    Thread(target=drip, daemon=True).start()
    started = monotonic()
    try:
        # Each byte arrives well inside the per-read timeout.
        with pytest.raises(DeliveryError):
            send_webhook(hook(f"http://127.0.0.1:{listener.getsockname()[1]}/"), "{}", LOCAL, timeout=.3)
        assert monotonic()-started < 2
    finally:
        done.set()
        listener.close()


def test_https_to_a_plain_server_fails_cleanly(web):
    with pytest.raises(DeliveryError, match="SSLError"):
        send_webhook(hook(web.url.replace("http", "https", 1), secret=SECRET), "{}", LOCAL, timeout=1)
    assert web.requests == []


# MQTT

def test_mqtt_publishes_once_at_qos_1(broker):
    body = json.dumps({"alert_id": "x"*300})
    send_mqtt(mqtt(broker.port, username="cam", secret=SECRET), body, LOCAL)
    assert broker.closed.wait(2)
    (kind, connect), (publish_kind, publish), (bye, _) = broker.packets
    assert (kind, publish_kind, bye) == (0x10, 0x32, 0xe0)
    assert connect[:10] == b"\x00\x04MQTT\x04\xc2\x00\x1e"
    assert connect.endswith(b"\x00\x03cam"+bytes((0, len(SECRET)))+SECRET.encode())
    assert publish == b"\x00\x0bsite/alerts\x00\x01"+body.encode()


def test_mqtt_length_encoding():
    assert mqtt_packet(0x30, bytes(127))[:2] == b"\x30\x7f"
    assert mqtt_packet(0x30, bytes(128))[:3] == b"\x30\x80\x01"
    assert mqtt_packet(0x30, bytes(16384))[:4] == b"\x30\x80\x80\x01"


@pytest.mark.parametrize("replies,message", [
    ({"connack": b"\x20\x02\x00\x05"}, "code 5"), ({"connack": b"\x40\x02\x00\x00"}, "CONNECT"),
    ({"connack": b""}, "ConnectionError"), ({"puback": b"\x40\x02\x00\x02"}, "PUBLISH"),
    ({"puback": b""}, "ConnectionError")])
def test_mqtt_refusals_are_failures_without_secrets(broker, replies, message):
    for name, value in replies.items():
        setattr(broker, name, value)
    with pytest.raises(DeliveryError, match=message) as caught:
        send_mqtt(mqtt(broker.port, username="cam", secret=SECRET), "{}", LOCAL, timeout=1)
    assert SECRET not in str(caught.value)


# Queue

def test_enqueue_is_idempotent_per_destination_and_carries_the_alert_id(tmp_path):
    queue = DeliveryQueue(tmp_path/"q.sqlite3", clock=Clock())
    assert queue.enqueue("a1", "d1", {"kind": "x"})
    assert not queue.enqueue("a1", "d1", {"kind": "changed"})
    assert queue.enqueue("a1", "d2", {"kind": "x"})
    assert json.loads(queue.claim().payload) == {"alert_id": "a1", "kind": "x"}
    with pytest.raises(ValueError, match="another alert"):
        queue.enqueue("a2", "d1", {"alert_id": "a1"})


def test_backoff_doubles_to_five_minutes_and_gives_up_after_a_day(tmp_path):
    clock = Clock()
    queue = DeliveryQueue(tmp_path/"q.sqlite3", clock=clock)
    queue.enqueue("a1", "d1", {})
    began, delays = clock.now, []
    for _ in range(11):
        queue.failure(queue.claim(), "down")
        row, = queue.deliveries()
        delays.append(row["due"]-clock.now)
        clock.now = row["due"]-.01
        assert queue.claim() is None
        clock.now = row["due"]
    assert delays == [1, 2, 4, 8, 16, 32, 64, 128, 256, 300, 300]
    # Even after a long outage the alert gets one more attempt before it is dropped.
    clock.now = began+GIVE_UP_S
    queue.failure(queue.claim(), "down")
    row, = queue.deliveries()
    assert row["state"] == "failed" and row["error"] == "down"
    clock.now += GIVE_UP_S
    assert queue.claim() is None


def test_crashed_claim_is_retried_after_reopen(tmp_path):
    clock, path = Clock(), tmp_path/"q.sqlite3"
    queue = DeliveryQueue(path, clock=clock)
    queue.enqueue("a1", "d1", {})
    stale = queue.claim()
    reopened = DeliveryQueue(path, clock=clock)
    assert reopened.claim() is None
    clock.now += LEASE_S
    retried = reopened.claim()
    assert (retried.id, retried.payload, retried.attempts) == (stale.id, stale.payload, 2)
    reopened.success(retried)
    queue.failure(stale, "late")
    assert reopened.deliveries()[0]["state"] == "delivered"
    clock.now += 10*LEASE_S
    assert DeliveryQueue(path, clock=clock).claim() is None


def test_fresh_work_goes_before_retries_and_prune_keeps_pending(tmp_path):
    clock = Clock()
    queue = DeliveryQueue(tmp_path/"q.sqlite3", clock=clock)
    queue.enqueue("a1", "dead", {})
    queue.failure(queue.claim(), "down")
    clock.now += 5
    queue.enqueue("a2", "live", {})
    fresh = queue.claim()
    assert fresh.destination_id == "live"
    queue.success(fresh)
    assert queue.prune(clock.now+1) == 1
    assert [row["alert_id"] for row in queue.deliveries()] == ["a1"]


# Dispatcher

def test_retry_then_success_and_restart_durability(tmp_path, web):
    clock, path = Clock(), tmp_path/"q.sqlite3"
    queue, target = DeliveryQueue(path, clock=clock), hook(web.url, secret=SECRET)
    queue.enqueue("a1", ID, {"kind": "loitering"})
    web.statuses = [503]
    first = Dispatcher(queue, {ID: target}.get, LOCAL)
    assert first.run_once() and not first.run_once()
    row, = queue.deliveries()
    assert (row["state"], row["attempts"], row["error"]) == ("pending", 1, "webhook returned HTTP 503")
    clock.now += 1
    second = Dispatcher(DeliveryQueue(path, clock=clock), {ID: target}.get, LOCAL)
    assert second.run_once() and not second.run_once()
    row, = queue.deliveries()
    assert (row["state"], row["attempts"], row["error"]) == ("delivered", 2, None)
    assert [json.loads(body)["alert_id"] for _, _, body in web.requests] == ["a1", "a1"]


def test_missing_disabled_and_crashing_destinations_are_recorded_safely(tmp_path):
    def crash(_):
        raise RuntimeError(SECRET)

    disabled = hook("http://127.0.0.1/", enabled=False)
    for number, (lookup, text) in enumerate([({}.get, "missing or disabled"),
                                             ({ID: disabled}.get, "missing or disabled"),
                                             (crash, "RuntimeError")]):
        queue = DeliveryQueue(tmp_path/f"{number}.sqlite3", clock=Clock())
        queue.enqueue("a1", ID, {})
        assert Dispatcher(queue, lookup, LOCAL).run_once()
        row, = queue.deliveries()
        assert row["state"] == "pending" and text in row["error"] and SECRET not in row["error"]


def test_refused_connection_error_has_no_secret(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
    queue = DeliveryQueue(tmp_path/"q.sqlite3", clock=Clock())
    queue.enqueue("a1", ID, {})
    Dispatcher(queue, {ID: hook(f"http://127.0.0.1:{port}/{SECRET}", secret=SECRET)}.get, LOCAL).run_once()
    assert queue.deliveries()[0]["error"] == "webhook request failed (ConnectionRefusedError)"


def test_thread_drains_survives_queue_errors_and_closes(tmp_path, web, monkeypatch):
    queue = DeliveryQueue(tmp_path/"q.sqlite3")
    claim, failures = queue.claim, [OSError("disk")]
    monkeypatch.setattr(queue, "claim", lambda: (_ for _ in ()).throw(failures.pop()) if failures else claim())
    queue.enqueue("a1", ID, {})
    worker = Dispatcher(queue, {ID: hook(web.url)}.get, LOCAL, poll_s=.01)
    worker.start()
    assert web.received.wait(5)
    assert worker.close() and not worker.thread.is_alive()
    assert queue.deliveries()[0]["state"] == "delivered"
    assert Dispatcher(queue, {}.get, LOCAL).close()
