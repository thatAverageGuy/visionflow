"""Findings of the security review: body size, sign-in guessing, disclosure, cookies."""
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import httpx
import pytest

from visionflow.api import Settings, create_app
from visionflow.console import create_console
from visionflow.limits import MAX_BODY

PASSWORD = "test-only-password"


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(tmp_path / "ws", camera_hosts=("127.0.0.1",)), start_worker=False)
    with TestClient(app, base_url="http://127.0.0.1") as api:
        api.store = app.state.platform.store
        api.service = app
        yield api


def test_large_bodies_are_refused_before_parsing(client):
    huge = b'{"name":"'+b"a"*MAX_BODY+b'","password":"x"}'
    headers = {"content-type": "application/json"}
    assert client.post("/api/v1/session", content=huge, headers=headers).status_code == 413
    chunks = (huge[i:i+65536] for i in range(0, len(huge), 65536))  # no Content-Length
    assert client.post("/api/v1/session", content=chunks, headers=headers).status_code == 413
    assert client.post("/api/v1/assets/video", content=huge, headers={"x-filename": "a.mp4"}).status_code != 413


def test_parallel_guesses_are_counted(client):
    client.store.set_user("owner", PASSWORD, "admin")
    with ThreadPoolExecutor(12) as pool:
        codes = list(pool.map(lambda _: client.post(
            "/api/v1/session", json={"name": "owner", "password": "wrong"}).status_code, range(12)))
    assert codes.count(401) == 5 and codes.count(429) == 7


def test_camera_addresses_need_a_sign_in(client):
    assert client.get("/api/v1/session").json()["camera_hosts"] == ["127.0.0.1"]
    client.store.set_user("owner", PASSWORD, "admin")
    assert client.get("/api/v1/session").json()["camera_hosts"] == []
    client.post("/api/v1/session", json={"name": "owner", "password": PASSWORD})
    assert client.get("/api/v1/session").json()["camera_hosts"] == ["127.0.0.1"]
    client.store.delete_user("owner")
    assert client.get("/api/v1/session").json()["sign_in_required"] is False


def test_console_over_tls_marks_the_cookie_secure(client):
    client.store.set_user("owner", PASSWORD, "admin")
    app = create_console("http://127.0.0.1", transport=httpx.ASGITransport(client.service))
    with TestClient(app, base_url="https://127.0.0.1") as console:
        reply = console.post("/api/v1/session", json={"name": "owner", "password": PASSWORD})
    assert "; secure" in reply.headers["set-cookie"].lower()
    assert reply.headers["x-content-type-options"] == "nosniff"
