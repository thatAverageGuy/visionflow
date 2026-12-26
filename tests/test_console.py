"""The optional console: same-origin proxy, static files and independence from the service."""
import subprocess
import sys

import httpx
from fastapi.testclient import TestClient
import pytest

from visionflow.api import Settings, create_app
from visionflow.console import create_console

PASSWORD = "test-only-password"


@pytest.fixture
def console(tmp_path):
    service = create_app(Settings(tmp_path / "ws"), start_worker=False)
    with TestClient(service, base_url="http://127.0.0.1"):
        app = create_console("http://127.0.0.1", transport=httpx.ASGITransport(service))
        with TestClient(app, base_url="http://127.0.0.1:8100") as browser:
            browser.store = service.state.platform.store
            yield browser


def test_serves_only_its_own_files(console):
    page = console.get("/")
    assert page.status_code == 200 and "script-src" not in page.headers["content-security-policy"]
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for name in ("console.js", "editor.js", "accuracy.js", "lib.js", "console.css", "barlow-400.woff2"):
        assert console.get("/"+name).status_code == 200, name
    for name in ("console.py", "%2e%2e/console.py", "..%2f..%2fapi.py", "BARLOW-LICENSE.txt"):
        assert console.get("/"+name).status_code == 404, name


def test_sign_in_works_through_the_proxy(console):
    console.store.set_user("owner", PASSWORD, "admin")
    assert console.get("/api/v1/cameras").status_code == 401
    reply = console.post("/api/v1/session", json={"name": "owner", "password": PASSWORD},
                         headers={"origin": "http://127.0.0.1:8100"})
    assert reply.status_code == 200 and "HttpOnly" in reply.headers["set-cookie"]
    assert console.get("/api/v1/cameras").json() == []
    console.delete("/api/v1/session")
    assert console.get("/api/v1/cameras").status_code == 401


def test_other_sites_and_unknown_hosts_are_refused(console):
    refused = console.post("/api/v1/sample", headers={"origin": "http://evil.test"})
    assert refused.status_code == 403
    assert console.get("/", headers={"host": "evil.test"}).status_code == 400


def test_a_stopped_service_is_explained():
    def refuse(request):
        raise httpx.ConnectError("refused")
    app = create_console("http://127.0.0.1:9", transport=httpx.MockTransport(refuse))
    with TestClient(app, base_url="http://127.0.0.1:8100") as browser:
        assert browser.get("/").status_code == 200
        reply = browser.get("/api/v1/session")
        assert reply.status_code == 502 and "not reachable" in reply.json()["detail"]


def test_service_never_imports_the_console():
    code = "import sys, visionflow.api; sys.exit('visionflow.console' in sys.modules or 'httpx' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_camera_checks_do_not_load_the_analysis_stack():
    code = "import sys, visionflow.camera_worker; sys.exit('supervision' in sys.modules or 'scipy' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
