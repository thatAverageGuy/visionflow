"""Optional management console: a separate process in front of the service API.

The service never depends on it. The console serves static files and forwards
/api requests, so the browser sees one origin and the sign-in cookie works.
"""
from contextlib import asynccontextmanager
from importlib.resources import files
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

TYPES = {"html": "text/html", "css": "text/css", "js": "text/javascript", "woff2": "font/woff2"}
FORWARD = {"accept", "content-type", "content-length", "cookie", "range", "if-none-match", "x-filename"}
RETURN = {"content-type", "content-length", "content-range", "accept-ranges", "content-disposition",
          "cache-control", "etag", "set-cookie", "x-content-type-options", "content-security-policy",
          "referrer-policy"}


def sign_in_required(service: str) -> bool:
    return httpx.get(service.rstrip("/")+"/api/v1/session", timeout=5).raise_for_status().json()["sign_in_required"]


def create_console(service: str, allowed_hosts=("127.0.0.1", "localhost", "[::1]"), *, transport=None):
    if urlsplit(service).scheme not in ("http", "https") or not urlsplit(service).hostname:
        raise ValueError("the service address must start with http:// or https://")
    root = files("visionflow").joinpath("web/console")
    names = {item.name for item in root.iterdir() if item.name.rsplit(".", 1)[-1] in TYPES}

    @asynccontextmanager
    async def lifespan(app):
        # Recording a sample takes as long as the sample, so reads may wait.
        limits = httpx.Timeout(10, read=700)
        async with httpx.AsyncClient(base_url=service, timeout=limits, transport=transport) as client:
            app.state.client = client
            yield

    app = FastAPI(title="VisionFlow console", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.api_route("/api/{path:path}", methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"])
    async def forward(path: str, request: Request):
        # The service sees its own host name, so the origin has to be checked here.
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "cross-origin requests are disabled"}, 403)
        client = request.app.state.client
        headers = [(k, v) for k, v in request.headers.items() if k in FORWARD]
        body = request.stream() if request.method not in ("GET", "HEAD") else None
        try:
            reply = await client.send(client.build_request(
                request.method, "/api/"+path, params=request.query_params, headers=headers, content=body), stream=True)
        except httpx.TransportError:
            return JSONResponse({"detail": "the VisionFlow service is not reachable"}, 502)
        response = StreamingResponse(reply.aiter_raw(), reply.status_code, background=BackgroundTask(reply.aclose))
        response.raw_headers = [(k.lower(), v) for k, v in reply.headers.raw if k.decode().lower() in RETURN]
        if request.url.scheme == "https":
            # The service is reached over plain HTTP, so it cannot mark the cookie itself.
            response.raw_headers = [(k, v+b"; Secure" if k == b"set-cookie" and b"secure" not in v.lower() else v)
                                    for k, v in response.raw_headers]
        return response

    @app.get("/{name:path}")
    def page(name: str):
        name = name or "index.html"
        if name not in names:
            return JSONResponse({"detail": "not found"}, 404)
        kind = name.rsplit(".", 1)[-1]
        return Response(root.joinpath(name).read_bytes(), media_type=TYPES[kind], headers={
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; media-src 'self'; "
                                       "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"})

    return app
