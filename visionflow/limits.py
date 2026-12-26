"""Cap request bodies before anything parses them, sign-in included."""
import json

# Settings, rules and labels are small. Video and cache uploads have their own cap.
MAX_BODY = 2*1024**2
UPLOADS = ("/api/v1/assets/video", "/api/v1/assets/cache")


class BodyLimit:
    def __init__(self, app, limit=MAX_BODY):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in UPLOADS:
            return await self.app(scope, receive, send)
        # Read at most one limit's worth, whatever Content-Length claims, then replay it.
        body, more = bytearray(), True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.limit:
                data = json.dumps({"detail": "request body is too large"}).encode()
                await send({"type": "http.response.start", "status": 413,
                            "headers": [(b"content-type", b"application/json"), (b"connection", b"close")]})
                return await send({"type": "http.response.body", "body": data})
        replayed = False

        async def replay():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)
