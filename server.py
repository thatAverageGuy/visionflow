"""Serve one completed local VisionFlow run with reconnectable event replay."""
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse


async def replay(socket: WebSocket, path: Path, after: int):
    # One message in flight. The awaited send provides backpressure.
    with path.open() as source:
        for sequence, line in enumerate(source):
            if sequence > after:
                await asyncio.wait_for(socket.send_json(
                    {"sequence": sequence, "event": json.loads(line)}), timeout=5)
            if sequence % 128 == 0:
                await asyncio.sleep(0)
    await asyncio.wait_for(socket.send_json({"done": True}), timeout=5)


def create_app(directory: Path):
    app = FastAPI(title="VisionFlow")
    events = directory / "events.jsonl"

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return Path(__file__).with_name("demo.html").read_text()

    @app.get("/video")
    def video():
        return FileResponse(directory / "annotated.mp4", media_type="video/mp4")

    @app.get("/events")
    def download():
        return FileResponse(events, media_type="application/x-ndjson", filename="events.jsonl")

    @app.websocket("/stream")
    async def stream(socket: WebSocket):
        await socket.accept()
        try:
            cursor = int(socket.query_params.get("after", "-1"))
            if cursor < -1:
                raise ValueError
        except ValueError:
            await socket.close(code=1008)
            return
        if not events.is_file():
            await socket.close(code=1011)
            return

        async def disconnect():
            while (await socket.receive())["type"] != "websocket.disconnect":
                pass

        tasks = (asyncio.create_task(replay(socket, events, cursor)),
                 asyncio.create_task(disconnect()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if tasks[0] in done:
                tasks[0].result()
                await socket.close()
        except (TimeoutError, WebSocketDisconnect, OSError, ValueError):
            with suppress(RuntimeError, OSError):
                await socket.close(code=1011)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    return app


app = create_app(Path(os.environ.get("VISIONFLOW_RUN", "local/demo")))
