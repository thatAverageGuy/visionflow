"""Drive an isolated Chromium instance through the local operator workflow."""
import argparse
import asyncio
import base64
import json
import os
import signal
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
import urllib.request

from websockets.asyncio.client import connect


async def wait_until(predicate, seconds=20):
    deadline = monotonic()+seconds
    while monotonic()<deadline:
        result = await predicate()
        if result:
            return result
        await asyncio.sleep(.1)
    raise TimeoutError("browser condition did not complete")


class Protocol:
    def __init__(self, connection):
        self.connection = connection
        self.serial = 0
        self.errors = []

    async def send(self, method, params=None):
        self.serial += 1
        request = self.serial
        await self.connection.send(json.dumps({"id": request, "method": method, "params": params or {}}))
        while True:
            row = json.loads(await asyncio.wait_for(self.connection.recv(), 10))
            if row.get("method") == "Runtime.exceptionThrown":
                self.errors.append(row["params"])
            if row.get("id") == request:
                if "error" in row:
                    raise RuntimeError(row["error"])
                return row["result"]

    async def evaluate(self, expression):
        response = await self.send("Runtime.evaluate", {"expression": expression,
                                   "awaitPromise": True, "returnByValue": True})
        if "exceptionDetails" in response:
            raise AssertionError(response["exceptionDetails"])
        return response["result"].get("value")

    async def screenshot(self, path):
        shot = await self.send("Page.captureScreenshot", {"format":"png","captureBeyondViewport":False})
        path.write_bytes(base64.b64decode(shot["data"]))


async def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="visionflow-chrome-", ignore_cleanup_errors=True) as directory:
        profile = Path(directory)
        with (args.output/"chromium.log").open("w") as browser_log:
            process = subprocess.Popen([args.chrome,"--headless=new","--disable-gpu","--no-first-run",
                                       "--disable-background-networking","--remote-debugging-port=0",
                                       f"--user-data-dir={profile}","about:blank"],
                                      stdout=browser_log,stderr=browser_log,start_new_session=True)
            try:
                async def debug_port():
                    path = profile/"DevToolsActivePort"
                    return path.read_text().splitlines()[0] if path.exists() else None
                port = await wait_until(debug_port)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list",timeout=3) as result:
                    page=json.load(result)[0]
                async with connect(page["webSocketDebuggerUrl"], max_size=12*1024**2) as websocket:
                    app=Protocol(websocket)
                    await app.send("Runtime.enable")
                    await app.send("Page.enable")
                    await app.send("Emulation.setDeviceMetricsOverride",
                                   {"width":1440,"height":1000,"deviceScaleFactor":1,"mobile":False})
                    await app.send("Page.navigate",{"url":args.url})
                    async def ready():
                        return await app.evaluate("document.readyState==='complete' && Boolean(document.querySelector('#sample'))")
                    await wait_until(ready)
                    await app.evaluate("document.querySelector('#sample').click()")
                    async def loaded():
                        return await app.evaluate("document.querySelector('#gate-list').children.length===1 && document.querySelector('#poster').naturalWidth>0")
                    await wait_until(loaded)
                    await app.screenshot(args.output/"configure.png")
                    await app.evaluate("document.querySelector('#run-form').requestSubmit()")
                    async def success():
                        return await app.evaluate("document.querySelector('#job-status').textContent==='succeeded' && document.querySelectorAll('.event-row').length===2")
                    await wait_until(success,30)
                    await app.evaluate("document.querySelector('.review-actions button').click()")
                    async def reviewed():
                        return await app.evaluate("document.querySelector('.review-actions button').getAttribute('aria-pressed')==='true'")
                    await wait_until(reviewed)
                    await app.evaluate("document.querySelector('.event-head button').click()")
                    async def playable():
                        return await app.evaluate("document.querySelector('video').readyState>=2 && !document.querySelector('video').seeking && document.querySelector('video').currentTime>0")
                    await wait_until(playable)
                    await asyncio.sleep(.25)
                    await app.screenshot(args.output/"review.png")
                    await app.send("Emulation.setDeviceMetricsOverride",
                                   {"width":390,"height":844,"deviceScaleFactor":1,"mobile":True})
                    assert await app.evaluate("document.documentElement.scrollWidth<=window.innerWidth"), "horizontal overflow"
                    await app.screenshot(args.output/"mobile.png")
                    assert not app.errors, app.errors
                    print("Chromium workflow passed: sample, gate preview, queue, playback, review, mobile.")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("output",type=Path)
    parser.add_argument("--chrome",default="google-chrome")
    asyncio.run(run(parser.parse_args()))


if __name__=="__main__":
    main()
