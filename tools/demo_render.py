"""Cut the demo video from engine tracks (tools/demo_analyze.py) and console takes (tools/demo_record.mjs).

Boxes, numbers and counts are read from the engine's own output files. Nothing is corrected by hand.
"""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.demo_scenes import ROOT, SCENES

W, H, FPS = 1920, 1080, 25
FONTS = Path("visionflow/web/console")
GROUND, WHITE, QUIET, YELLOW, GREEN, RED = (24, 29, 31), (255, 255, 255), (184, 194, 197), (245, 189, 22), (96, 214, 132), (255, 122, 92)


def font(size, weight="600"):
    return ImageFont.truetype(str(FONTS/f"barlow-{weight}.woff2"), size)


def ease(value):
    value = min(1, max(0, value))
    return value*value*(3-2*value)


def panel(image, box, alpha=.82):
    x0, y0, x1, y1 = box
    area = image[y0:y1, x0:x1]
    mask = Image.new("L", (x1-x0, y1-y0), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, x1-x0-1, y1-y0-1), 14, fill=round(255*alpha))
    weight = np.asarray(mask, np.float32)[..., None]/255
    area[:] = area*(1-weight)+np.array(GROUND, np.float32)*weight


def caption(image, title, detail):
    big, small = font(46), font(30, "500")
    width = round(max(big.getlength(title), small.getlength(detail)))+72
    panel(image, (60, H-206, 60+width, H-60))
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    draw.text((96, H-190), title, WHITE, big)
    draw.text((96, H-126), detail, QUIET, small)
    return np.array(canvas)


def footage(key, start, end, title, detail, label, *, hold=0, tone=YELLOW, box=GREEN, left=W-400):
    """Source frames with the engine's boxes, trails, line and running count."""
    run = ROOT/"runs"/key
    tracks = {row["frame"]: row["tracks"] for row in map(json.loads, (run/"tracks.jsonl").open())}
    events = [json.loads(line) for line in (run/"events.jsonl").open()]
    gate = SCENES[key]["gates"][0]
    source, trails, image = cv2.VideoCapture(str(ROOT/"clips"/f"{key}-hd.mp4")), {}, None
    for index in range(round(end*FPS)):
        ok, frame = source.read()
        if not ok:
            raise SystemExit(f"{key}: the clip ends at frame {index}")
        rows, now = tracks.get(index, []), index/FPS
        for row in rows:
            trails.setdefault(row["id"], []).append((index, [round(v*1.5) for v in row["point"]]))
        if index < start*FPS:
            continue
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        passed = [e for e in events if e["time"] <= now]
        glow = ease(1-(now-passed[-1]["time"])/.6) if passed else 0
        ends = [tuple(round(v*1.5) for v in gate[k]) for k in ("start", "end")]
        if glow:
            layer = image.copy()
            cv2.line(layer, *ends, tone, 26, cv2.LINE_AA)
            image = cv2.addWeighted(layer, .55*glow, image, 1-.55*glow, 0)
        cv2.line(image, *ends, tone, 6, cv2.LINE_AA)
        for row in rows:
            trail = [p for i, p in trails[row["id"]] if i > index-30]
            for a, b in zip(trail, trail[1:]):
                cv2.line(image, a, b, box, 3, cv2.LINE_AA)
            x0, y0, x1, y1 = (round(v*1.5) for v in row["box"])
            cv2.rectangle(image, (x0, y0), (x1, y1), box, 3, cv2.LINE_AA)
            text = str(row["id"])
            wide = 18+18*len(text)
            top = max(0, y0-34)
            cv2.rectangle(image, (x0-1, top), (x0+wide, top+34), box, -1)
            cv2.putText(image, text, (x0+8, top+26), cv2.FONT_HERSHEY_DUPLEX, .85, (16, 32, 22), 2, cv2.LINE_AA)
        panel(image, (left, 60, left+340, 262))
        canvas = Image.fromarray(image)
        draw = ImageDraw.Draw(canvas)
        draw.text((left+170, 62), str(len(passed)), tone, font(round(124+16*glow), "600c"), anchor="ma")
        draw.text((left+170, 206), label, WHITE, font(30, "500"), anchor="ma")
        image = caption(np.array(canvas), title, detail)
        yield image
    for _ in range(round(hold*FPS)):
        yield image


def console(name, length, title, detail, start=0):
    """A console take, framed. Frames keep their recorded times."""
    folder, at, clock = ROOT/"console"/name, [], 0
    files = []
    for line in (folder/"frames.txt").read_text().splitlines():
        if line.startswith("file "):
            files.append(line[5:]); at.append(clock)
        elif line.startswith("duration "):
            clock += float(line[9:])
    wide, tall, left, top = 1600, 900, 160, 150
    base = Image.new("RGB", (W, H), GROUND)
    draw = ImageDraw.Draw(base)
    draw.text((left, 32), title, WHITE, font(50))
    draw.text((left, 94), detail, QUIET, font(31, "500"))
    mask = Image.new("L", (wide, tall), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, wide-1, tall-1), 14, fill=255)
    shown, image = None, None
    for index in range(round(length*FPS)):
        pick = max(0, bisect_right(at, start+index/FPS)-1)
        if pick != shown:
            shown = pick
            canvas = base.copy()
            canvas.paste(Image.open(folder/files[pick]).convert("RGB").resize((wide, tall), Image.LANCZOS), (left, top), mask)
            image = np.array(canvas)
        yield image


def title_card(seconds):
    source = cv2.VideoCapture(str(ROOT/"clips/ottawa-hd.mp4"))
    for index in range(round(seconds*FPS)):
        image = cv2.cvtColor(source.read()[1], cv2.COLOR_BGR2RGB)
        image = cv2.addWeighted(cv2.GaussianBlur(image, (0, 0), 7), .38, np.full_like(image, GROUND), .62, 0)
        canvas = Image.fromarray(image)
        draw = ImageDraw.Draw(canvas)
        draw.text((160, 390), "VisionFlow", WHITE, font(150))
        draw.rectangle((166, 572, 166+round(620*ease(index/18)), 580), YELLOW)
        draw.text((164, 610), "Fixed cameras in. Counts, alerts and evidence out.", WHITE, font(50, "500"))
        draw.text((164, 684), "Every box and number here comes from a real run.", QUIET, font(36, "500"))
        yield np.array(canvas)


def list_card(seconds, heading, rows, size=40, step=112):
    canvas = Image.new("RGB", (W, H), GROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((160, 120), heading, WHITE, font(76))
    draw.rectangle((164, 226, 344, 233), YELLOW)
    for index, (first, second) in enumerate(rows):
        draw.text((160, 290+index*step), first, WHITE, font(size))
        draw.text((160, 290+index*step+size+8), second, QUIET, font(size-10, "500"))
    image = np.array(canvas)
    for _ in range(round(seconds*FPS)):
        yield image


def shots():
    yield title_card(3)
    yield footage("ottawa", 1.2, 9.4, "Counts vehicles crossing a line",
                  "Boxes and numbers are drawn from the engine's own tracks.", "vehicles")
    yield footage("ljubljana", 12, 17.6, "Follows people too",
                  "Four people pass. It counts 3, because two walk side by side.", "people", left=60)
    yield console("wall", 4.5, "Two live cameras in one console", "Public clips played in a loop as network cameras. Totals include every loop.")
    yield console("camera", 7, "Counts update as it happens", "Detection runs on a laptop graphics card, at 25 frames a second per camera.")
    yield console("evidence", 7.5, "Every count can be checked", "Open any event to see the seconds around it.", 1)
    yield console("alerts", 6.5, "Alerts come with the clip", "This rule fires when a vehicle waits at the signal for 5 seconds.")
    yield console("search", 9.5, "Search by description", "It ranks pictures and is often wrong. The clip loops, so the same car returns.")
    yield footage("market", 1.6, 5.3, "It still gets this wrong",
                  "Only the truck crosses here. Overlapping vehicles make it count 4.", "counted, 1 real", hold=2.2, tone=RED)
    yield list_card(8, "What isn't solved yet", [
        ("Accuracy depends on the scene", "The main model passed one of two unseen traffic clips."),
        ("Motorcycles waiting on a line are counted more than once", "The cause is known. It is not fixed."),
        ("Three of the five alert types start paused", "Restricted area, wrong way and stopped object failed their first test."),
        ("Dense crowds are not supported", "People hidden behind each other are missed."),
        ("Never run on a physical camera or a customer site", "All tests used recorded footage."),
    ], step=136)
    yield list_card(4.5, "Footage", [
        ("Temporary traffic signal at Colonel By Drive, by 137a", "Wikimedia Commons, CC0 1.0"),
        ("Pedestrian area \u2013 during delivery time, by Sounds of Changes", "Wikimedia Commons, CC BY 3.0"),
        ("Street traffic, by YouTube Editor", "Wikimedia Commons, CC BY 3.0"),
        ("Changes", "Trimmed, resized, sound removed, and boxes, lines and text added."),
    ], step=136)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    encoder = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "pipe:0", "-c:v", "libx264", "-preset", "medium", "-crf", "26", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    last, fade, count = None, 8, 0
    for shot in shots():
        print(f"{count/FPS:6.1f} s", flush=True)
        before = last
        for index, image in enumerate(shot):
            last = image
            if before is not None and index < fade:
                mix = ease((index+1)/fade)
                image = cv2.addWeighted(image, mix, before, 1-mix, 0)
            encoder.stdin.write(image.tobytes())
            count += 1
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("encoding failed")
    print(f"{count/FPS:6.1f} s total")


if __name__ == "__main__":
    main()
