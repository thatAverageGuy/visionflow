"""Cut source-only review windows with frozen gates drawn, for blind human review.

Windows contain no model output. Each window keeps native resolution and
cadence, burns in the gate(s) and a source-time stamp, and is listed with its
hash, gate endpoints and positive-side convention in ``manifest.json``.
Only axis-aligned gates can be drawn; others are listed for the reviewer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def draw(gates, offset=0.0):
    filters = []
    for gate in gates:
        (x1, y1), (x2, y2) = gate["start"], gate["end"]
        if y1 == y2:
            filters.append(f"drawbox=x={min(x1, x2)}:y={y1-2}:w={abs(x2-x1)}:h=4:color=yellow@0.9:t=fill")
        elif x1 == x2:
            filters.append(f"drawbox=x={x1-2}:y={min(y1, y2)}:w=4:h={abs(y2-y1)}:color=yellow@0.9:t=fill")
    filters.append(f"drawtext=text='source %{{pts\\:hms\\:{offset}}}':x=20:y=20:fontsize=36:"
                   "fontcolor=white:box=1:boxcolor=black@0.6")
    return ",".join(filters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip", nargs=4, action="append", required=True,
                        metavar=("NAME", "VIDEO", "CONFIG", "WINDOW_S"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, video, config_path, window in args.clip:
        config = json.loads(Path(config_path).read_text())
        duration = float(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video], text=True))
        step = float(window)
        start = 0.0
        while start < duration:
            target = args.output / f"{name}-{int(start):04d}s.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start}", "-i", video,
                            "-t", f"{step}", "-an", "-vf", draw(config["gates"], start), "-c:v", "libx264",
                            "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                            str(target)], check=True)
            manifest.append(dict(clip=name, window_s=[start, min(start+step, duration)], file=target.name,
                                 sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                                 source_sha256=hashlib.sha256(Path(video).read_bytes()).hexdigest(),
                                 gates=config["gates"], classes=config.get("classes"),
                                 positive_side="cross(end-start, point-start) > 0 in native pixels"))
            start += step
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(len(manifest), "windows")


if __name__ == "__main__":
    main()
