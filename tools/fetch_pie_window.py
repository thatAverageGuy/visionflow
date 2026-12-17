"""Fetch one labelled PIE window by HTTP range without downloading the whole video.

Reads the MP4 header and movie index, finds the packets that cover the
requested frames (from the preceding keyframe), downloads that byte span,
and stream-copies the window into a standalone MP4. Records hashes and the
source frame offset of the first output frame.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

HOST = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips"


def fetch(url, start, end, target):
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--retry", "5", "--max-time", "1800",
                    "--range", f"{start}-{end}", "-o", str(target), url], check=True)
    data = target.read_bytes()
    if len(data) != end-start+1:
        raise OSError(f"short range {len(data)} != {end-start+1}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="e.g. set01/video_0002")
    parser.add_argument("start", type=int)
    parser.add_argument("frames", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    url = f"{HOST}/{args.video}.mp4"
    work = args.output / args.video.replace("/", "-")
    work.mkdir(parents=True, exist_ok=True)
    head = fetch(url, 0, 63, work / "head.bin")
    offset, atoms = 0, {}
    while offset + 8 <= len(head):
        size, kind = struct.unpack(">I4s", head[offset:offset+8])
        atoms[kind.decode()] = (offset, size)
        if kind == b"mdat":
            break
        offset += size
    mdat_at, mdat_size = atoms["mdat"]
    total = int(subprocess.check_output(["curl", "-sI", "--max-time", "30", url], text=True)
                .lower().split("content-length:")[1].split()[0])
    moov = fetch(url, mdat_at+mdat_size, total-1, work / "moov.bin")
    if moov[4:8] != b"moov":
        raise ValueError("movie index not found after media data")
    sparse = work / "sparse.mp4"
    sparse.unlink(missing_ok=True)
    with sparse.open("wb") as handle:
        handle.truncate(total)
        handle.write(head)
        handle.seek(mdat_at+mdat_size)
        handle.write(moov)
    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time,pos,size,flags", "-of", "json", str(sparse)], text=True))["packets"]
    packets = sorted(probe, key=lambda p: float(p["pts_time"]))
    fps = 30.0
    # Keyframe flags come from the bitstream parser, so absent media they read
    # as non-key. PIE uses one-second GOPs; take the preceding whole second and
    # verify the flag once the bytes are present.
    first = max(i for i, p in enumerate(packets)
                if round(float(p["pts_time"])*fps) <= args.start and round(float(p["pts_time"])*fps) % 30 == 0)
    last = args.start + args.frames - 1
    chosen = [p for p in packets[first:] if round(float(p["pts_time"])*fps) <= last]
    low = min(int(p["pos"]) for p in chosen)
    high = max(int(p["pos"])+int(p["size"]) for p in chosen)-1
    body = fetch(url, low, high, work / "range.bin")
    with sparse.open("r+b") as handle:
        handle.seek(low)
        handle.write(body)
    begin = float(packets[first]["pts_time"])
    check = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-select_streams", "v:0", "-read_intervals", f"{begin}%+0.1",
         "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", str(sparse)], text=True).split()
    if not check or not check[0].endswith("K__") or abs(float(check[0].split(",")[0])-begin) > 1e-6:
        raise ValueError(f"window does not start on a keyframe: {check[:1]}")
    end = float(chosen[-1]["pts_time"]) + 1/fps
    clip = args.output / f"{args.video.replace('/', '-')}-{args.start}.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{begin:.6f}", "-i", str(sparse),
                    "-t", f"{end-begin:.6f}", "-map", "0:v:0", "-an", "-c", "copy",
                    "-avoid_negative_ts", "make_zero", str(clip)], check=True)
    frames = int(subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(clip)], text=True))
    record = dict(video=args.video, url=url, total_bytes=total, range=[low, high],
                  range_sha256=hashlib.sha256(body).hexdigest(),
                  moov_sha256=hashlib.sha256(moov).hexdigest(),
                  first_source_frame=round(begin*fps), clip=clip.name, clip_frames=frames,
                  clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),
                  requested=[args.start, last])
    (args.output / f"{clip.stem}.json").write_text(json.dumps(record, indent=1))
    sparse.unlink()
    (work / "range.bin").unlink()
    print(json.dumps(record))


if __name__ == "__main__":
    main()
