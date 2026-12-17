"""Run N concurrent camera workers, one per efficiency core, and record capacity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import monotonic

from tools.qualify_cpu import run_case
from visionflow.workspace import encode

E_CORES = (8, 9, 10, 11)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="JSON with one 'case' and 'streams' list")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    case, levels, repetitions = matrix["case"], matrix["streams"], matrix["repetitions"]
    if not levels or max(levels) > len(E_CORES) or min(levels) < 1 or repetitions < 1:
        parser.error("stream counts must be 1-4 with positive repetitions")
    allowed = os.sched_getaffinity(0)
    args.output.mkdir(parents=True)
    failed = False
    with (args.output / "runs.jsonl").open("x", buffering=1) as ledger:
        for repeat in range(repetitions):
            for streams in levels:
                directory = args.output / f"{repeat:02d}-x{streams}"
                directory.mkdir()
                cores = E_CORES[:streams]
                if not set(cores) <= allowed:
                    raise SystemExit("guard affinity does not cover the requested cores")
                started = monotonic()
                with ThreadPoolExecutor(streams) as pool:
                    rows = list(pool.map(
                        lambda item: run_case({**case, "name": f"cam{item[0]}"}, directory, repeat,
                                              ("taskset", "-c", str(item[1]))),
                        enumerate(cores)))
                wall = monotonic()-started
                ok = all(row["status"] == "ok" for row in rows)
                failed |= not ok
                frames = sum(row["summary"]["frames"] for row in rows if row["status"] == "ok")
                record = dict(repeat=repeat, streams=streams, wall_seconds=wall, ok=ok,
                              aggregate_fps=frames/wall,
                              per_stream_job_fps=[row["summary"]["frames"]/row["summary"]["wall_seconds"]
                                                  for row in rows if row["status"] == "ok"],
                              dropped=[row["summary"]["dropped_frames"] for row in rows if row["status"] == "ok"],
                              events=[row["summary"]["events_count"] for row in rows if row["status"] == "ok"],
                              rows=rows)
                ledger.write(encode(record)+"\n")
                print(streams, repeat, "ok" if ok else "failed", round(record["aggregate_fps"], 2), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
