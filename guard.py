"""A bounded CPU-only run guard for the development host."""
import json
import argparse
import ctypes
import resource
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def read(path):
    return path.read_text().strip()


def cpu_ticks():
    return [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]


def enable_subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # Linux PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot adopt guarded worker descendants")


def children(pid):
    result = set()
    for path in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            result.update(int(value) for value in read(path).split())
        except FileNotFoundError:
            continue
    return result


def process_tree_rss(root):
    pending = [root]
    rss, count = 0, 0
    while pending:
        pid = pending.pop()
        pending.extend(children(pid))
        try:
            status = Path(f"/proc/{pid}/status").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            continue
        count += 1
        rss += next((int(row.split()[1]) for row in status if row.startswith("VmRSS:")), 0)
    return rss, count


def reap_adopted():
    """Kill and reap isolated process groups adopted when their parent exits."""
    found = False
    deadline = time.monotonic()+5
    while True:
        adopted = children(os.getpid())
        if not adopted:
            return found
        found = True
        for pid in adopted:
            # An unreaped child holds its PID, including after it becomes a zombie.
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, os.WNOHANG)
        if time.monotonic() >= deadline:
            raise RuntimeError("guarded processes did not exit after SIGKILL")
        time.sleep(.01)


def run_guarded(command, check):
    enable_subreaper()
    start = time.monotonic()
    prior = resource.getrusage(resource.RUSAGE_CHILDREN)
    process = subprocess.Popen(command, start_new_session=True)
    peak_rss = peak_processes = 0
    try:
        while process.poll() is None:
            check()
            rss, count = process_tree_rss(process.pid)
            peak_rss, peak_processes = max(peak_rss, rss), max(peak_processes, count)
            time.sleep(.05)
        check()
    finally:
        # A live leader still owns its PID. Detached descendants are reaped
        # separately even if the leader exited before the guard stopped it.
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()
        adopted = reap_adopted()
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        print(json.dumps(dict(kind="guard_summary", elapsed_seconds=time.monotonic()-start,
                              peak_tree_rss_kib_sampled=peak_rss, peak_processes=peak_processes,
                              cpu_seconds=usage.ru_utime+usage.ru_stime-prior.ru_utime-prior.ru_stime,
                              cleaned_adopted_children=adopted, exit_code=process.returncode)), flush=True)
    if adopted:
        raise SystemExit("guarded command left detached children; cleaned up")
    return process.returncode


def main(command, seconds):
    thermal = next(path.with_name("temp")
                   for path in Path("/sys/class/thermal").glob("thermal_zone*/type")
                   if read(path) == "x86_pkg_temp")
    throttle = Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count")
    gpu = Path("/sys/bus/pci/devices/0000:01:00.0/power/runtime_status")
    baseline = int(read(throttle))
    if read(Path("/sys/devices/system/cpu/cpu8/topology/thread_siblings_list")) != "8":
        raise SystemExit("CPU 8 topology changed")

    def sample(limit):
        temp, count, state = int(read(thermal)), int(read(throttle)), read(gpu)
        print(json.dumps(dict(monotonic=time.monotonic(), package_mC=temp,
                              throttle=count, gpu=state)), flush=True)
        if temp >= limit or count != baseline or state != "suspended":
            raise SystemExit("CPU safety gate stopped the run")

    sample(65000)
    quiet = []
    for _ in range(20):
        before = cpu_ticks()
        time.sleep(1)
        delta = [b-a for a, b in zip(before, cpu_ticks(), strict=True)]
        quiet.append(1 - (delta[3] + delta[4]) / sum(delta))
        sample(68000)
    busy = sum(quiet) / len(quiet)
    print(json.dumps(dict(quiet_seconds=20, host_cpu_busy=busy)), flush=True)
    if busy > 0.18:
        raise SystemExit("host busy before benchmark")
    sample(65000)
    deadline = time.monotonic() + seconds
    def check():
        sample(85000)
        if time.monotonic() > deadline:
            raise SystemExit("benchmark budget exceeded")

    return run_guarded(["taskset", "-c", "8", *command], check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, choices=range(1, 121), default=15, metavar="1-120")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("missing command")
    sys.exit(main(args.command, args.seconds))
