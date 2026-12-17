"""A bounded CPU-only run guard for the development host."""
import json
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


def main(command):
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
    deadline = time.monotonic() + 15
    process = subprocess.Popen(["taskset", "-c", "8", *command], start_new_session=True)
    try:
        while process.poll() is None:
            sample(85000)
            if time.monotonic() > deadline:
                raise SystemExit("benchmark budget exceeded")
            time.sleep(0.05)
        sample(85000)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    return process.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
