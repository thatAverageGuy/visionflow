"""Bounded GPU workload guard for the owner-authorized local RTX 4050."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import pynvml as nv

from guard import read, run_guarded


def utilization(reader, device):
    try:
        value, _ = reader(device)
    except nv.NVMLError_NotSupported:
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, choices=range(1, 901), required=True)
    parser.add_argument("--cpus", default="8", choices=("8", "8-9", "8-10", "8-11", "0-11"),
                        help="efficiency cores only, except 0-11 (every core, for whole-service tests)")
    parser.add_argument("--no-thermal-stops", action="store_true",
                        help="owner directive 2026-12-17: log CPU/GPU temperature, throttle and "
                             "hardware slowdown signals without stopping")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("missing command")
    thermal = next(path.with_name("temp") for path in
                   Path("/sys/class/thermal").glob("thermal_zone*/type")
                   if read(path) == "x86_pkg_temp")
    throttle = Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count")
    ac = Path("/sys/class/power_supply/ACAD/online")
    original_throttle = read(throttle)
    journal = ["journalctl", "-k", "-b", "--no-pager"]
    cursor_record = subprocess.check_output([*journal, "-n", "0", "--show-cursor"], text=True)
    cursor = next((row.removeprefix("-- cursor: ") for row in cursor_record.splitlines()
                   if row.startswith("-- cursor: ")), "")
    if not cursor or cursor.startswith("--"):
        raise RuntimeError("kernel journal cursor unavailable")
    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByPciBusId("00000000:01:00.0")
        print(json.dumps(dict(device=nv.nvmlDeviceGetName(gpu),
                              driver=nv.nvmlSystemGetDriverVersion(),
                              memory_bytes=nv.nvmlDeviceGetMemoryInfo(gpu).total)), flush=True)
        deadline = monotonic() + args.seconds
        last_gpu_sample = float("-inf")

        def check(*, force=False):
            nonlocal last_gpu_sample
            now = monotonic()
            cpu_temp = int(read(thermal))
            thermal_stop = not args.no_thermal_stops and (
                cpu_temp >= 85000 or read(throttle) != original_throttle)
            if now >= deadline or thermal_stop or read(ac) != "1":
                raise SystemExit("GPU host safety gate stopped the run")
            if not force and now - last_gpu_sample < .25:
                return
            last_gpu_sample = now
            temperature = nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU)
            reasons = nv.nvmlDeviceGetCurrentClocksEventReasons(gpu)
            usage = nv.nvmlDeviceGetUtilizationRates(gpu)
            print(json.dumps(dict(monotonic=now, gpu_c=temperature, cpu_mC=cpu_temp,
                                  cpu_throttle_count=int(read(throttle)),
                                  event_mask=reasons, vram_bytes=nv.nvmlDeviceGetMemoryInfo(gpu).used,
                                  gpu_utilization=usage.gpu,
                                  decoder_utilization=utilization(nv.nvmlDeviceGetDecoderUtilization, gpu),
                                  encoder_utilization=utilization(nv.nvmlDeviceGetEncoderUtilization, gpu),
                                  graphics_clock_mhz=nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_GRAPHICS),
                                  power_mw_raw=nv.nvmlDeviceGetPowerUsage(gpu),
                                  compute_pids=[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu)])),
                  flush=True)
            if not args.no_thermal_stops and (temperature >= 86 or reasons & (8 | 64 | 128)):
                raise SystemExit("GPU temperature or hardware event stopped the run")
            faults = subprocess.run([*journal, "--after-cursor", cursor, "-g", "NVRM: Xid|fallen off the bus"],
                                    capture_output=True, text=True, check=False)
            if faults.returncode not in (0, 1):
                raise RuntimeError(faults.stderr)
            if faults.returncode == 0:
                print(faults.stdout, flush=True)
                raise SystemExit("GPU driver fault stopped the run")

        check()
        result = run_guarded(["taskset", "-c", args.cpus, *args.command], check)
        check(force=True)
        return result
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    sys.exit(main())
