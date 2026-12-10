"""Ten consecutive three-slot reviews, with comparable idle and native VRAM observations."""
import argparse
import datetime
import json
import string
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from replay import wave


def get_json(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def idle(args):
    until = time.monotonic() + 40
    while time.monotonic() < until:
        models = get_json(args.endpoint.rstrip("/") + "/v1/models")["data"]
        model = next(item for item in models if item["id"] == args.model)
        status = model["meta"]
        live = get_json(args.metrics)["live"]
        if (not any(status.get(k) for k in ("queued", "inflight", "loading"))
                and not live.get("admitting") and len(live["slots"]) == 3
                and all(s["state"] == "idle" for s in live["slots"])):
            return
        time.sleep(0.25)
    raise RuntimeError("Timed out waiting for all three slots to be idle")


def query(kind, fields):
    result = subprocess.check_output(["nvidia-smi", f"--query-{kind}={fields}",
                                      "--format=csv,noheader,nounits"], text=True)
    return [line.strip().split(", ") for line in result.splitlines() if line.strip()]


def identity():
    result = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = cmdline.read_bytes().split(b"\0")[0]
            if cmd.endswith(b"/bin/strata"):
                start_ticks = (cmdline.parent / "stat").read_text().rsplit(")", 1)[1].split()[19]
                result.append([int(cmdline.parent.name), int(start_ticks)])
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    if len(result) != 1:
        raise RuntimeError(f"Expected one native Strata engine, found {result!r}")
    return result[0]


def snapshot(args, dest, n, sample, expected):
    idle(args)
    actual = identity()
    if actual != expected:
        raise RuntimeError("Native engine identity changed during the sequence")
    devices = [{"index": int(i), "bus": bus, "used_mib": int(used), "free_mib": int(free),
                "util_percent": int(util)} for i, bus, used, free, util in
               query("gpu", "index,pci.bus_id,memory.used,memory.free,utilization.gpu")]
    apps = [{"bus": bus, "pid": int(pid), "process": Path(name).name, "used_mib": used}
            for bus, pid, name, used in query("compute-apps", "gpu_bus_id,pid,process_name,used_gpu_memory")]
    row = {"round": n, "sample": sample, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "native_pid_and_start": actual, "gpu": devices, "apps": apps}
    with dest.open("a", encoding="utf-8") as out:
        print(json.dumps(row), file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "metrics", "model"):
        parser.add_argument("--" + name, required=True)
    for name in ("output", "prompts", "log"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    memory_file = args.output.with_name(args.output.stem + "-memory.jsonl")
    event_file = args.output.with_name(args.output.stem + "-events.log")
    if any(p.exists() for p in (args.output, memory_file, event_file)):
        parser.error("choose a new output basename")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if len(prompts) != 3:
        parser.error("expected three historical review prompts")
    native = identity()
    snapshot(args, memory_file, 0, 1, native)
    time.sleep(1)
    snapshot(args, memory_file, 0, 2, native)
    letters = string.ascii_uppercase + "abcd"
    for n in range(1, 11):
        start = 3 * (n - 1)
        texts = [letter + "\n\n" + p for letter, p in zip(letters[start:start + 3], prompts)]
        log_offset = args.log.stat().st_size
        wave(args, "ten_reviews", n, texts, 384)
        snapshot(args, memory_file, n, 1, native)
        time.sleep(1)
        snapshot(args, memory_file, n, 2, native)
        if args.log.stat().st_size < log_offset:
            raise RuntimeError("Engine log rotated during wave")
        with args.log.open("rb") as log, event_file.open("a", encoding="utf-8") as out:
            log.seek(log_offset)
            print(f"--- wave {n} ---", file=out)
            for line in log.read().decode(errors="replace").splitlines():
                if any(word in line for word in ("coalesce:", "co-read", "VRAM free before",
                                                  "captur", "older batch", "OVERFLOW", "out of memory")):
                    if "/data/" not in line and "/models/" not in line:
                        print(line, file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
