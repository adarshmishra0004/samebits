#!/usr/bin/env python
"""Sample the memory of the model servers while a long batch runs (the pilot measures peak memory per config).

    .venv/bin/python scripts/mem_sampler.py pilot/health/mem.jsonl [--every 10]       # runs until it is stopped (SIGTERM / Ctrl-C)

One JSON line per sample: ``{"ts": epoch seconds, "llama_gb": resident size of every llama-server, "proxy_gb": resident size of every
samebits proxy (MLX loads its model inside the proxy), "swap_gb": swap in use, "free_pct": the system's free-memory percentage}``.
``samebits.pilotreport`` takes the maximum of llama_gb + proxy_gb over each run's start and end as the run's peak memory.
Standard library only; one `ps` call and one `sysctl` call per sample, so it does not disturb a timing measurement.
"""
from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path


def sample() -> dict[str, float]:
    ps = subprocess.run(["ps", "-axo", "rss=,command="], capture_output=True, text=True, check=False).stdout
    llama = proxy = 0
    for line in ps.splitlines():
        rss, _, cmd = line.strip().partition(" ")
        if not rss.isdigit():
            continue
        if "llama-server" in cmd and "mem_sampler" not in cmd:
            llama += int(rss)
        elif "samebits.proxy" in cmd and "mem_sampler" not in cmd:
            proxy += int(rss)
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=False).stdout
    m = re.search(r"used = ([\d.]+)M", swap)
    free = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, check=False).stdout
    f = re.search(r"free percentage: (\d+)%", free)
    return {"ts": time.time(), "llama_gb": round(llama / 1048576, 3), "proxy_gb": round(proxy / 1048576, 3),
            "swap_gb": round(float(m.group(1)) / 1024, 3) if m else 0.0, "free_pct": int(f.group(1)) if f else -1}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--every", type=float, default=10.0)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    with open(args.out, "a", encoding="utf-8") as f:
        while not stop["now"]:
            f.write(json.dumps(sample()) + "\n")
            f.flush()
            try:
                time.sleep(args.every)
            except KeyboardInterrupt:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
