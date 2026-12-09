"""Wait until enough RAM is free on the shared machine, then run capture + analysis.

Polls physical free RAM every 60 s (no torch import while waiting). The main experiment in
this folder frees RAM only briefly between model loads, so the gate is strict (agreed with
that session): bf16 only, started when >= 12 GB has been free on 3 consecutive polls 1 min
apart; mirror_capture.py aborts if free RAM drops under 2 GB during the run. Then runs mirror_analyze.py (no model).

Usage:  PYTHONIOENCODING=utf-8 PYTHONPATH=src python -P src/mirror_run.py [--max-wait-min 240]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import ctypes


def free_ram_gb() -> float:  # same as mirror_capture.free_ram_gb, without importing torch
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ap / 2**30

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-wait-min", type=float, default=240)
    ap.add_argument("--min-free-gb", type=float, default=12.0)
    ap.add_argument("--polls", type=int, default=3)
    args = ap.parse_args()
    t0, ok = time.time(), 0
    while True:
        free = free_ram_gb()
        ok = ok + 1 if free >= args.min_free_gb else 0
        print(f"{time.strftime('%H:%M:%S')} free {free:.1f} GB  ok {ok}/{args.polls}", flush=True)
        if ok >= args.polls:
            break
        if time.time() - t0 > args.max_wait_min * 60:
            sys.exit("gave up waiting for RAM")
        time.sleep(60)
    mode = "bf16"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT / "src"))
    py = sys.executable
    r = subprocess.run([py, "-P", str(ROOT / "src" / "mirror_capture.py"), "--dtype", mode,
                        "--min-free-gb", str(args.min_free_gb)], env=env)
    if r.returncode:
        sys.exit(f"capture failed ({r.returncode})")
    r = subprocess.run([py, "-P", str(ROOT / "src" / "mirror_analyze.py")], env=env)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
