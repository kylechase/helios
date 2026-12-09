#!/usr/bin/env python3
"""Stream the memory held by an inference server, one JSON line per sample.

Run it in the server's PID namespace (for a container: `docker exec -i NAME python3 - PATTERN
< mem_probe.py`), because reading another user's /proc/<pid>/fdinfo needs to be that user.

Counts, for every process whose command line contains PATTERN:
  * RssAnon + RssShmem from /proc/<pid>/status (heap, KV cache in host memory, shared buffers)
  * RssFile: file pages the process keeps mapped and resident (mmap'd weights, an Engram
    table pre-faulted into RAM).  Reported separately: the kernel can drop these under
    pressure, at the cost of re-reading them from disk
  * GPU buffers the driver keeps resident for the process: drm-resident-* (or amdgpu's older
    drm-memory-*) from /proc/<pid>/fdinfo, once per drm-client-id
Unmapped page cache is not counted.  System-wide
MemAvailable is no use here: the GPU drivers keep freed pages in a pool, so the next
server reuses them without moving the needle.
"""
import json
import os
import sys
import time


def procs(pattern):
    me = os.getpid()
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == me:
            continue
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if pattern in cmd and "mem_probe" not in cmd and "bench_llm" not in cmd and not cmd.startswith(("sh ", "/bin/sh ", "bash ")):
            yield int(p)


def sample(pattern):
    anon = gpu = filed = 0
    clients = set()
    for pid in procs(pattern):
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith(("RssAnon:", "RssShmem:")):
                        anon += int(line.split()[1])
                    elif line.startswith("RssFile:"):
                        filed += int(line.split()[1])
            for fd in os.listdir(f"/proc/{pid}/fdinfo"):
                try:
                    with open(f"/proc/{pid}/fdinfo/{fd}") as f:
                        text = f.read()
                except OSError:
                    continue
                if "drm-client-id" not in text:
                    continue
                kv = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
                cid = kv["drm-client-id"].strip()
                if cid in clients:
                    continue
                clients.add(cid)
                keys = [k for k in kv if k.startswith("drm-resident-")] or \
                       [k for k in kv if k.startswith("drm-memory-")]
                for k in keys:
                    v = kv[k].split()
                    gpu += int(v[0]) * {"KiB": 1, "MiB": 1024, "GiB": 1024 * 1024}.get(v[1] if len(v) > 1 else "KiB", 1) \
                        if v[0].isdigit() else 0
        except OSError:
            continue
    return anon / 1024.0, filed / 1024.0, gpu / 1024.0


def main():
    pattern = sys.argv[1]
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    while True:
        a, fl, g = sample(pattern)
        print(json.dumps({"anon_mb": round(a, 1), "file_mb": round(fl, 1), "gpu_mb": round(g, 1)}), flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    main()
