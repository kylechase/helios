#!/usr/bin/env python3
"""Run Helios's built-in Mirage benchmark in a container and record it as JSONL.

  bench_mirage.py --image helios:bench --weights ~/models/cactus-mirage \
      --picture coco-231049.jpg --machine "Strix Halo (...)" --engine "Helios HIP" \
      --docker-args "--device /dev/kfd --device /dev/dri --group-add 44 --group-add 991" \
      --out results/mirage.jsonl

Parses the `--mirage-bench` report: end-to-end images/s per batch size for detection
(with and without masks) and Scene-Graph decode tokens/s with and without MTP.
"""
import argparse
import json
import os
import re
import shlex
import subprocess

ROW = re.compile(r"^\s*(?P<name>.+?)\s+: E2E\s+(?P<e2e_ms>[\d.]+) ms \(\s*(?P<e2e_ips>[\d.]+) img/s\) \| "
                 r"GPU\s+(?P<gpu_ms>[\d.]+) ms \(\s*(?P<gpu_ips>[\d.]+) img/s\)")
# HIP prints "SceneGraph (think, MTP=1) : E2E ... | Dec ... (N tok = X tok/s)",
# SYCL prints "Scene-Graph (think, MTP=1) : E2E ... (decode ... / N toks = X tok/s)".
SCENE = re.compile(r"Scene-?Graph \(think, MTP=(?P<mtp>\d)\).*?(?P<tps>[\d.]+) tok/s")
BATCH = re.compile(r"B=(\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", required=True, help="dir with mirage.safetensors + config.json")
    ap.add_argument("--picture", required=True)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--docker-args", default="")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    pic_dir, pic = os.path.split(os.path.abspath(a.picture))
    cmd = (["docker", "run", "--rm", "--security-opt", "seccomp=unconfined"] + shlex.split(a.docker_args) +
           ["-v", f"{os.path.abspath(a.weights)}:/mirage:ro", "-v", f"{pic_dir}:/pics:ro", a.image,
            "--model", "none", "--mirage-weights", "/mirage",
            "--mirage-bench", f"/pics/{pic}", "--mirage-frames", str(a.frames)])
    rows = {}
    for run in range(a.runs):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        text = p.stdout + p.stderr
        if p.returncode != 0 and "E2E" not in text:
            raise SystemExit(f"mirage bench failed:\n{text[-3000:]}")
        for line in text.splitlines():
            m = ROW.search(line)
            if m:
                name = m["name"].strip()
                b = int(BATCH.search(name).group(1))
                mode = "Detect + masks" if "Masks" in name else "Detect only"
                rows.setdefault((mode, b), []).append(float(m["e2e_ips"]))
            m = SCENE.search(line)
            if m:
                mode = "Scene graph, MTP" if m["mtp"] == "1" else "Scene graph"
                rows.setdefault((mode, 1), []).append(float(m["tps"]))
        print(f"run {run + 1}: {len(rows)} rows", flush=True)

    with open(a.out, "a") as f:
        for (mode, b), vals in sorted(rows.items()):
            vals.sort()
            rec = {"machine": a.machine, "engine": a.engine, "mode": mode, "batch": b,
                   "img_s": vals[len(vals) // 2], "runs": vals,
                   "unit": "tokens/s" if mode.startswith("Scene") else "images/s"}
            f.write(json.dumps(rec) + "\n")
            print(rec, flush=True)


if __name__ == "__main__":
    main()
