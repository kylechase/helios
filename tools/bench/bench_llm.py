#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible chat server (Helios or llama.cpp llama-server).

Measures, from the client side over a streaming /v1/chat/completions request:
  * TTFT and prompt prefill rate (prompt_tokens / TTFT) at several prompt sizes
  * token generation rate (completion tokens after the first / time after the first token)
  * peak memory in use (MemTotal - MemAvailable) above an idle baseline, sampled every 250 ms

Every prompt starts with a random nonce so no prefix cache (Helios NVMe checkpoints,
llama.cpp slot reuse) can serve it.  Stdlib only, so it runs on any host with python3.

  bench_llm.py --url http://127.0.0.1:8096 --label "helios q4 nvme" \
      --baseline-mb 12345 --out results.jsonl
"""
import argparse
import json
import random
import shlex
import statistics
import subprocess
import threading
import time
import urllib.request

WORDS = (
    "river mountain copper lantern velvet orbit harbor meadow signal canyon ember quartz "
    "falcon prism tundra willow beacon cobalt glacier saffron thunder marble cedar nebula "
    "voltage harvest compass granite ripple summit lattice crimson fjord meteor pepper "
    "anchor bramble citadel dynamo estuary flint gossamer hollow ivory juniper kestrel "
    "lagoon mosaic nectar obsidian pylon quiver rampart sorrel tangent umber vortex "
    "wharf yarrow zenith alloy basalt cinder delta fennel garnet heron indigo jasper"
).split()


def mem_used_mb():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0])
    return (info["MemTotal"] - info["MemAvailable"]) / 1024.0


class MemSampler(threading.Thread):
    """System-wide MemTotal-MemAvailable peak (context only; see mem_probe.py for why)."""
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = mem_used_mb()
        self.stop_evt = threading.Event()

    def run(self):
        while not self.stop_evt.is_set():
            self.peak = max(self.peak, mem_used_mb())
            time.sleep(0.25)


class ProbeReader(threading.Thread):
    """Reads mem_probe.py JSON lines from a subprocess and keeps the peak total."""
    def __init__(self, cmd, probe_path):
        super().__init__(daemon=True)
        self.proc = subprocess.Popen(shlex.split(cmd), stdin=open(probe_path, "rb"),
                                     stdout=subprocess.PIPE, text=True)
        self.peak = {"total_mb": 0.0, "anon_mb": 0.0, "file_mb": 0.0, "gpu_mb": 0.0}

    def run(self):
        for line in self.proc.stdout:
            try:
                s = json.loads(line)
            except ValueError:
                continue
            total = s["anon_mb"] + s.get("file_mb", 0.0) + s["gpu_mb"]
            if total > self.peak["total_mb"]:
                self.peak = {"total_mb": total, **s}

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)


def make_prompt(n_words, rng):
    nonce = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(24))
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return f"[{nonce}] Read the following word list, then reply with only the word OK.\n\n{body}"


def stream_chat(url, model, messages, max_tokens, sampling, timeout=1800):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
        **sampling,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = t_last = None
    n_chunks = 0
    usage = timings = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    n_chunks += 1
    return {
        "ttft_s": (t_first - t0) if t_first else None,
        "gen_s": (t_last - t_first) if t_first else None,
        "total_s": time.perf_counter() - t0,
        "chunks": n_chunks,
        "usage": usage,
        "timings": timings,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="bench")
    ap.add_argument("--label", required=True)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--baseline-mb", type=float, required=True,
                    help="MemTotal-MemAvailable (MiB) measured with no model loaded")
    ap.add_argument("--load-s", type=float, default=None, help="server load time, recorded as-is")
    ap.add_argument("--prompt-words", default="384,3072,12288,24576",
                    help="word counts for the prefill sweep (~1.3 tokens per word)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--mem-cmd", required=True,
                    help="command that runs mem_probe.py from stdin in the server's namespace, "
                         "e.g. 'docker exec -i NAME python3 - /opt/helios/helios'")
    ap.add_argument("--mem-only", action="store_true",
                    help="memory pass: one prompt at the largest size and one generation, peak memory only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mem_only:
        a.prompt_words = a.prompt_words.split(",")[-1]
        a.reps = 1

    rng = random.Random(1234)
    sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    sampler = MemSampler()
    sampler.start()
    import os
    probe = ProbeReader(a.mem_cmd, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mem_probe.py"))
    probe.start()

    # Warm-up (kernels, graphs, allocator) - not recorded.
    stream_chat(a.url, a.model, [{"role": "user", "content": make_prompt(200, rng)}], 16, sampling)

    prefill = []
    for words in [int(w) for w in a.prompt_words.split(",")]:
        runs = []
        for _ in range(a.reps):
            r = stream_chat(a.url, a.model, [{"role": "user", "content": make_prompt(words, rng)}], 1, sampling)
            pt = (r["usage"] or {}).get("prompt_tokens")
            cached = ((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens") \
                or (r["timings"] or {}).get("cache_n") or 0
            runs.append({"prompt_tokens": pt, "cached": cached, "ttft_s": r["ttft_s"],
                         "pp_tps": pt / r["ttft_s"] if pt and r["ttft_s"] else None})
            print(f"[{a.label}] prefill {pt} tok: TTFT {r['ttft_s']:.3f}s "
                  f"({runs[-1]['pp_tps']:.0f} tok/s, cached {cached})", flush=True)
        prefill.append({
            "prompt_tokens": round(statistics.median(x["prompt_tokens"] for x in runs)),
            "ttft_s": statistics.median(x["ttft_s"] for x in runs),
            "pp_tps": statistics.median(x["pp_tps"] for x in runs),
            "runs": runs,
        })

    gen_runs = []
    story = ("Write a long, detailed short story about a lighthouse keeper who finds a "
             "mysterious map. Keep writing until you are told to stop.")
    for _ in range(a.reps):
        nonce = "".join(rng.choice("abcdefghij") for _ in range(16))
        r = stream_chat(a.url, a.model, [{"role": "user", "content": f"[{nonce}] {story}"}],
                        a.gen_tokens, sampling)
        ct = (r["usage"] or {}).get("completion_tokens") or r["chunks"]
        tps = (ct - 1) / r["gen_s"] if r["gen_s"] else None
        gen_runs.append({"completion_tokens": ct, "gen_s": r["gen_s"], "tg_tps": tps,
                         "server_tg_tps": (r["timings"] or {}).get("predicted_per_second")})
        print(f"[{a.label}] generate {ct} tok: {tps:.1f} tok/s", flush=True)

    sampler.stop_evt.set()
    sampler.join()
    probe.stop()
    probe.join(timeout=10)
    rec = {
        "machine": a.machine,
        "label": a.label,
        "load_s": a.load_s,
        "baseline_mb": a.baseline_mb,
        "peak_mb": sampler.peak,
        "mem_gib": probe.peak["total_mb"] / 1024.0,
        "mem_anon_gib": probe.peak["anon_mb"] / 1024.0,
        "mem_file_gib": probe.peak.get("file_mb", 0.0) / 1024.0,
        "mem_gpu_gib": probe.peak["gpu_mb"] / 1024.0,
        "system_delta_gib": (sampler.peak - a.baseline_mb) / 1024.0,
        "prefill": prefill,
        "tg_tps": statistics.median(x["tg_tps"] for x in gen_runs),
        "gen_runs": gen_runs,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mem_only": a.mem_only,
    }
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{a.label}] tg {rec['tg_tps']:.1f} tok/s, mem {rec['mem_gib']:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
