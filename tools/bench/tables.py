#!/usr/bin/env python3
"""Print the README benchmark tables (Markdown) from the same JSONL files plot.py reads."""
import argparse
import json

from plot import RANK, MACHINE_SHORT, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="*", default=[])
    ap.add_argument("--mem", nargs="*", default=[])
    ap.add_argument("--mirage", nargs="*", default=[])
    ap.add_argument("--notes")
    a = ap.parse_args()
    llm, mem, mir = load(a.llm), load(a.mem), load(a.mirage)
    notes = {}
    if a.notes:
        notes = {(x["machine"], x["label"]): x["note"] for x in json.load(open(a.notes))}
    memo = {(r["machine"], r["label"]): r for r in mem}

    machines = []
    for r in llm:
        if r["machine"] not in machines:
            machines.append(r["machine"])
    labels = sorted({r["label"] for r in llm} | {l for _, l in notes}, key=lambda l: RANK.get(l, 99))
    sizes = [p["prompt_tokens"] for p in llm[0]["prefill"]]

    for m in machines:
        print(f"\n**{m}**\n")
        hdr = ["Configuration", "Generation (tok/s)"] + \
              [f"Prefill {s / 1000:.1f}K (tok/s)" for s in sizes] + \
              [f"TTFT {s / 1000:.1f}K (s)" for s in sizes] + ["Memory (GiB)"]
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for l in labels:
            r = next((x for x in llm if x["machine"] == m and x["label"] == l), None)
            if r is None:
                if (m, l) in notes:
                    print(f"| {l} | {notes[(m, l)]} |" + " |" * (len(hdr) - 2))
                continue
            mr = memo.get((m, l))
            mem_s = (f"{mr['mem_gib']:.1f} ({mr['mem_gpu_gib']:.1f} GPU + {mr['mem_anon_gib']:.1f} host"
                     f" + {mr['mem_file_gib']:.1f} mapped)") if mr else "pending"
            cells = [l, f"{r['tg_tps']:.1f}"] + [f"{p['pp_tps']:,.0f}" for p in r["prefill"]] + \
                    [f"{p['ttft_s']:.2f}" for p in r["prefill"]] + [mem_s]
            print("| " + " | ".join(cells) + " |")

    if mir:
        print("\n| Machine | Detect B=1 | Detect B=4 | Detect B=8 | Detect B=12 | Detect+masks B=1 | "
              "Detect+masks B=4 | Scene graph (tok/s) | Scene graph + MTP (tok/s) |")
        print("|---|---|---|---|---|---|---|---|---|")
        keys = [("Detect only", 1), ("Detect only", 4), ("Detect only", 8), ("Detect only", 12),
                ("Detect + masks", 1), ("Detect + masks", 4), ("Scene graph", 1), ("Scene graph, MTP", 1)]
        engines = []
        for r in mir:
            if (r["machine"], r["engine"]) not in engines:
                engines.append((r["machine"], r["engine"]))
        for mach, eng in engines:
            pts = {(r["mode"], r["batch"]): r["img_s"] for r in mir if (r["machine"], r["engine"]) == (mach, eng)}
            print(f"| {MACHINE_SHORT(mach)} ({eng}) | " +
                  " | ".join(f"{pts[k]:,.0f}" if k in pts else "-" for k in keys) + " |")


if __name__ == "__main__":
    main()
