#!/usr/bin/env python3
"""Render README benchmark charts (light + dark PNGs) from bench_llm.py / bench_mirage.py JSONL.

  plot.py --llm results/strix.jsonl results/intel.jsonl --mirage results/mirage.jsonl --out docs/bench
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]),
}
# Fixed slot per configuration, so a config keeps its color in every chart.
ORDER = [
    ("llama.cpp", 1),
    ("Helios q4, Engram on NVMe", 0),
    ("Helios q4, Engram in RAM", 2),
    ("Helios hybrid, Engram on NVMe", 3),
    ("Helios q8, Engram on NVMe", 4),
    ("Helios low-RAM (MoE on NVMe, 10 GB slab)", 5),
]
SLOT = dict(ORDER)
RANK = {name: i for i, (name, _) in enumerate(ORDER)}
MACHINE_SHORT = lambda m: m.split(" (")[0]  # noqa: E731


def style(ax, t):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9)
    ax.grid(color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def fig_for(t, ncols, h):
    fig, axes = plt.subplots(1, ncols, figsize=(5.6 * ncols, h), facecolor=t["surface"], squeeze=False)
    return fig, axes[0]


def save(fig, out, name, theme):
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{name}-{theme}.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def load(paths):
    recs = []
    for p in paths:
        with open(p) as f:
            recs += [json.loads(line) for line in f if line.strip()]
    return recs


def by_machine(recs):
    machines = []
    for r in recs:
        if r["machine"] not in machines:
            machines.append(r["machine"])
    return [(m, sorted([r for r in recs if r["machine"] == m], key=lambda r: RANK.get(r["label"], 99)))
            for m in machines]


NOTES = {}  # (machine, label) -> text shown in place of a missing bar


def rows(recs):
    """Every configuration measured on any machine, in fixed order: one row each, top to bottom."""
    labels = sorted({r["label"] for r in recs} | {l for _, l in NOTES}, key=lambda l: RANK.get(l, 99))
    return labels, {l: len(labels) - 1 - i for i, l in enumerate(labels)}


def draw_notes(ax, machine, ypos, have, xmax, t):
    for (m, label), note in NOTES.items():
        if m == machine and label not in have and label in ypos:
            ax.text(xmax * 0.01, ypos[label], note, va="center", fontsize=9, color=t["ink2"], style="italic")


def hbar(recs, key, fmt, xlabel, title, name, out, theme):
    t = THEMES[theme]
    groups = by_machine(recs)
    labels, ypos = rows(recs)
    n = len(labels)
    fig, axes = fig_for(t, len(groups), 0.45 * n + 1.4)
    xmax = max(key(r) for r in recs) * 1.22
    for ax, (machine, rs) in zip(axes, groups):
        style(ax, t)
        ax.grid(axis="y", visible=False)
        ys = [ypos[r["label"]] for r in rs]
        vals = [key(r) for r in rs]
        ax.barh(ys, vals, height=0.62, color=[t["series"][SLOT.get(r["label"], 0)] for r in rs],
                edgecolor=t["surface"], linewidth=2)
        for y, v in zip(ys, vals):
            ax.text(v + xmax * 0.01, y, fmt(v), va="center", fontsize=9, color=t["ink"])
        draw_notes(ax, machine, ypos, {r["label"] for r in rs}, xmax, t)
        ax.set_yticks([ypos[l] for l in labels], [l.replace("Helios ", "") for l in labels], color=t["ink"])
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xlabel(xlabel, color=t["ink2"], fontsize=9)
        ax.set_title(MACHINE_SHORT(machine), color=t["ink"], fontsize=11, loc="left")
    fig.suptitle(title, color=t["ink"], fontsize=12, x=0.01, ha="left")
    save(fig, out, name, theme)


def mem_stacked(recs, title, name, out, theme):
    """Stacked horizontal bars: GPU buffers, host memory, mapped files (from --mem-only runs)."""
    t = THEMES[theme]
    groups = by_machine(recs)
    labels, ypos = rows(recs)
    n = len(labels)
    fig, axes = fig_for(t, len(groups), 0.45 * n + 1.9)
    parts = [("mem_gpu_gib", "GPU buffers", t["series"][0]),
             ("mem_anon_gib", "Host memory", t["series"][2]),
             ("mem_file_gib", "Mapped files (page cache)", t["series"][3])]
    xmax = max(r["mem_gib"] for r in recs) * 1.25
    for ax, (machine, rs) in zip(axes, groups):
        style(ax, t)
        ax.grid(axis="y", visible=False)
        ys = [ypos[r["label"]] for r in rs]
        left = [0.0] * len(rs)
        for key, label, color in parts:
            vals = [r.get(key, 0.0) for r in rs]
            ax.barh(ys, vals, left=left, height=0.62, color=color, edgecolor=t["surface"], linewidth=2,
                    label=label)
            left = [a + b for a, b in zip(left, vals)]
        for y, r in zip(ys, rs):
            ax.text(r["mem_gib"] + xmax * 0.01, y, f"{r['mem_gib']:.1f} GiB", va="center", fontsize=9,
                    color=t["ink"])
        draw_notes(ax, machine, ypos, {r["label"] for r in rs}, xmax, t)
        ax.set_yticks([ypos[l] for l in labels], [l.replace("Helios ", "") for l in labels], color=t["ink"])
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xlabel("GiB at peak (37K-token prompt, then generation)", color=t["ink2"], fontsize=9)
        ax.set_title(MACHINE_SHORT(machine), color=t["ink"], fontsize=11, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
                     bbox_to_anchor=(0.5, -0.01))
    for txt in leg.get_texts():
        txt.set_color(t["ink"])
    fig.suptitle(title, color=t["ink"], fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out, f"{name}-{theme}.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def lines(recs, key, ylabel, title, name, out, theme, logy=False):
    t = THEMES[theme]
    groups = by_machine(recs)
    fig, axes = fig_for(t, len(groups), 4.0)
    for ax, (machine, rs) in zip(axes, groups):
        style(ax, t)
        for r in rs:
            xs = [p["prompt_tokens"] for p in r["prefill"]]
            ys = [key(p) for p in r["prefill"]]
            ax.plot(xs, ys, color=t["series"][SLOT.get(r["label"], 0)], linewidth=2, marker="o",
                    markersize=5, markeredgecolor=t["surface"], markeredgewidth=1.5, label=r["label"])
        ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks([p["prompt_tokens"] for p in rs[0]["prefill"]],
                      [f"{p['prompt_tokens'] / 1000:.1f}K" for p in rs[0]["prefill"]])
        ax.minorticks_off()
        ax.set_xlabel("prompt length (tokens)", color=t["ink2"], fontsize=9)
        ax.set_ylabel(ylabel, color=t["ink2"], fontsize=9)
        ax.set_title(MACHINE_SHORT(machine), color=t["ink"], fontsize=11, loc="left")
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    order = sorted(range(len(labels)), key=lambda i: RANK.get(labels[i], 99))
    leg = fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
                     ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    for txt in leg.get_texts():
        txt.set_color(t["ink"])
    fig.suptitle(title, color=t["ink"], fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(out, f"{name}-{theme}.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def mirage(recs, out, theme):
    """recs: {"machine", "engine", "mode", "batch", "img_s"} rows from bench_mirage.py."""
    t = THEMES[theme]
    machine_color = [t["series"][0], t["series"][2]]
    engines = []
    for r in recs:
        k = (r["machine"], r["engine"])
        if k not in engines:
            engines.append(k)
    # Panels: x categories are batch sizes, or MTP off/on for the scene graph.
    panels = [
        ("Detection", "images/s", [(f"B={b}", "Detect only", b) for b in (1, 4, 8, 12)]),
        ("Detection + instance masks", "images/s", [(f"B={b}", "Detect + masks", b) for b in (1, 4)]),
        ("Scene-graph decoding (B=1)", "tokens/s", [("MTP off", "Scene graph", 1), ("MTP on", "Scene graph, MTP", 1)]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), facecolor=t["surface"],
                             gridspec_kw={"width_ratios": [4, 2, 2]})
    width = 0.8 / len(engines)
    for ax, (title, unit, cats) in zip(axes, panels):
        style(ax, t)
        ax.grid(axis="x", visible=False)
        for i, k in enumerate(engines):
            pts = {(r["mode"], r["batch"]): r["img_s"] for r in recs if (r["machine"], r["engine"]) == k}
            xs, ys = [], []
            for j, (_, mode, b) in enumerate(cats):
                if (mode, b) in pts:
                    xs.append(j + (i - (len(engines) - 1) / 2) * width)
                    ys.append(pts[(mode, b)])
            ax.bar(xs, ys, width=width, color=machine_color[i % 2], edgecolor=t["surface"], linewidth=2,
                   label=f"{MACHINE_SHORT(k[0])}: {k[1]}")
            for x, y in zip(xs, ys):
                ax.text(x, y, f"{y:.0f}", ha="center", va="bottom", fontsize=8, color=t["ink"])
        ax.set_xticks(range(len(cats)), [c[0] for c in cats], color=t["ink"])
        ax.set_ylabel(unit, color=t["ink2"], fontsize=9)
        ax.set_title(title, color=t["ink"], fontsize=11, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9,
                     bbox_to_anchor=(0.5, -0.01))
    for txt in leg.get_texts():
        txt.set_color(t["ink"])
    fig.suptitle("Cactus Mirage image analysis, end to end (higher is better)", color=t["ink"],
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(out, f"mirage-{theme}.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="*", default=[])
    ap.add_argument("--mem", nargs="*", default=[], help="--mem-only JSONL runs")
    ap.add_argument("--mirage", nargs="*", default=[])
    ap.add_argument("--notes", help="JSON list of {machine, label, note} for configs with no result")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.notes:
        with open(a.notes) as f:
            NOTES.update({(x["machine"], x["label"]): x["note"] for x in json.load(f)})
    os.makedirs(a.out, exist_ok=True)
    llm = load(a.llm)
    mir = load(a.mirage)
    mem = load(a.mem)
    for theme in THEMES:
        if llm:
            hbar(llm, lambda r: r["tg_tps"], lambda v: f"{v:.1f}", "tokens/s",
                 "Token generation (higher is better)", "llm-generation", a.out, theme)
            lines(llm, lambda p: p["pp_tps"], "tokens/s",
                  "Prompt prefill throughput (higher is better)", "llm-prefill", a.out, theme)
            lines(llm, lambda p: p["ttft_s"], "seconds (log scale)",
                  "Time to first token (lower is better)", "llm-ttft", a.out, theme, logy=True)
        if mem:
            mem_stacked(mem, "Memory held by the server (lower is better)", "llm-memory", a.out, theme)
        if mir:
            mirage(mir, a.out, theme)


if __name__ == "__main__":
    main()
