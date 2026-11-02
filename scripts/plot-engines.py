#!/usr/bin/env python3

# Charts the four-engine Ornith comparison from results/*.json: results/plots/ornith_engines_speed.png
# (prefill and decode by prompt length) and ornith_engines_table.png (agent results).
# Usage: .venv/bin/python scripts/plot-engines.py [results_dir]
# shortcut: needs matplotlib (in .venv, not the repo's usual SVG+sips route, which is macOS-only); only the
# "diverse" (real Python source) speed files are read; the ML-coding column lists every sample found.

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL = "ornith15-35b-apex-compact"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
# (label, result-file engine prefix, colour, hatch). Palette slots 1-3 validated (validate_palette.js, light).
SERIES = [
    ("llama.cpp", "llama.cpp", "#2a78d6", None),
    ("UnbiasedStrata", "unbiased-strata", "#eb6834", None),
    ("PolyStrata, fast config", "polystrata", "#1baf7a", None),
    ("PolyStrata, safe config (--kv-whole)", "polystrata-kvwhole", "#1baf7a", "////"),
]
SIZES = [("4k", ""), ("16k", ""), ("32k", "-deep"), ("~120k", "-stress")]


def latest(pattern):
    files = sorted(glob.glob(pattern))
    return json.loads(Path(files[-1]).read_text()) if files else None


def speed(root, prefix, size, suffix):
    """(prefill, decode, prompt_tokens) of the real-text run, or None when it failed or is missing."""
    d = latest(f"{root}/engine-bench-{MODEL}-{prefix}{suffix}-2*.json")
    if not d or d.get("corpus", {}).get("mode") != "diverse" or d["engine"] != prefix + suffix:
        return None
    want = {"4k": 4096, "16k": 16384}.get(size)
    for s in d["sizes"]:
        if s["runs_ok"] and (want is None or s["target_prompt_tokens"] == want):
            return s["prefill_tps_median"], s["decode_tps_median"], s["prompt_tokens"]
    return None


def speed_chart(root, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), facecolor=SURFACE)
    width = 0.2
    for ax, idx, title, fmt in ((axes[0], 0, "Prefill  (tokens/s reading the prompt)", "{:,.0f}"),
                                (axes[1], 1, "Decode  (tokens/s generating the answer)", "{:.1f}")):
        ax.set_facecolor(SURFACE)
        for i, (label, prefix, colour, hatch) in enumerate(SERIES):
            for j, (size, suffix) in enumerate(SIZES):
                x = j + (i - 1.5) * (width + 0.015)
                r = speed(root, prefix, size, suffix)
                if r is None:
                    ax.text(x, 0, "out of VRAM" if prefix == "polystrata" else "n/a", rotation=90, ha="center",
                            va="bottom", fontsize=8, color=MUTED)
                    continue
                kw = dict(hatch=hatch, hatchcolor=SURFACE) if hatch else {}
                ax.bar(x, r[idx], width, color=colour, edgecolor=SURFACE, linewidth=1.5, **kw)
                ax.text(x, r[idx], fmt.format(r[idx]), ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(SIZES)), [f"{s} prompt" for s, _ in SIZES], fontsize=10, color=INK)
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", colors=MUTED, length=0)
        ax.tick_params(axis="x", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=SURFACE, hatch=h, hatchcolor=SURFACE) if h
               else plt.Rectangle((0, 0), 1, 1, facecolor=c) for _, _, c, h in SERIES]
    fig.legend(handles, [s[0] for s in SERIES], loc="upper center", ncol=4, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.905), labelcolor=INK)
    fig.text(0.04, 0.965, "Ornith 1.5 35B-A3B on a 6 GB laptop GPU: four engines, one GGUF", fontsize=17,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.04, 0.93, "Prefill and decode speed by prompt length, real Python source as the prompt, 131k-token window",
             fontsize=11, color=MUTED, ha="left", va="top")
    fig.text(0.04, 0.012, "RTX 4050 Laptop 6 GB, 15 GB RAM, APEX Compact GGUF (16.5 GB). Median of 3 runs at 4k and 16k, 1 run at 32k and ~120k. "
             "llama.cpp ca28b4b (--n-cpu-moe 38 --moe-cache on); UnbiasedStrata 22abfdb (poly.1 engines); PolyStrata v0.1.45-poly.7. "
             "Strata engines speculate ahead, llama.cpp does not. The 16.5 GB model exceeds usable RAM, so long prompts stream experts from SSD.",
             fontsize=7.5, color=MUTED, ha="left", va="bottom", wrap=True)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.12, wspace=0.12)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def pi_summary(root, kind, prefix):
    return latest(f"{root}/pi-{kind}-{MODEL}-{prefix}-2*/summary.json")


def table_chart(root, out):
    rows = []
    for label, prefix, _, hatch in SERIES:
        if hatch:
            continue
        short = pi_summary(root, "short-python", prefix)
        long_ = pi_summary(root, "long", prefix + ("" if prefix != "polystrata" else "-kvwhole"))
        ml = sorted(glob.glob(f"{root}/pi-ml-coding-{MODEL}-{prefix}-2*/summary.json"))
        samples = [json.loads(Path(f).read_text()) for f in ml]
        rows.append([
            label.replace(", fast config", ""),
            f"{short['passed']}/{short['total']}" if short else "n/a",
            (f"{long_['facts_correct']}/3 facts, {long_['elapsed_s'] / 60:.1f} min, "
             f"{long_['peak_context_tokens'] / 1000:.0f}k ctx") if long_ else "n/a",
            ", ".join(f"{s['passed']}/{s['total']}" for s in samples) or "n/a",
            ", ".join(f"{sum(t['elapsed_s'] for t in s['tasks']) / 60:.0f} min" for s in samples) or "n/a",
            # the newest sample only: earlier ones ran before the timing proxy counted tool-call tokens
            (f"{samples[-1]['timing']['prefill_tps']:.0f} / {samples[-1]['timing']['decode_tps']:.0f}"
             if samples and samples[-1].get("timing") else "n/a"),
        ])
    fig, ax = plt.subplots(figsize=(13, 3.9), facecolor=SURFACE)
    ax.axis("off")
    cols = ["Engine", "Pi short-python\n(6 tasks)", "Pi long session\n(read 44 files, ~94k tokens)",
            "ML coding eval\n(10 tasks, per sample)", "ML eval\nwall time", "Agent traffic tok/s\nprefill / decode"]
    t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    t.scale(1, 2.0)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURFACE)
        cell.get_text().set_color(INK)
        if r == 0:
            cell.set_text_props(fontweight="bold", color=INK)
            cell.set_height(cell.get_height() * 1.25)
    t.auto_set_column_width(range(len(cols)))
    fig.text(0.03, 1.0, "Same weights, same prompts: agent results", fontsize=16, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.93, "Pi coding agent, no output cap, 16k thinking budget where the engine supports it (not UnbiasedStrata).",
             fontsize=10, color=MUTED, va="top")
    fig.text(0.03, 0.0, "ML eval = numpy/pandas/sklearn tasks scored by running hidden tests; the model samples at temperature 0.6, so each "
             "listed score is one sample and small gaps are noise. PolyStrata: pi short-python and ML eval on the fast config, "
             "long session on the safe (--kv-whole) config. Strata (Niko1221) needs the MTP GGUF and could not load this file.",
             fontsize=7.5, color=MUTED, va="bottom", wrap=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = Path(root) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    speed_chart(root, out / "ornith_engines_speed.png")
    table_chart(root, out / "ornith_engines_table.png")
    for name in ("ornith_engines_speed.png", "ornith_engines_table.png"):
        assert (out / name).stat().st_size > 10000, name


if __name__ == "__main__":
    main()
