"""Figure: accuracy on new products against file size.

python src/figure.py   ->   results/size_accuracy.png
The figures of the results summary are drawn by src/summary.py with the functions at the end.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from compare import TEACHER, folder, load_run
from data import ROOT, load_split
from main_runs import SEEDS
from quantize import formats
from sizes import MODELS, with_format

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
LABELS_ONLY, TEACHERS = "#257de0", "#f47230"
SHAPE = {"16-bit": "o", "Q8_0": "s", "Q4_K_M": "D", "IQ3_XXS": "^", "IQ2_M": "v"}
TIER_NAMES = ["Clean", "Misspelled", "Conversational", "Self-correcting"]


def points(root=ROOT, split="test"):
    """For every model its files from large to small: MB, accuracy (mean, lowest and highest of 3 seeds) and mean per tier."""
    rows, out = load_split(split), {}
    for model in MODELS:
        out[model] = []
        for fmt in ["16-bit", *formats(model)]:
            where = [folder(f"{with_format(model, fmt)}-s{s}", split, root) for s in SEEDS]
            right = [100 * load_run(w, rows) for w in where]
            each = [r.mean() for r in right]
            out[model].append({"format": fmt, "mb": json.loads((where[0] / "run.json").read_text(encoding="utf-8"))["file_mb"], "mean": float(np.mean(each)),
                               "lo": float(min(each)), "hi": float(max(each)), "tiers": np.mean([r.mean(axis=0) for r in right], axis=0).tolist()})
    return out


def _panel(ax, data, value, size, bars=False):
    for model, files in sorted(data.items(), key=lambda item: item[0] == TEACHER):  # the 9B last: its smallest file lies on the 2B
        color = TEACHERS if model.endswith("-B") else LABELS_ONLY
        x, y = [f["mb"] for f in files], [value(f) for f in files]
        ax.plot(x, y, color=color, lw=2 if bars else 1.5, solid_capstyle="round", zorder=2 + (model == TEACHER))
        for f, a, b in zip(files, x, y):
            if bars:
                ax.plot([a, a], [f["lo"], f["hi"]], color=color, lw=1.2, zorder=2.5 + (model == TEACHER))
            ax.plot(a, b, SHAPE[f["format"]], color=color, ms=size, mec="white", mew=1.2 if bars else 0.6, zorder=3 + (model == TEACHER))
    reference = value(data[TEACHER][0])
    ax.axhline(reference, color=SOFT, lw=1.5 if bars else 1, dashes=(6, 4), zorder=1.5)
    ax.set_xscale("log")
    ax.set_xlim(190, 26000)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0, labelsize=9)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    return reference


def draw(data, out):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(11, 11), facecolor="white")
    grid = fig.add_gridspec(2, 4, height_ratios=[3, 1], hspace=0.3, wspace=0.12, left=0.065, right=0.98, top=0.895, bottom=0.045)
    ax = fig.add_subplot(grid[0, :])
    reference = _panel(ax, data, lambda f: f["mean"], 9, bars=True)
    ticks = [250, 500, 1000, 2000, 4000, 8000, 16000]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_ylim(56, 100)
    ax.set_xlabel("File size in MB (each step doubles)", color=SOFT, fontsize=10)
    ax.set_ylabel("Correct answers, %", color=SOFT, fontsize=10)
    ax.text(200, reference + 0.6, f"9B at 16-bit: {reference:.1f}%", color=SOFT, fontsize=9.5, va="bottom")
    # model, which of its files the name stands next to, offset in points, side
    names = [("9B", TEACHER, 0, (0, 11), "center"), ("9B at IQ2_M", TEACHER, 4, (0, -21), "center"), ("2B, both", "2b-B", 1, (0, 10), "center"),
             ("0.8B with teachers", "0.8b-B", 1, (0, 10), "center"), ("0.8B", "0.8b-A", 0, (12, -4), "left"), ("270M", "270m-A", 0, (12, -4), "left")]
    for text, model, i, offset, side in names:
        f = data[model][i]
        ax.annotate(text, (f["mb"], f["mean"]), offset, textcoords="offset points", ha=side, color=INK, fontsize=10.5)
    for i, name in enumerate(TIER_NAMES):
        small = fig.add_subplot(grid[1, i])
        _panel(small, data, lambda f, i=i: f["tiers"][i], 5)
        small.set_xticks([250, 1000, 4000, 16000], ["250", "1,000", "4,000", "16,000"])
        small.set_ylim(40, 102)
        small.set_yticks([40, 60, 80, 100], ["40", "60", "80", "100"] if i == 0 else [""] * 4)
        small.set_title(name, loc="left", fontsize=10.5, color=INK)
    fig.text(0.065, 0.972, "How small can the parser get? Accuracy on new products by file size", fontsize=15, color=INK, weight="bold")
    fig.text(0.065, 0.95, "Mean of 3 seeds; the thin bars show the lowest and highest seed. Below: the same files for each kind of command.", fontsize=10, color=SOFT)
    trained = [Line2D([], [], color=c, lw=2, label=t) for c, t in ((LABELS_ONLY, "Trained on labels"), (TEACHERS, "Labels and teachers"))]
    shapes = [Line2D([], [], color=SOFT, marker=m, ls="", ms=7, label=f) for f, m in SHAPE.items()]
    fig.legend(handles=trained + shapes, loc="upper left", bbox_to_anchor=(0.058, 0.942), ncols=7, frameon=False, fontsize=9.5, labelcolor=INK,
               columnspacing=1.6, handletextpad=0.5)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _quiet(ax, grid):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=SOFT, length=0, labelsize=9.5)


def _titles(fig, title, text, left, top):
    fig.text(left, top, title, fontsize=14, color=INK, weight="bold", va="top")
    fig.text(left, top - 0.36 / fig.get_figheight(), text, fontsize=10, color=SOFT, va="top")


def draw_planned(rows, out):
    """All planned comparisons: every seed, the mean and its 95% interval over seeds."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(11, 6.6), facecolor="white")
    fig.subplots_adjust(left=0.36, right=0.79, top=0.87, bottom=0.09)
    y, ticks = 0.0, []
    for i, r in enumerate(rows):
        y -= 1.0 + (0.6 if i and rows[i - 1]["h"] != r["h"] else 0)
        color = LABELS_ONLY if r["outcome"] == "holds" else "#8a8a8a"
        ax.plot([r["lo"], r["hi"]], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r["seeds"], [y - 0.3] * len(r["seeds"]), "o", color="white", mec=color, mew=1.3, ms=5.5, zorder=3)
        ax.plot(r["mean"], y, "D", color=color, mec="white", mew=1.2, ms=10, zorder=4)
        ax.annotate(r["outcome"], (1, y), (10, 0), xycoords=("axes fraction", "data"), textcoords="offset points", va="center", color=INK, fontsize=9.5,
                    weight="bold" if r["outcome"] == "holds" else "normal")
        ticks.append((y, f"{r['name']}  ({r['h']})"))
    _quiet(ax, "x")
    ax.axvline(0, color=SOFT, lw=1.2, zorder=1.5)
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], color=INK)
    ax.set_ylim(y - 0.7, -0.4)
    ax.set_xlim(-8, 15)
    ax.set_xlabel("Difference in correct answers on new products, points (right of 0: the first one is better)", color=SOFT, fontsize=10)
    _titles(fig, "Two of eleven planned comparisons hold in every check", "Diamond: mean. Line: 95% interval over seeds. Circles below it: single seeds.", 0.02, 0.975)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def draw_new_familiar(data, out):
    """Accuracy per kind of command: familiar products against new ones, for every model size."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.8), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.98, top=0.7, bottom=0.08, wspace=0.12)
    x = range(len(data))
    for i, (ax, tier) in enumerate(zip(axes, TIER_NAMES)):
        for split, color, label, dy in (("val_b", "#00b894", "Familiar products", 9), ("test", LABELS_ONLY, "New products", -18)):
            values = [d[split][i] for d in data.values()]
            ax.plot(x, values, color=color, lw=2, solid_capstyle="round", zorder=2, label=label)
            ax.plot(x, values, "o", color=color, mec="white", mew=1.4, ms=9, zorder=3)
            ax.annotate(f"{values[0]:.0f}", (0, values[0]), (0, dy), textcoords="offset points", ha="center", color=INK, fontsize=9.5)
        _quiet(ax, "y")
        ax.set_xticks(x, list(data))
        ax.set_xlim(-0.35, len(data) - 0.65)
        ax.set_ylim(58, 105)
        ax.set_yticks([60, 70, 80, 90, 100])
        ax.set_title(tier, loc="left", fontsize=10.5, color=INK)
    axes[0].set_ylabel("Correct answers, %", color=SOFT, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.047, 0.855), ncols=2, frameon=False, fontsize=9.5, labelcolor=INK)
    _titles(fig, "Small models fall behind on new products, most of all when names are misspelled",
            "16-bit models trained on labels, mean of 3 seeds. Numbers: the 270M.", 0.055, 0.97)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def draw_speed(data, seconds, out):
    """Accuracy against time per answer on the CPU, for the models that were timed."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(11, 6.2), facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.98, top=0.81, bottom=0.095)
    for model in dict.fromkeys(m for m, _ in seconds):
        files = data[model]
        x, y = [seconds[model, f["format"]] for f in files], [f["mean"] for f in files]
        ax.plot(x, y, color=LABELS_ONLY, lw=1.3, alpha=0.55, zorder=2)
        for f, a, b in zip(files, x, y):
            ax.plot(a, b, SHAPE[f["format"]], color=LABELS_ONLY, ms=10, mec="white", mew=1.2, zorder=3)
    for model, i, text, offset, side in ((TEACHER, 0, "9B", (12, -4), "left"), ("2b-A", 0, "2B", (12, -4), "left"), ("0.8b-A", 0, "0.8B", (12, -4), "left"),
                                         ("270m-A", 0, "270M", (12, -4), "left")):
        ax.annotate(text, (seconds[model, data[model][i]["format"]], data[model][i]["mean"]), offset, textcoords="offset points", ha=side, color=INK, fontsize=10.5)
    _quiet(ax, "y")
    ax.set_xscale("log")
    ax.set_xlim(0.12, 6.2)
    ax.set_ylim(56, 100)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([0.15, 0.3, 0.6, 1.2, 2.4, 4.8], ["0.15", "0.3", "0.6", "1.2", "2.4", "4.8"])
    ax.set_xlabel("Seconds per answer on a server CPU, 8 threads (each step doubles)", color=SOFT, fontsize=10)
    ax.set_ylabel("Correct answers on new products, %", color=SOFT, fontsize=10)
    shapes = [Line2D([], [], color=SOFT, marker=m, ls="", ms=7, label=f) for f, m in SHAPE.items()]
    fig.legend(handles=shapes, loc="upper left", bbox_to_anchor=(0.058, 0.885), ncols=5, frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.4)
    _titles(fig, "Q4_K_M is the fastest format for the three larger models; still smaller files are slower",
            "Models trained on labels. Time: median, seed 42. Accuracy: mean of 3 seeds.", 0.065, 0.975)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(points(), ROOT / "results/size_accuracy.png")
