"""The four figures of the paper, from the saved answers.

python src/paper_figures.py   ->   results/paper/*.png
"""
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare import TEACHER as NINE
from data import ROOT
from paper_tables import EIGHT, LENIENT, STRICT, emr, file_mb, prompted, with_list
from summary import seconds

OUT = ROOT / "results/paper"
BLUE, ORANGE, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
FORMATS = ("16-bit", "Q8_0", "Q4_K_M", "IQ3_XXS", "IQ2_M")
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 15, "axes.labelsize": 16, "legend.fontsize": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "axes.edgecolor": "#555555"})


def bars(ax, groups, series, low, label_y, size=14):
    """series: (name, colour, text colour, one list of values per group). Whiskers: lowest and highest seed."""
    width = 0.8 / len(series)
    for k, (name, colour, ink, values) in enumerate(series):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * width
        mean = np.array([np.mean(v) for v in values])
        ax.bar(x, mean - low, width * 0.94, bottom=low, color=colour, label=name)
        for xi, m, v in zip(x, mean, values):
            if len(v) > 1:
                ax.errorbar(xi, m, [[m - min(v)], [max(v) - m]], color="#222222", capsize=4, lw=1.4)
            ax.text(xi, label_y, f"{m:.1f}", ha="center", va="center", color=ink, fontsize=size)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(low, 101)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#dddddd", lw=0.8)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=800, facecolor="white")
    plt.close(fig)


def model_size():
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    groups = ["Qwen3.5 9B\nfine-tuned", "Qwen3.5 2B\nfine-tuned", "Qwen3.5 0.8B\nfine-tuned", "Gemma 3 270M\nfine-tuned", "Qwen3.5 9B\nprompted"]
    values = lambda split: [emr(m, split) for m in (NINE, "2b-A", "0.8b-A", "270m-A")] + [[prompted("Qwen3.5-9B", split)]]
    bars(ax, groups, [("Familiar products", BLUE, "white", values("val_b")), ("Main test", ORANGE, "black", values("test"))], 70, 72.5, 16)
    ax.set_ylabel("EMR (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    save(fig, "model_size")


def teachers():
    fig, axes = plt.subplot_mosaic([["a"], ["b"], ["c"]], figsize=(10, 12.5), layout="constrained")
    ax, seeds = axes["a"], EIGHT
    a, b, x = emr("0.8b-A", seeds=seeds), emr("0.8b-B", seeds=seeds), np.arange(8)
    ax.vlines(x, np.minimum(a, b), np.maximum(a, b), color="#aaaaaa", lw=2.5, zorder=1)
    ax.scatter(x, a, s=130, color=BLUE, label="Labels only", zorder=2)
    ax.scatter(x, b, s=130, color=ORANGE, marker="D", label="Labels and teacher probabilities", zorder=2)
    ax.axvline(2.5, color="#555555", lw=1.2, ls="--")
    for at, text in ((1, "First three seeds"), (5, "Five later seeds")):
        ax.text(at, 94.75, text, ha="center", va="center")
    ax.set(xticks=x, xticklabels=seeds, xlabel="Seed", ylabel="EMR (%)", ylim=(88, 95.2), xlim=(-0.5, 7.5))
    ax.grid(axis="y", color="#dddddd", lw=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    for key, kind, title in (("b", STRICT, "EMR (%)"), ("c", LENIENT, "Lenient EMR (%)")):
        data = [(name, colour, ink, [emr(f"{m}-{t}", kind=kind) for m in ("2b", "0.8b", "270m")]) for name, colour, ink, t in
                (("Labels", BLUE, "white", "A"), ("Answers of Qwen3.5 9B", GREEN, "black", "C"), ("Answers of Qwen4 35B", VIOLET, "white", "D"))]
        bars(axes[key], ["Qwen3.5 2B", "Qwen3.5 0.8B", "Gemma 3 270M"], data, 70, 72, 16)
        axes[key].set_ylabel(title)
    handles, names = axes["b"].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
    for key in "abc":
        axes[key].text(0, 1.02, f"({key})", transform=axes[key].transAxes, ha="right", va="bottom")
    save(fig, "teachers")


def file_size():
    speed = {k: (file_mb(*k), s) for k, s in seconds().items()}
    fig, axes = plt.subplots(2, 1, figsize=(10, 11), layout="constrained")
    limit = emr(NINE).mean() - 5
    # model, name, colour, where the name stands in (a) and in (b)
    look = ((NINE, "Qwen3.5 9B", BLUE, (9000, 98.6), (3.6, 98.6)), ("2b-A", "Qwen3.5 2B", ORANGE, (1500, 96.7), (0.85, 96.7)),
            ("0.8b-A", "Qwen3.5 0.8B", GREEN, (1250, 87), (0.52, 87)), ("270m-A", "Gemma 3 270M", VIOLET, (470, 78), (0.215, 78)))
    shapes = dict(zip(FORMATS, "oDs^v"))
    for k, ax in enumerate(axes):
        for model, name, colour, *place in look:
            forms = [f for f in FORMATS if (model, f) in speed]
            x, y = [speed[model, f][k] for f in forms], [emr(model, form=f).mean() for f in forms]
            ax.plot(x, y, color=colour, lw=2, zorder=1)
            for xi, yi, f in zip(x, y, forms):
                ax.scatter(xi, yi, s=130, color=colour, marker=shapes[f], edgecolor="white", linewidth=1, zorder=2)
            ax.text(*place[k], name, ha="center", va="center")
        ax.axhline(limit, color="#555555", lw=1.3, ls="--")
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set(ylabel="EMR (%)", ylim=(55, 101))
        ax.grid(color="#e2e2e2", lw=0.8)
        ax.text(0, 1.02, f"({'ab'[k]})", transform=ax.transAxes, ha="right", va="bottom")
    ticks = (250, 500, 1000, 2000, 4000, 8000, 16000)
    axes[0].set_xticks(ticks, [f"{t:,}" for t in ticks])
    axes[0].set(xlabel="File size (MB, logarithmic scale)", xlim=(190, 25000))
    ticks = (0.125, 0.25, 0.5, 1, 2, 4)
    axes[1].set_xticks(ticks, [str(t) for t in ticks])
    axes[1].set(xlabel="Time per answer (s, logarithmic scale)", xlim=(0.11, 6))
    marks = [plt.Line2D([], [], ls="", marker=shapes[f], ms=11, color="#555555", label=f) for f in FORMATS]
    axes[0].legend(handles=marks, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=5, frameon=False, handletextpad=0.2)
    save(fig, "file_size")


def product_list():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, pick, key in zip(axes, (np.mean, lambda kinds: kinds[1]), "ab"):
        values = lambda which: [[pick(seed) for seed in with_list(m)[which]] for m in (NINE, "2b-A", "0.8b-A", "270m-A")]
        bars(ax, ["Qwen3.5\n9B", "Qwen3.5\n2B", "Qwen3.5\n0.8B", "Gemma 3\n270M"],
             [("Model alone", BLUE, "white", values(0)), ("Model with product list", ORANGE, "black", values(1))], 55, 57.5, 15)
        ax.set_ylabel("EMR (%)")
        ax.text(0, 1.02, f"({key})", transform=ax.transAxes, ha="right", va="bottom")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=2, frameon=False)
    save(fig, "product_list")


FIGURES = {"model_size": model_size, "teachers": teachers, "file_size": file_size, "product_list": product_list}


def draw(name):
    FIGURES[name]()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with Pool(3) as pool:
        waiting = pool.map_async(draw, ["model_size", "teachers", "file_size"])
        draw("product_list")  # searches the list with processes of its own, which a pool does not allow
        waiting.get()
