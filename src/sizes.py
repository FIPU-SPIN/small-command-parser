"""Accuracy against file size. The comparisons were fixed before any quantized model was scored on a test set:
docs/rules.md

python src/sizes.py > results/sizes.md
"""
import json
from functools import lru_cache

import numpy as np

from compare import TEACHER, _row, _table, compare, folder, load_run, verdict
from data import ROOT, TIERS, load_split
from main_runs import EXTRA_SEEDS, SEEDS
from quantize import formats
from stats import holm, seed_interval, welch_interval

MODELS = [TEACHER, "2b-A", "2b-B", "0.8b-A", "0.8b-B", "270m-A"]
PAIRS = [(TEACHER, "2b-A"), ("2b-A", "0.8b-A"), ("0.8b-A", "270m-A")]  # H3: larger model, smaller 16-bit model
LABEL = {TEACHER: "9B", "2b-A": "2B", "0.8b-A": "0.8B", "270m-A": "270M", "2b-B": "2B with teachers", "0.8b-B": "0.8B with teachers"}


def at_same_size(sizes_mb, limit_mb):
    """The largest format whose file is not larger than the limit."""
    fitting = {f: mb for f, mb in sizes_mb.items() if mb <= limit_mb}
    if not fitting:
        raise ValueError(f"no format fits into {limit_mb} MB")
    return max(fitting, key=fitting.get)


def h3_claim(p, per_seed, lo, hi):
    """Significant for seed 42, same sign in all three seeds, and the interval over seeds excludes zero."""
    same_sign = all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)
    return bool(p < 0.05 and same_sign and (lo > 0 or hi < 0))


def outcome(p, per_seed, lo, hi):
    winner = "larger model" if per_seed[0] > 0 else "smaller model"
    if h3_claim(p, per_seed, lo, hi):
        return f"claimed: {winner}"
    if all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed):
        return f"same direction ({winner}), not confirmed"
    return "not confirmed, the sign changes between seeds"


def with_format(model, fmt):
    return model if fmt == "16-bit" else f"{model}-{fmt}"


def report(root=ROOT, main="test", familiar="val_b"):
    rows = {s: load_split(s) for s in {main, familiar}}

    @lru_cache(None)
    def runs(model, split, seeds=SEEDS):
        return [load_run(folder(f"{model}-s{s}", split, root), rows[split]) for s in seeds]

    @lru_cache(None)
    def cmp(a, b, split):
        return compare(a, b, split, root)

    def scores(model, seeds=SEEDS):
        return [100 * float(r.mean()) for r in runs(model, main, seeds)]

    def mb(model):
        return json.loads((folder(f"{model}-s42", main, root) / "run.json").read_text(encoding="utf-8"))["file_mb"]

    files = [(m, f, with_format(m, f)) for m in MODELS for f in ["16-bit", *formats(m)]]
    # Load everything first: a missing format or seed stops the report
    for split in (main, familiar):
        for _, _, model in files:
            runs(model, split)
    size = {model: mb(model) for _, _, model in files}
    signed = lambda values: ", ".join(f"{d:+.2f}" for d in values)
    parts = ["# Small files", "Made by `src/sizes.py`. Rules fixed before these files were scored. Differences in points. "
             "Unless stated otherwise: intervals and p-values for seed 42, by product. MB = 1,000,000 bytes."]
    for split, title in ((main, "New products"), (familiar, "Familiar products")):
        lines = []
        for m, f, model in files:
            r = runs(model, split)
            every = [100 * x.mean() for x in r]
            lines.append([LABEL[m], f, f"{size[model]:.0f}", f"{np.mean(every):.1f} ({min(every):.1f} to {max(every):.1f})",
                          *(f"{100 * np.mean([x[:, i].mean() for x in r]):.1f}" for i in range(4))])
        parts += [f"## {title} (`{split}`), mean of 3 seeds (range)",
                  _table(["Model", "Format", "MB", "All", "Clean", "Misspelled", "Conversational", "Self-correcting"], lines)]

    # H3
    chosen = [(big, at_same_size({f: size[with_format(big, f)] for f in formats(big)}, size[small]), small) for big, small in PAIRS]
    results = [cmp(with_format(big, f), small, main) for big, f, small in chosen]
    lines = []
    for (big, f, small), r, p in zip(chosen, results, holm([r["p"] for r in results])):
        every_seed = SEEDS + EXTRA_SEEDS if small == "0.8b-A" else SEEDS
        diff, lo, hi = welch_interval(scores(with_format(big, f)), scores(small, every_seed))
        lines.append([f"{LABEL[big]}, {f} ({size[with_format(big, f)]:.0f} MB)", f"{LABEL[small]}, 16-bit ({size[small]:.0f} MB)", *_row(r), f"{p:.4f}",
                      signed(r["per_seed"]), f"{diff:+.2f}", f"{lo:+.2f} to {hi:+.2f}", outcome(p, r["per_seed"], lo, hi)])
    parts += [f"## H3: at the same file size, larger model minus smaller model (`{main}`, all tiers)",
              _table(["Larger model", "Smaller model", "Seed 42", "95% by product", "p", "p (Holm over 3)", "Per seed", "Over all seeds", "95% over seeds", "Outcome"], lines)]
    r = cmp(f"{TEACHER}-IQ3_XXS", "2b-A", main)
    parts += [f"Not part of H3, the 9B file is larger: 9B at IQ3_XXS ({size[f'{TEACHER}-IQ3_XXS']:.0f} MB) minus 2B at 16-bit "
              f"({size['2b-A']:.0f} MB): {signed(r['per_seed'])}"]

    # What a format costs, and the distance to the fine-tuned 9B
    for split in (main, familiar):
        loss, far = [], []
        for m, f, model in files:
            if f != "16-bit":
                r = cmp(model, m, split)
                mean, lo, hi = seed_interval(r["per_seed"])
                loss.append([LABEL[m], f, *_row(r), signed(r["per_seed"]), f"{mean:+.2f}", f"{lo:+.2f} to {hi:+.2f}"])
            if model != TEACHER:
                r = cmp(model, TEACHER, split)
                far.append([LABEL[m], f, f"{size[model]:.0f}", *_row(r), signed(r["per_seed"]), verdict(r["diff"], r["lo"])])
        parts += [f"## Cost of each format: quantized minus the same model at 16-bit (`{split}`; reported, decides nothing)",
                  _table(["Model", "Format", "Seed 42", "95% by product", "p (not corrected)", "Per seed", "Mean", "95% over seeds"], loss),
                  f"## Distance to the fine-tuned 9B at 16-bit (`{split}`; reported, decides nothing)",
                  _table(["Model", "Format", "MB", "Seed 42", "95% by product", "p (not corrected)", "Per seed", "Verdict (seed 42)"], far)]

    # Smallest file per tier that does not break
    teacher = runs(TEACHER, main)
    lines = []
    for i, tier in enumerate(["All", *TIERS]):
        pick = (lambda x: x) if i == 0 else (lambda x, i=i: x[:, i - 1])
        gap = {model: 100 * float(np.mean([pick(a).mean() - pick(b).mean() for a, b in zip(runs(model, main), teacher)])) for _, _, model in files}
        fine = [(size[model], LABEL[m], f, gap[model]) for m, f, model in files if gap[model] >= -5]
        mb_, label, f, d = min(fine)
        lines.append([tier, f"{label}, {f}", f"{mb_:.0f}", f"{d:+.2f}"])
    parts += [f"## Smallest file that is at most 5 points below the fine-tuned 9B (`{main}`, mean of 3 seeds)",
              _table(["Tier", "File", "MB", "Difference to the 9B"], lines)]

    lines = []
    for s in ("2b", "0.8b"):
        for f in ["16-bit", *formats(s)]:
            r = cmp(with_format(f"{s}-B", f), with_format(f"{s}-A", f), main)
            lines.append([s, f, *_row(r), signed(r["per_seed"]), f"{np.mean(r['per_seed']):+.2f}"])
    parts += [f"## With teachers minus labels only, in each format (`{main}`; reported, decides nothing)",
              _table(["Student", "Format", "Seed 42", "95% by product", "p (not corrected)", "Per seed", "Mean"], lines),
              "At 16-bit, eight seeds of the 0.8B did not confirm this gain in the new seeds: see `more_seeds.md`."]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    print(report(), end="")
