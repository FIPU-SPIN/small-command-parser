"""Does the 0.8B's gain from the five teachers hold in five new seeds? Rules: docs/rules.md.

python src/more_seeds.py > results/more_seeds.md
"""
import json

import numpy as np

from compare import _table, folder, load_run
from data import ROOT, TIERS, load_split, saved_lines, truth
from main_runs import EXTRA_SEEDS, SEEDS
from sensitivity import verb
from stats import bootstrap_diff, seed_interval


def confirmed(new_diffs):
    """The main question, on the new seeds only: the whole 95% interval over seeds is above zero."""
    return bool(seed_interval(new_diffs)[1] > 0)


def add_as_remove(run, rows):
    """How many add commands were answered with remove."""
    lines = saved_lines(folder(run, "test", ROOT) / "outputs.jsonl")
    count = 0
    for i, line in enumerate(lines):
        x = json.loads(line)
        if x["valid"] and not x["action"] and truth(rows[i // len(TIERS)])["action"] == "add":
            count += json.loads(x["text"]).get("action") == "remove"
    return count


def _interval(diffs):
    mean, lo, hi = seed_interval(diffs)
    return [f"{mean:+.2f}", f"{lo:+.2f} to {hi:+.2f}"]


def report():
    seeds, new = SEEDS + EXTRA_SEEDS, len(SEEDS)
    parts = ["# Five more seeds: 0.8B, labels plus five teachers (B) against labels only (A)",
             "Made by `src/more_seeds.py`. Rules fixed before these runs were trained. Differences in points. Seeds 42 to 44 were seen before."]
    for split, title in (("test", "New products"), ("val_b", "Familiar products")):
        rows = load_split(split)
        a, b = ([100 * load_run(folder(f"0.8b-{t}-s{s}", split, ROOT), rows) for s in seeds] for t in "AB")
        diffs = [float(y.mean() - x.mean()) for x, y in zip(a, b)]
        head, lines = ["Seed", "A", "B", "B minus A"], [[str(s), f"{x.mean():.2f}", f"{y.mean():.2f}", f"{d:+.2f}"] for s, x, y, d in zip(seeds, a, b, diffs)]
        if split == "test":
            head += ["A: add read as remove", "B: add read as remove"]
            for s, line in zip(seeds, lines):
                line += [str(add_as_remove(f"0.8b-{t}-s{s}", rows)) for t in "AB"]
        parts += [f"## {title} (`{split}`)", _table(head, lines)]
        tiers = [("All", diffs)] + [(t, [float(y[:, i].mean() - x[:, i].mean()) for x, y in zip(a, b)]) for i, t in enumerate(TIERS)]
        parts += [_table(["Tier", "Five new seeds", "95% over seeds", "All eight seeds", "95% over seeds"],
                         [[name, *_interval(d[new:]), *_interval(d)] for name, d in tiers])]
        if split == "test":
            parts += [f"**Confirmed by the new seeds: {'yes' if confirmed(diffs[new:]) else 'no'}** (the whole interval of the five new seeds above zero)"]
            groups = {"product": [r["ground_truth_product"].lower() for r in rows], "verb": [verb(r["tier_0_clean"]) for r in rows]}
            for name, g in groups.items():
                _, lo, hi = bootstrap_diff(np.concatenate(b[new:], 1), np.concatenate(a[new:], 1), groups=g)
                parts += [f"Five new seeds, 95% interval by {name}: {lo:+.2f} to {hi:+.2f}"]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    print(report(), end="")
