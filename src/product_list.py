"""What does a list of the shop's products add? Saved answers only. Rules fixed before scoring: docs/rules.md

python src/product_list.py      writes results/product_list.md
"""
import json
import random
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from compare import TEACHER, _table, folder
from data import ROOT, TIERS, load_split, new_names, saved_lines, truth
from main_runs import EXTRA_SEEDS, SEEDS
from misspellings import KIND_NAMES, MISSPELLED, look_up, outcome
from names import _same
from quantize import formats
from scoring import normalize_text
from sizes import LABEL, MODELS, with_format
from stats import bootstrap_diff, holm, permutation_p, seed_interval
from typos import KINDS

STUDENTS = ("2b-A", "0.8b-A", "270m-A")
LIMIT = -5  # points below the 9B, as in src/sizes.py
TITLES = ("Clean", "Misspelled", "Conversational", "Self-correcting")


# --- lists ------------------------------------------------------------------------------------------------------------------------

def _harder(products, count=1000):
    """Made-up names: the last word of one product after the other words of another one."""
    first = sorted({n.rsplit(" ", 1)[0] for n in products if " " in n})
    names = [f"{a} {b}" for a in first for b in sorted({n.split()[-1] for n in products}) if b not in a.split()]
    random.Random(42).shuffle(names)
    out = []
    for name in names:
        if len(out) == count:
            return out
        if not any(_same(name, p) for p in products):
            out.append(name)
    raise RuntimeError(f"only {len(out)} made-up names, {count} are needed")


@lru_cache(None)
def lists():
    main = sorted({truth(r)["product"].lower() for s in ("train", "test") for r in load_split(s)})
    return {"Dataset": main, "Longer": sorted({*main, *new_names()}), "Harder": sorted({*main, *_harder(main)})}


# --- scores -----------------------------------------------------------------------------------------------------------------------

def product_found(rows, names):
    """Is the looked-up product the right one? [commands, tiers]"""
    commands = [r[t] for r in rows for t in TIERS]
    if len(commands) < 100:
        found = [look_up(c, names) for c in commands]
    else:
        with Pool(8) as pool:
            found = pool.map(partial(look_up, names=names), commands, chunksize=64)
    gold = [normalize_text(truth(r)["product"]) for r in rows for _ in TIERS]
    return np.array([normalize_text(f) == g for f, g in zip(found, gold)]).reshape(-1, len(TIERS))


def read_parts(path, rows):
    """valid, action, product, quantity of the saved answers as [commands, tiers]. They must be for exactly these commands."""
    lines = [json.loads(x) for x in saved_lines(Path(path) / "outputs.jsonl")]
    if [(x["id"], x["tier"]) for x in lines] != [(r["id"], t) for r in rows for t in TIERS]:
        raise ValueError(f"{Path(path).name} was not made on the same commands")
    parts = {k: np.array([x[k] for x in lines], bool).reshape(-1, len(TIERS)) for k in ("valid", "action", "product", "quantity")}
    if not np.array_equal(right(parts).ravel(), [bool(x["correct"]) for x in lines]):
        raise ValueError(f"{Path(path).name}: correct is not action, product and quantity together")
    return parts


def right(parts, found=None):
    """Right answers of the model alone, or with the product from the list."""
    return parts["valid"] & parts["action"] & parts["quantity"] & (parts["product"] if found is None else found)


def smallest(size, gap):
    """The smallest file at most 5 points below the 9B, or None."""
    fine = [m for m in size if gap[m] >= LIMIT]
    return min(fine, key=size.get) if fine else None


# --- report -----------------------------------------------------------------------------------------------------------------------

def _with_mean(tiers):
    return [f"{100 * x:.1f}" for x in (tiers.mean(), *tiers)]


def report(root=ROOT):
    rows = {s: load_split(s) for s in ("test", "val_b")}
    found = {(s, k): product_found(rows[s], names) for s in rows for k, names in lists().items()}
    files = {with_format(m, f): (LABEL[m], f) for m in MODELS for f in ["16-bit", *formats(m)]}

    @lru_cache(None)
    def parts(model, split, seed):
        return read_parts(folder(f"{model}-s{seed}", split, root), rows[split])

    def answers(model, split, seed, which=None):
        return right(parts(model, split, seed), None if which is None else found[split, which])

    def score(model, split, which=None):
        """Right answers in %, mean of 3 seeds: all, then the four tiers."""
        x = 100 * np.mean([answers(model, split, s, which).mean(axis=0) for s in SEEDS], axis=0)
        return np.array([x.mean(), *x])

    size = {m: json.loads((folder(f"{m}-s42", "test", root) / "run.json").read_text(encoding="utf-8"))["file_mb"] for m in files}
    out = ["# A list of the shop's products", "Made by `src/product_list.py` from saved answers. Rules fixed before scoring "
           "(`docs/rules.md`). The model gives action and quantity, the list gives the product. Right answers in %, differences "
           "in points, mean of seeds 42 to 44 unless stated otherwise."]

    # The three claims
    products = [r["ground_truth_product"].lower() for r in rows["test"]]
    tests, per_seed = [], []
    for m in STUDENTS:
        pairs = [[answers(m, "test", s, which)[:, [MISSPELLED]] for which in ("Dataset", None)] for s in SEEDS + (EXTRA_SEEDS if m == "0.8b-A" else ())]
        tests.append((*(100 * x for x in bootstrap_diff(*pairs[0], groups=products)), permutation_p(*pairs[0], products)))
        per_seed.append([100 * float(a.mean() - b.mean()) for a, b in pairs])
    lines = []
    for m, t, p, d in zip(STUDENTS, tests, holm([t[3] for t in tests]), per_seed):
        mean, lo, hi = seed_interval(d)
        lines.append([LABEL[m], f"{mean:+.2f}", f"{lo:+.2f} to {hi:+.2f}", ", ".join(f"{x:+.1f}" for x in d), f"{t[0]:+.2f} ({t[1]:+.2f} to {t[2]:+.2f})",
                      f"{p:.4f}", outcome(p, d)])
    out += ["## The three claims: with the list minus without, misspelled commands of new products",
            _table(["Model", "Mean over all seeds", "95% over seeds", "Per seed", "Seed 42 (95% by product)", "p (Holm)", "Result"], lines)]

    # Smallest file
    for title, yard in (("the fine-tuned 16-bit 9B without a list", lambda k: None), ("the fine-tuned 16-bit 9B with the same list", lambda k: k)):
        lines = []
        for k in (None, *lists()):
            gaps = {m: score(m, "test", k) - score(TEACHER, "test", yard(k)) for m in files}
            for i, tier in enumerate(("All", *TITLES)):
                best = smallest(size, {m: g[i] for m, g in gaps.items()})
                lines.append([k or "none", tier, *([", ".join(files[best]), f"{size[best]:.0f}", f"{gaps[best][i]:+.2f}"] if best else ["no file", "", ""])])
        out += [f"## Smallest file at most 5 points below {title} (`test`)", _table(["List", "Commands", "File", "MB", "Difference to the 9B"], lines)]

    # The list alone
    lines = [[f"{k} ({len(names)})", {"test": "new", "val_b": "familiar"}[s], *(f"{100 * x:.1f}" for x in (found[s, k].mean(), *found[s, k].mean(axis=0)))]
             for s in rows for k, names in lists().items()]
    out += ["## How often the list finds the right product (no model)", _table(["List (names)", "Products", "All", *TITLES], lines)]

    # What is still wrong
    lines = []
    for m in MODELS:
        p = [parts(m, "test", s) for s in SEEDS]
        wrong = lambda key: f"{100 * np.mean([1 - x[key].mean() for x in p]):.2f}"
        lines.append([LABEL[m], wrong("valid"), wrong("action"), wrong("quantity"), wrong("product"), f"{100 - 100 * found['test', 'Dataset'].mean():.2f}"])
    out += ["## What is wrong, in % of all answers (`test`, 16-bit)", "Action, quantity and product come from the model alone; the last column is the list's product. "
            "An answer can have more than one mistake.", _table(["Model", "No valid JSON", "Action", "Quantity", "Product", "Product, from the list"], lines)]

    # Everything
    for s, title in (("test", "New products"), ("val_b", "Familiar products")):
        lines = []
        for m, (label, f) in files.items():
            alone, listed = score(m, s), {k: score(m, s, k) for k in lists()}
            lines.append([label, f, f"{size[m]:.0f}", *(f"{a:.1f} to {b:.1f}" for a, b in zip(alone, listed["Dataset"])), *(f"{listed[k][0]:.1f}" for k in ("Longer", "Harder"))])
        out += [f"## {title} (`{s}`): without a list to with the dataset list",
                _table(["Model", "Format", "MB", "All", *TITLES, "All, longer list", "All, harder list"], lines)]
    # Added after the scores above were seen; tuning data, so no test set is used up
    typos = load_split("tune_typos")
    alone = [read_parts(folder(f"tune-0.8b-A-{s}", "tune_typos", root), typos) for s in ("1epoch", "s43", "s44")]
    lines = [["none", *_with_mean(np.mean([right(p).mean(axis=0) for p in alone], axis=0))]]
    for k, names in lists().items():
        ok = product_found(typos, names)
        lines.append([k, *_with_mean(np.mean([right(p, ok).mean(axis=0) for p in alone], axis=0))])
    out += ["## Added afterwards: other kinds of typos (25 tuning products, 0.8B, every name has one typo)",
            _table(["List", "All", *(KIND_NAMES[k] for k in KINDS)], lines)]
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "results/product_list.md").write_text(report(), encoding="utf-8")
