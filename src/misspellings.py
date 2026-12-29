"""Does better training text help small students with misspelled new products? Rules: docs/rules.md.

python src/misspellings.py --choose     apply the stop rule to the tuning runs, write the winner to configs/frozen_misspellings.json
python src/misspellings.py              write results/misspellings.md
"""
import argparse
import difflib
import json
import re
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from compare import TEACHER, _table, claim, compare, folder, load_run, verdict
from data import ROOT, TIERS, load_split, new_names, saved_lines, truth
from evaluate import judge
from main_runs import EXTRA_SEEDS, SEEDS, WINNER, read_winner
from names import _words
from stats import holm, seed_interval
from typos import KINDS

MISSPELLED = 1  # position of the misspelled tier
STUDENTS = ("2b", "0.8b", "270m")
SPLITS = ("test", "val_b", "test_typos")
KIND_NAMES = {"swapped": "Two letters swapped", "doubled": "Letter doubled", "neighbour": "Neighbouring key", "consonant": "Consonant dropped"}


# --- tuning -----------------------------------------------------------------------------------------------------------------------

def choose(scores):
    """(winner or None, reason). scores: per arm, per seed, right answers in % on the four tiers of the tuning products."""
    mean = {arm: np.mean(np.array(x, float), axis=0) for arm, x in scores.items()}
    others = [i for i in range(len(TIERS)) if i != MISSPELLED]
    winner = "N" if mean["N"][MISSPELLED] > mean["P"][MISSPELLED] else "P"
    gain = mean[winner][MISSPELLED] - mean["A"][MISSPELLED]
    lost = mean["A"][others].mean() - mean[winner][others].mean()
    why = f"{winner} gains {gain:.2f} points on misspelled commands and loses {lost:.2f} on the other tiers"
    return (winner if gain >= 1 - 1e-9 and lost <= 0.5 + 1e-9 else None), why


def tuning_scores(root=ROOT):
    def read(arm, seed):
        run = "tune-0.8b-A-1epoch" if (arm, seed) == ("A", 42) else f"tune-0.8b-{arm}-s{seed}"
        by_tier = json.loads((Path(root) / "results" / run / "summary.json").read_text(encoding="utf-8"))["tune"]["emr_by_tier"]
        return [100 * by_tier[t] for t in TIERS]
    return {arm: [read(arm, seed) for seed in SEEDS] for arm in "APN"}


# --- statistics -------------------------------------------------------------------------------------------------------------------

def outcome(p, per_seed):
    """All three rules: significant for seed 42, same sign in seeds 42 to 44, 95% interval over all seeds without zero."""
    mean, lo, hi = seed_interval(per_seed)
    if claim(p, per_seed[:3]) and lo * hi > 0:
        return "claimed"
    same = all(d * mean > 0 for d in per_seed[:3])
    return "same direction, not confirmed" if same else "no clear difference"


def claims(winner):
    return [("0.8b-N", "0.8b-A"), ("0.8b-N", "0.8b-P"), (f"2b-{winner}", "2b-A"), (f"270m-{winner}", "270m-A")]


def seeds_of(name):
    model, arm = name.split("-")[:2]
    if name == TEACHER or model == "9b":
        return SEEDS
    return SEEDS + EXTRA_SEEDS if model == "0.8b" else SEEDS + (45, 46)


def model_names(winner):
    """Every model of the report, 9B first."""
    return [TEACHER, f"9b-{winner}", "2b-A", f"2b-{winner}", "0.8b-A", "0.8b-B", "0.8b-P", "0.8b-N", "270m-A", f"270m-{winner}"]


def needed(winner):
    """All (run, split) that must be scored before the report."""
    return [(f"{name}-s{seed}", split) for name in model_names(winner) for seed in seeds_of(name) for split in SPLITS]


class Runs:
    """Right or wrong for every run and split, read once."""

    def __init__(self, root):
        self.root, self.rows = root, {s: load_split(s) for s in SPLITS}
        self.read = lru_cache(maxsize=None)(self._read)

    def _read(self, name, split, seed):
        return 100.0 * load_run(folder(f"{name}-s{seed}", split, self.root), self.rows[split])

    def scores(self, name, split, tier=None, keep=None, seeds=None):
        """One score per seed: all tiers, or one tier; all commands, or those in keep."""
        picked = [self.read(name, split, s) for s in seeds or seeds_of(name)]
        return [float((x if keep is None else x[keep])[:, slice(None) if tier is None else tier].mean()) for x in picked]

    def diffs(self, a, b, split, tier=None, keep=None):
        """a minus b, paired by the seeds both have."""
        seeds = [s for s in seeds_of(a) if s in seeds_of(b)]
        return [x - y for x, y in zip(self.scores(a, split, tier, keep, seeds), self.scores(b, split, tier, keep, seeds))]


def _interval(diffs):
    mean, lo, hi = seed_interval(diffs)
    return [f"{mean:+.2f}", f"{lo:+.2f} to {hi:+.2f}", str(len(diffs))]


# --- list lookup ------------------------------------------------------------------------------------------------------------------

def best_match(command, names):
    """(name on the list that fits the words of the command best, how well from 0 to 1). The longest one if it is there letter by letter."""
    words = re.sub(r"[^\w\s-]", " ", command.lower()).split()
    text = f" {' '.join(words)} "
    exact = [n for n in names if f" {n} " in text]
    if exact:
        return max(exact, key=len), 1.0
    best = (0.0, 0, "")
    for name in names:
        size = len(name.split())
        for i in range(len(words) - size + 1):
            matcher = difflib.SequenceMatcher(None, " ".join(words[i:i + size]), name, autojunk=False)
            if matcher.real_quick_ratio() >= best[0] and matcher.quick_ratio() >= best[0]:
                best = max(best, (matcher.ratio(), len(name), name))
    return best[2], best[0]


def look_up(command, names):
    return best_match(command, names)[0]


def _with_product(text, product):
    try:
        return json.dumps({**json.loads(text), "product": product})
    except (ValueError, TypeError):
        return text  # not JSON: stays wrong


def lookup_scores(runs, names, split, products, seeds=SEEDS):
    """Per model and tier: right answers in % after the product is replaced by the looked-up name, mean over seeds."""
    rows = runs.rows[split]
    with Pool(8) as pool:
        found = pool.map(partial(look_up, names=sorted(products)), [r[t] for r in rows for t in TIERS], chunksize=64)
    out = {}
    for name in names:
        right = []
        for seed in seeds:
            lines = saved_lines(folder(f"{name}-s{seed}", split, runs.root) / "outputs.jsonl")
            right.append([judge(rows[i // 4], TIERS[i % 4], _with_product(json.loads(line)["text"], found[i]))["correct"] for i, line in enumerate(lines)])
        out[name] = 100 * np.array(right, float).reshape(len(seeds), -1, 4).mean(axis=(0, 1))
    return out


# --- report -----------------------------------------------------------------------------------------------------------------------

def shares_a_word(rows, names):
    """Which commands have a product that shares a word with one of the new names."""
    known = {w for n in names for w in _words(n)}
    return np.array([bool(set(_words(r["ground_truth_product"])) & known) for r in rows])


def report(winner, root=ROOT):
    runs, w = Runs(root), winner
    for run, split in needed(w):  # a missing run stops the report before anything is written
        load_run(folder(run, split, root), runs.rows[split])
    parts = ["# Misspelled names of new products",
             "Made by `src/misspellings.py`. Rules fixed before any of these runs was trained (`docs/rules.md`). "
             f"A: training text as in the dataset. P: more damaged names. N: also new names. Winner on the tuning products: **{w}**. "
             "Differences in points."]

    pairs = claims(w)
    tests = [compare(a, b, "test", root)["tiers"][TIERS[MISSPELLED]] for a, b in pairs]
    lines = []
    for (a, b), r, p in zip(pairs, tests, holm([r["p"] for r in tests])):
        d = runs.diffs(a, b, "test", MISSPELLED)
        lines.append([f"{a} minus {b}", *_interval(d), ", ".join(f"{x:+.1f}" for x in d), f"{r['diff']:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f})",
                      f"{p:.4f}", outcome(p, d)])
    parts += ["## The four claims: misspelled commands of `test` (new products)",
              _table(["Comparison", "Mean over seeds", "95% over seeds", "Seeds", "Per seed", "Seed 42 (95% by product)", "p (Holm)", "Result"], lines)]

    lines = [[n, str(len(seeds_of(n))), *(f"{np.mean(runs.scores(n, 'test', i)):.1f}" for i in range(4)), f"{np.mean(runs.scores(n, 'test')):.1f}",
              f"{np.mean(runs.scores(n, 'val_b', MISSPELLED)):.1f}", f"{np.mean(runs.scores(n, 'val_b')):.1f}",
              f"{np.mean(runs.scores(n, 'test_typos')):.1f}"] for n in model_names(w)]
    parts += ["## Right answers in %, mean over seeds",
              _table(["Model", "Seeds", "Clean", "**Misspelled**", "Conversational", "Self-correcting", "All tiers", "Familiar products, misspelled",
                      "Familiar products, all", "Other typos, new products"], lines)]

    lines = []
    for a, b in [*pairs, ("0.8b-P", "0.8b-A"), (f"9b-{w}", TEACHER)]:
        for i, kind in [(None, "All four kinds"), *((i, KIND_NAMES[k]) for i, k in enumerate(KINDS))]:
            lines.append([f"{a} minus {b}", kind, *_interval(runs.diffs(a, b, "test_typos", i))])
    parts += ["## Other typos (`test_typos`), reported only", "Kinds of mistakes that occur in no training text.",
              _table(["Comparison", "Typo", "Mean", "95% over seeds", "Seeds"], lines)]

    lines = []
    for s in STUDENTS:
        for arm in ("A", w):
            for other, name in ((TEACHER, "9B, arm A"), (f"9b-{w}", f"9B, arm {w}")):
                lines.append([f"{s}-{arm}", name, *_interval(runs.diffs(f"{s}-{arm}", other, "test", MISSPELLED)), *_interval(runs.diffs(f"{s}-{arm}", other, "test"))[:2]])
    parts += ["## Against the fine-tuned 9B (`test`), reported only",
              _table(["Student", "Minus", "Misspelled", "95% over seeds", "Seeds", "All tiers", "95% over seeds"], lines)]

    parts += ["## Practice and teachers (misspelled commands of `test`), reported only", "Teachers: `0.8b-B` learned from labels and five teachers.",
              _table(["Comparison", "Mean", "95% over seeds", "Seeds"],
                     [[f"{a} minus {b}", *_interval(runs.diffs(a, b, "test", MISSPELLED))]
                      for a, b in [("0.8b-P", "0.8b-A"), ("0.8b-P", "0.8b-B"), ("0.8b-N", "0.8b-B"), (f"9b-{w}", TEACHER)]])]

    lines = []
    for a, b in pairs:
        tiers = compare(a, b, "test", root)["tiers"]
        for i, t in enumerate(TIERS):
            if i != MISSPELLED:
                lines.append([f"{a} minus {b}", t, *_interval(runs.diffs(a, b, "test", i)), verdict(tiers[t]["diff"], tiers[t]["lo"])])
    parts += ["## Does it cost anything on the other tiers? (`test`)",
              _table(["Comparison", "Tier", "Mean", "95% over seeds", "Seeds", "Verdict (seed 42)"], lines)]

    parts += ["## Familiar products (`val_b`), misspelled commands",
              _table(["Comparison", "Mean", "95% over seeds", "Seeds"], [[f"{a} minus {b}", *_interval(runs.diffs(a, b, "val_b", MISSPELLED))] for a, b in pairs])]

    share = shares_a_word(runs.rows["test"], new_names())
    lines = []
    for a, b in pairs:
        for keep, title in ((share, "yes"), (~share, "no")):
            if keep.any():
                lines.append([f"{a} minus {b}", title, str(int(keep.sum())), *_interval(runs.diffs(a, b, "test", MISSPELLED, keep))])
    parts += ["## Test products that share a word with a new name, and products that do not (misspelled commands)",
              _table(["Comparison", "Shares a word", "Commands", "Mean", "95% over seeds", "Seeds"], lines)]

    products = {truth(r)["product"].lower() for s in ("train", "test") for r in load_split(s)}
    lines, names = [], [TEACHER, "2b-A", f"2b-{w}", "0.8b-A", "0.8b-N", "270m-A", f"270m-{w}"]
    for split, title in (("test", "`test`"), ("test_typos", "other typos")):
        found = lookup_scores(runs, names, split, products)
        for n in names:
            plain = [np.mean(runs.scores(n, split, i, seeds=SEEDS)) for i in range(4)]
            lines.append([title, n, *(f"{x:.1f} to {y:.1f}" for x, y in zip(plain, found[n]))])
    parts += ["## List lookup, reference only",
              f"Seeds 42 to 44, right answers in % without and with the lookup. The product is replaced by the name that best fits the command, from a list of "
              f"{len(products)} products that includes every test product. No other model here gets this information.",
              _table(["Test", "Model", "Clean / swapped", "Misspelled / doubled", "Conversational / neighbour", "Self-correcting / consonant"], lines)]
    return "\n\n".join(parts) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--choose", action="store_true")
    if p.parse_args().choose:
        if (ROOT / WINNER).exists():
            raise SystemExit(f"{WINNER} already exists")
        scores = tuning_scores()
        winner, why = choose(scores)
        (ROOT / WINNER).write_text(json.dumps({"winner": winner, "why": why, "tuning_scores": scores}, indent=1))
        print("winner:", winner, "|", why)
        return
    out = ROOT / "results/misspellings.md"
    out.write_text(report(read_winner()), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
