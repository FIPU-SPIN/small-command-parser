"""The lenient score: a misspelled product name copied from the command counts as right. Saved answers only.
Rules: docs/rules.md

python src/copied.py      writes results/copied.md
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from compare import MAIN_CLAIMS, TEACHER, UNTRAINED, _table, folder
from data import ROOT, TIERS, load_split, saved_lines, truth
from main_runs import SEEDS, STUDENTS, TARGETS, run_names
from scoring import extract_json, normalize_text
from sizes import PAIRS
from stats import bootstrap_diff
from summary import H3_FORMAT

MISSPELLED = 1


def accepted(row, tier, text):
    """Is this a wrong answer whose only mistake is a misspelling copied from the command?"""
    gold = truth(row)
    try:
        answer = extract_json(text)
    except ValueError:
        return False
    name, command, right = (normalize_text(x) for x in (answer["product"], row[tier], gold["product"]))
    return (tier == TIERS[MISSPELLED] and name in command and right not in command and len(name.split()) == len(right.split())
            and normalize_text(answer["action"]) == normalize_text(gold["action"]) and answer["quantity"] == gold["quantity"])


def both(path, rows):
    """(strict score, lenient score) as [commands, tiers]"""
    lines = [json.loads(x) for x in saved_lines(Path(path) / "outputs.jsonl")]
    if [(x["id"], x["tier"]) for x in lines] != [(r["id"], t) for r in rows for t in TIERS]:
        raise ValueError(f"{Path(path).name} was not made on the same commands")
    strict = np.array([x["correct"] for x in lines], bool)
    extra = np.array([not x["correct"] and accepted(rows[i // 4], x["tier"], x["text"]) for i, x in enumerate(lines)])
    return strict.reshape(-1, 4), (strict | extra).reshape(-1, 4)


def comparisons():
    """(group, a, b)"""
    planned = [(h, a, b) for h, a, b in MAIN_CLAIMS] + [("H3", f"{big}-{H3_FORMAT[big]}", small) for big, small in PAIRS]
    return (planned + [("No labels: 9B's answers minus labels", f"{s}-C", f"{s}-A") for s in STUDENTS]
            + [("Student minus the fine-tuned 9B", f"{s}-A", TEACHER) for s in STUDENTS]
            + [("Student minus the 9B only prompted", f"{s}-A", "Qwen3.5-9B") for s in STUDENTS])


def report(root=ROOT):
    rows = {s: load_split(s) for s in ("test", "val_b")}

    @lru_cache(None)
    def runs(name, split):
        """Per seed (strict, lenient). A prompted model has one run, used for every seed."""
        if name in UNTRAINED:
            return [both(Path(root) / f"results/baseline-{name}-few_shot-{split}", rows[split])] * len(SEEDS)
        return [both(folder(f"{name}-s{s}", split, root), rows[split]) for s in SEEDS]

    out = ["# Lenient score: copied misspellings count as right", "Made by `src/copied.py` from saved answers. Rules: `docs/rules.md`. "
           "Strict: a product name must be spelled correctly. Lenient: on misspelled commands a damaged name copied whole from the command also counts, if action and "
           "quantity are right. Mean of seeds 42 to 44, one run for models that were only prompted. **Made after the strict scores were seen; decides no hypothesis.**"]
    names = [TEACHER] + [f"{s}-{t}" for s in STUDENTS for t in TARGETS if f"{s}-{t}-s42" in run_names()] + UNTRAINED
    for split, title in (("test", "New products"), ("val_b", "Familiar products")):
        lines = []
        for name in names:
            a, b = (np.mean([100 * r[k].mean(axis=0) for r in runs(name, split)], axis=0) for k in (0, 1))
            wrong = 100 - a[MISSPELLED]
            share = f"{100 * (b[MISSPELLED] - a[MISSPELLED]) / wrong:.0f}" if wrong else "-"
            lines.append([name + (", only prompted" if name in UNTRAINED else ""), f"{a.mean():.1f}", f"{b.mean():.1f}", f"{a[MISSPELLED]:.1f}", f"{b[MISSPELLED]:.1f}", share])
        out += [f"## {title} (`{split}`), right answers in %", _table(["Model", "All, strict", "All, lenient", "Misspelled, strict", "Misspelled, lenient",
                                                                       "Misspelled errors that are only a copy, %"], lines)]
    for split, title in (("test", "New products"), ("val_b", "Familiar products")):
        products, lines = [r["ground_truth_product"].lower() for r in rows[split]], []
        for group, a, b in comparisons():
            cells = []
            for k in (0, 1):
                pairs = [(x[k], y[k]) for x, y in zip(runs(a, split), runs(b, split))]
                diffs = [100 * float(x.mean() - y.mean()) for x, y in pairs]
                _, lo, hi = (100 * v for v in bootstrap_diff(*pairs[0], groups=products))
                cells += [f"{np.mean(diffs):+.2f}", ", ".join(f"{d:+.2f}" for d in diffs), f"{lo:+.2f} to {hi:+.2f}"]
            lines.append([group, f"{a} minus {b}", *cells])
        out += [f"## Comparisons on {title.lower()} (`{split}`), all four kinds of command, points",
                _table(["", "Comparison", "Strict", "Per seed", "95% by product, seed 42", "Lenient", "Per seed", "95% by product, seed 42"], lines)]
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "results/copied.md").write_text(report(), encoding="utf-8")
