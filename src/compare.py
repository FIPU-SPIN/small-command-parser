"""The main comparisons. They were fixed before any test score existed (docs/rules.md).

python src/compare.py > results/main.md
"""
import json
from pathlib import Path

import numpy as np

from data import ROOT, TIERS, load_split, saved_lines
from main_runs import SEEDS, STUDENTS, TARGETS, run_names
from stats import bootstrap_diff, holm, mcnemar_exact, permutation_p

TEACHER = "teacher-9b-lora-lr2e-5"
UNTRAINED = ["Qwen4-35B-A3B-Q4_K_M", "Qwen3.5-9B", "Qwen3.5-2B", "Qwen3.5-0.8B", "gemma-3-270m-it"]
MAIN_CLAIMS = ([("H1", f"{s}-B", f"{s}-A") for s in STUDENTS if s != "270m"]
               + [("H4", f"{s}-A", f"{s}-lora") for s in STUDENTS] + [("H5", f"{s}-D", f"{s}-C") for s in STUDENTS])


def load_run(folder, rows):
    """Right or wrong as [commands, tiers]. The answers must be for exactly these commands, in this order."""
    try:
        lines = [json.loads(line) for line in saved_lines(Path(folder) / "outputs.jsonl")]
    except FileNotFoundError:
        raise FileNotFoundError(f"{Path(folder).name} has no answers") from None
    if [(x["id"], x["tier"]) for x in lines] != [(r["id"], t) for r in rows for t in TIERS]:
        raise ValueError(f"{Path(folder).name} was not made on the same commands")
    return np.array([x["correct"] for x in lines], bool).reshape(-1, len(TIERS))


def folder(run, split, root):
    return Path(root) / "results" / f"check-{run}-{split}"


def compare(name_a, name_b, split, root=ROOT):
    """a - b in points. Intervals and p-values are for seed 42 and treat each product as one unit."""
    rows = load_split(split)
    products = [r["ground_truth_product"].lower() for r in rows]
    pairs = [[load_run(folder(f"{name}-s{seed}", split, root), rows) for name in (name_a, name_b)] for seed in SEEDS]

    def test(a, b):
        diff, lo, hi = (100 * x for x in bootstrap_diff(a, b, groups=products))
        return {"diff": diff, "lo": lo, "hi": hi, "p": permutation_p(a, b, products)}
    a, b = pairs[0]
    return {**test(a, b), "per_seed": [100 * float(x.mean() - y.mean()) for x, y in pairs],
            "tiers": {t: {**test(a[:, [i]], b[:, [i]]), "mcnemar": mcnemar_exact(a[:, i], b[:, i])} for i, t in enumerate(TIERS)}}


def claim(p, per_seed):
    """A difference is claimed if it is significant for seed 42 and points the same way in all three seeds."""
    return bool(p < 0.05 and (all(d > 0 for d in per_seed) or all(d < 0 for d in per_seed)))


def verdict(diff, lo):
    return "matches" if lo > -2 else "breaks" if diff < -5 else "between"


def _table(head, lines):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(x) + " |" for x in lines])


def _accuracy(name, folders, rows):
    runs = [load_run(f, rows) for f in folders]
    metrics = [json.loads((f / "metrics.json").read_text(encoding="utf-8")) for f in folders]
    size = json.loads((folders[0] / "run.json").read_text(encoding="utf-8"))["file_mb"]
    every = [100 * r.mean() for r in runs]
    spread = f" ({min(every):.1f} to {max(every):.1f})" if len(runs) > 1 else ""

    def mean(key):
        values = [m[key] for m in metrics if m[key] is not None]
        return f"{100 * np.mean(values):.1f}" if values else "-"
    return [name, f"{size:.0f}", f"{np.mean(every):.1f}{spread}", *(f"{100 * np.mean([r[:, i].mean() for r in runs]):.1f}" for i in range(4)),
            mean("valid_json"), mean("tier1_copied"), mean("tier3_wrong_quantity")]


def _row(r):
    return [f"{r['diff']:+.2f}", f"{r['lo']:+.2f} to {r['hi']:+.2f}", f"{r['p']:.4f}"]


def report(root=ROOT, main="test", familiar="val_b"):
    parts = ["# Main runs", "Made by `src/compare.py`. Differences in points. Intervals and p-values: seed 42, by product."]
    names = [f"{s}-{t}" for s in STUDENTS for t in TARGETS if f"{s}-{t}-s42" in run_names()]
    for split, title in ((main, "Main test: unseen products"), (familiar, "Familiar products")):
        rows = load_split(split)
        lines = [_accuracy(n, [folder(f"{n}-s{x}", split, root) for x in SEEDS], rows) for n in [TEACHER] + names]
        lines += [_accuracy(f"{n}, few-shot", [Path(root) / "results" / f"baseline-{n}-few_shot-{split}"], rows) for n in UNTRAINED]
        parts += [f"## {title} (`{split}`, {len(rows)} commands x 4)",
                  _table(["Model", "MB", "All (range over seeds)", "Clean", "Misspelled", "Conversational", "Self-correcting", "Valid JSON",
                          "Wrong misspelled products that were copied", "Corrected-away quantity"], lines)]
    results = [compare(a, b, main, root) for _, a, b in MAIN_CLAIMS]
    adjusted = holm([r["p"] for r in results])
    parts += [f"## Main claims (`{main}`, all tiers, Holm over {len(results)})",
              _table(["Hypothesis", "Comparison", "Difference", "95% interval", "p", "p (Holm)", "Per seed", "Claimed"],
                     [[h, f"{a} minus {b}", *_row(r), f"{p:.4f}", ", ".join(f"{d:+.2f}" for d in r["per_seed"]),
                       "yes" if claim(p, r["per_seed"]) else "no"] for (h, a, b), r, p in zip(MAIN_CLAIMS, results, adjusted)])]
    lines, tiers = [], []
    for split in (main, familiar):
        for s in STUDENTS:
            r = compare(f"{s}-A", TEACHER, split, root)
            lines.append([split, s, *_row(r), ", ".join(f"{d:+.2f}" for d in r["per_seed"]), verdict(r["diff"], r["lo"])])
    parts += ["## H2: students trained on labels against the fine-tuned 9B",
              _table(["Test", "Student", "Difference", "95% interval", "p", "Per seed", "Verdict (seed 42)"], lines)]
    cost = [(f"{s}-C", f"{s}-A") for s in STUDENTS]
    parts += [f"## Cost of having no labels (`{main}`)",
              _table(["Comparison", "Difference", "95% interval", "p", "Per seed"],
                     [[f"{a} minus {b}", *_row(r), ", ".join(f"{d:+.2f}" for d in r["per_seed"])]
                      for a, b in cost for r in [compare(a, b, main, root)]])]
    for split in (main, familiar):
        for a, b in [(a, b) for _, a, b in MAIN_CLAIMS] + cost + [(f"{s}-A", TEACHER) for s in STUDENTS]:
            for t, r in compare(a, b, split, root)["tiers"].items():
                tiers.append([split, f"{a} minus {b}", t, *_row(r), f"{r['mcnemar']:.4f}"])
    parts += ["## Per tier (not corrected for the number of tests; misspelled commands are the tier of interest)",
              _table(["Test", "Comparison", "Tier", "Difference", "95% interval", "p", "McNemar p (by command)"], tiers)]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    print(report(), end="")
