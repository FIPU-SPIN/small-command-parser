"""The results summary: fills the tables of docs/summary_text.md and draws the figures. No new model runs.

python src/summary.py   ->   results/summary.md, results/planned.png, results/new_familiar.png, results/speed_accuracy.png
"""
import json
import re

import numpy as np

from compare import MAIN_CLAIMS, TEACHER, _table, claim, compare, folder, load_run
from data import ROOT, TIERS, load_split, saved_lines
from figure import TIER_NAMES, points
from main_runs import EXTRA_SEEDS, SEEDS
from more_seeds import confirmed
from sizes import LABEL, PAIRS
from speed import summary as speed_summary
from stats import bootstrap_diff, holm, seed_interval, welch_interval

SIZE = {"2b": "2B", "0.8b": "0.8B", "270m": "270M"}
ASKS = {"H1": "teachers added to labels", "H4": "full training instead of LoRA", "H5": "Qwen4's answers instead of the 9B's"}
H3_FORMAT = {TEACHER: "IQ2_M", "2b-A": "Q4_K_M", "0.8b-A": "Q4_K_M"}  # the pairs of results/sizes.md


def outcome(p, first, lo, hi, new_seeds=None):
    """One verdict for every planned comparison. `first`: seeds 42 to 44, `p`: seed 42 after Holm, `lo`/`hi`: 95% over all seeds."""
    if not (all(d > 0 for d in first) or all(d < 0 for d in first)):
        return "sign changes"
    if not claim(p, first):
        return "not confirmed"
    if new_seeds is not None and not confirmed(new_seeds):
        return "not confirmed by new seeds"
    return "holds" if lo > 0 or hi < 0 else "first rule only"


def _scores(run, seeds, split="test"):
    rows = load_split(split)
    return [100 * float(load_run(folder(f"{run}-s{s}", split, ROOT), rows).mean()) for s in seeds]


def planned():
    """The 8 main comparisons and the 3 size pairs, on new products, all four kinds of command."""
    rows = []
    results = [compare(a, b, "test") for _, a, b in MAIN_CLAIMS]
    for (h, a, b), r, p in zip(MAIN_CLAIMS, results, holm([r["p"] for r in results])):
        seeds, new = r["per_seed"], None
        if (a, b) == ("0.8b-B", "0.8b-A"):
            new = [x - y for x, y in zip(_scores(a, EXTRA_SEEDS), _scores(b, EXTRA_SEEDS))]
            seeds = seeds + new
        mean, lo, hi = seed_interval(seeds)
        rows.append({"h": h, "name": f"{SIZE[a.split('-')[0]]}: {ASKS[h]}", "seeds": seeds, "mean": mean, "lo": lo, "hi": hi, "p": p,
                     "outcome": outcome(p, r["per_seed"], lo, hi, new)})
    pairs = [(f"{big}-{H3_FORMAT[big]}", small, compare(f"{big}-{H3_FORMAT[big]}", small, "test")) for big, small in PAIRS]
    for (big, small), (a, b, r), p in zip(PAIRS, pairs, holm([x[2]["p"] for x in pairs])):
        mean, lo, hi = welch_interval(_scores(a, SEEDS), _scores(b, SEEDS + EXTRA_SEEDS if small == "0.8b-A" else SEEDS))
        rows.append({"h": "H3", "name": f"{LABEL[big]} at {H3_FORMAT[big]} instead of 16-bit {LABEL[small]}", "seeds": r["per_seed"],
                     "mean": mean, "lo": lo, "hi": hi, "p": p, "outcome": outcome(p, r["per_seed"], lo, hi)})
    return rows


def planned_table(rows):
    return _table(["", "Comparison (first minus second)", "Mean", "95% over seeds", "p, seed 42 (Holm)", "Per seed", "Outcome"],
                  [[r["h"], r["name"], f"{r['mean']:+.2f}", f"{r['lo']:+.2f} to {r['hi']:+.2f}", f"{r['p']:.4f}",
                    ", ".join(f"{d:+.2f}" for d in r["seeds"]), r["outcome"]] for r in rows])


def _many(runs, split):
    rows = load_split(split)
    return [100 * load_run(r, rows) for r in runs]


def accuracy_table():
    """All 16-bit models. New products per kind of command, familiar products overall."""
    named = [("9B, fine-tuned (LoRA)", TEACHER)] + [(f"{SIZE[s]}, {what}", f"{s}-{t}") for s in SIZE for t, what in (
        ("A", "labels"), ("B", "labels and teachers"), ("lora", "labels, LoRA"), ("C", "9B's answers"), ("D", "Qwen4's answers")) if (s, t) != ("270m", "B")]
    lines = []
    for label, run in named:
        new, old = (_many([folder(f"{run}-s{s}", split, ROOT) for s in SEEDS], split) for split in ("test", "val_b"))
        every = [x.mean() for x in new]
        lines.append([label, f"{np.mean(every):.1f} ({min(every):.1f} to {max(every):.1f})", *(f"{np.mean([x[:, i].mean() for x in new]):.1f}" for i in range(4)),
                      f"{np.mean([x.mean() for x in old]):.1f}"])
    for label, run in (("Qwen4 35B (4-bit), only prompted", "Qwen4-35B-A3B-Q4_K_M"), ("9B, only prompted", "Qwen3.5-9B"), ("2B, only prompted", "Qwen3.5-2B"),
                       ("0.8B, only prompted", "Qwen3.5-0.8B"), ("270M, only prompted", "gemma-3-270m-it")):
        new, old = (_many([ROOT / f"results/baseline-{run}-few_shot-{split}"], split)[0] for split in ("test", "val_b"))
        lines.append([label, f"{new.mean():.1f}", *(f"{new[:, i].mean():.1f}" for i in range(4)), f"{old.mean():.1f}"])
    return _table(["Model", "New products (range over seeds)", *TIER_NAMES, "Familiar products"], lines)


def prompted_table():
    """Students trained on labels against the 9B that was only prompted. Not a planned comparison: described, not tested."""
    lines = []
    for split, title in (("test", "New"), ("val_b", "Familiar")):
        rows = load_split(split)
        products = [r["ground_truth_product"].lower() for r in rows]
        nine = load_run(ROOT / f"results/baseline-Qwen3.5-9B-few_shot-{split}", rows)
        for run in ("2b-A", "0.8b-A", "270m-A"):
            each = [load_run(folder(f"{run}-s{s}", split, ROOT), rows) for s in SEEDS]
            _, lo, hi = (100 * x for x in bootstrap_diff(each[0], nine, groups=products))
            diffs = [100 * float(x.mean() - nine.mean()) for x in each]
            lines.append([title, LABEL[run], f"{np.mean(diffs):+.1f}", ", ".join(f"{d:+.1f}" for d in diffs), f"{lo:+.1f} to {hi:+.1f}"])
    return _table(["Products", "Student", "Mean", "Per seed", "95% by product, seed 42"], lines)


def new_familiar():
    """{model: {split: mean per tier}} for the 16-bit models trained on labels, small to large."""
    return {LABEL[m]: {split: np.mean([x.mean(axis=0) for x in _many([folder(f"{m}-s{s}", split, ROOT) for s in SEEDS], split)], axis=0).tolist()
                       for split in ("test", "val_b")} for m in ("270m-A", "0.8b-A", "2b-A", TEACHER)}


def seconds():
    """Median seconds per answer with 8 threads: {(model, format): s}. Seed 42; only models that were timed."""
    lines = [json.loads(x) for x in saved_lines(ROOT / "results/speed/requests.jsonl")]
    timed = {}
    for r in speed_summary(lines):
        run, fmt = r["file"].split(":")
        if r["threads"] == 8 and fmt != "BF16":
            timed[run.removesuffix("-s42"), "16-bit" if fmt == "F16" else fmt] = r["median_ms"] / 1000
    return timed


def files_table(data):
    timed, top, lines = seconds(), data[TEACHER][0]["mean"], []
    for model, files in data.items():
        for f in files:
            s = timed.get((model, f["format"]))
            lines.append([LABEL[model], f["format"], f"{f['mb']:,.0f}", f"{f['mean']:.1f} ({f['lo']:.1f} to {f['hi']:.1f})", f"{f['mean'] - top:+.1f}",
                          f"{s:.2f}" if s else "not timed"])
    return _table(["Model", "Format", "MB", "New products (range over seeds)", "Against the 16-bit 9B", "Seconds per answer"], lines)


def smallest(data, limit=-5):
    """Per kind of command the smallest file that is at most 5 points below the fine-tuned 16-bit 9B."""
    top, lines = data[TEACHER][0], []
    for i, name in enumerate(["All", *TIER_NAMES]):
        value = (lambda f: f["mean"]) if i == 0 else (lambda f, i=i: f["tiers"][i - 1])
        mb, label, fmt, gap = min((f["mb"], LABEL[m], f["format"], value(f) - value(top)) for m, files in data.items() for f in files if value(f) - value(top) >= limit)
        lines.append([name, f"{label}, {fmt}", f"{mb:.0f}", f"{gap:+.2f}"])
    return lines


def read_table(path, heading):
    """The first table under the heading that starts with these words, one dict per row."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, x in enumerate(lines) if x.startswith(f"## {heading}")), None)
    if start is None:
        raise ValueError(f"{path.name} has no heading '{heading}'")
    table = []
    for line in lines[start + 1:]:
        if line.startswith("|"):
            table.append([c.strip() for c in line.strip("|").split("|")])
        elif table or line.startswith("## "):
            break
    return [dict(zip(table[0], row)) for row in table[2:]]


def follow_ups():
    """Section 5, taken from the reports of the three follow-ups."""
    scores = json.loads((ROOT / "configs/frozen_misspellings.json").read_text(encoding="utf-8"))["tuning_scores"]
    texts = []
    for arm, name in (("A", "A: as in the dataset"), ("P", "P: more damaged names"), ("N", "N: as P, and 1,000 new names")):
        misspelled = [seed[1] for seed in scores[arm]]
        texts.append([name, *(f"{x:.1f}" for x in misspelled), f"{np.mean(misspelled):.1f}"])
    report = ROOT / "results/product_list.md"
    models = [[r["Model"], *r["All"].split(" to "), *r["Misspelled"].split(" to ")] for r in read_table(report, "New products") if r["Format"] == "16-bit"]
    files = read_table(report, "Smallest file at most 5 points below the fine-tuned 16-bit 9B without a list")
    alone, listed = ({r["Commands"]: r for r in files if r["List"] == k} for k in ("none", "Dataset"))
    name = lambda r: f"{r['File']} ({r['MB']} MB)"
    missing = [r for r in read_table(ROOT / "results/missing_products.md", "New products") if r["List"] == "Dataset" and "MB" not in r["Model"]]
    return {"texts": _table(["Training text", "Seed 42", "Seed 43", "Seed 44", "Mean"], texts),
            "list": _table(["16-bit model", "All, alone", "All, with list", "Misspelled, alone", "Misspelled, with list"], models),
            "list_files": _table(["Commands", "Smallest file, alone", "Smallest file, with list", "With list, against the 9B alone"],
                                 [[k, name(alone[k]), name(listed[k]), listed[k]["Difference to the 9B"]] for k in alone]),
            "missing": _table(["16-bit model", "Missing products noticed", "False alarms", "False alarms, misspelled commands"],
                              [[r["Model"], r["Noticed"], r["False alarms"], r["False alarms, misspelled"]] for r in missing])}


def copied_table():
    """The comparisons that depend on the spelling rule, from results/copied.md."""
    rows = read_table(ROOT / "results/copied.md", "Comparisons on new products")
    who = lambda r: SIZE[r["Comparison"].split("-")[0]]
    lines = [[f"{who(r)}: {ASKS['H5']}" if r[""] == "H5" else f"{who(r)}: {r[''].replace('No labels: ', '').replace('Student minus', 'trained on labels, minus')}",
              r["Strict"], r["Second"]] for r in rows if r[""] == "H5" or "No labels" in r[""] or "only prompted" in r[""]]
    return _table(["Comparison, new products", "Strict score", "Copied misspellings accepted"], lines)


def fill(text, tables):
    result = re.sub(r"\{\{(\w+)\}\}", lambda m: tables[m[1]], text)
    unused = [k for k in tables if "{{" + k + "}}" not in text]
    if unused:
        raise ValueError(f"tables without a place in the text: {unused}")
    return result


def tables(data, rows):
    return {"accuracy": accuracy_table(), "prompted": prompted_table(), "planned": planned_table(rows), "files": files_table(data),
            "smallest": _table(["Commands", "Smallest file", "MB", "Against the 16-bit 9B"], smallest(data)), **follow_ups(), "copied": copied_table()}


if __name__ == "__main__":
    import figure
    data, rows = points(), planned()
    figure.draw_planned(rows, ROOT / "results/planned.png")
    figure.draw_new_familiar(new_familiar(), ROOT / "results/new_familiar.png")
    figure.draw_speed(data, seconds(), ROOT / "results/speed_accuracy.png")
    (ROOT / "results/summary.md").write_text(fill((ROOT / "docs/summary_text.md").read_text(encoding="utf-8"), tables(data, rows)), encoding="utf-8")
