"""Can the program notice that a product is not on the shop's list? Saved answers only. Rules: docs/rules.md

python src/missing_products.py --choose    signal and cut-off from tuning data, written to configs/frozen_missing.json
python src/missing_products.py             writes results/missing_products.md
"""
import argparse
import difflib
import json
from collections import Counter
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from compare import TEACHER, _table, folder
from data import ROOT, TIERS, load_split, saved_lines, truth
from main_runs import SEEDS
from misspellings import KIND_NAMES, best_match
from product_list import TITLES, lists
from scoring import extract_json, normalize_text
from sizes import LABEL
from stats import bootstrap_diff
from typos import KINDS

CHOICE = "configs/frozen_missing.json"
SIGNALS = ("fit", "agreement", "smaller", "larger", "mean")
CUTS = [i / 100 for i in range(1, 101)]
MAX_ALARMS, NEEDED, ALLOWED = 1.0, 90.0, 2.0  # % on tuning data; % noticed and % false alarms on test
USED = ("Dataset", "Harder")
MODELS = {TEACHER: "9B", "2b-A": "2B", "0.8b-A": "0.8B", "0.8b-B": "0.8B with teachers", "0.8b-B-Q4_K_M": "0.8B with teachers, 535 MB", "270m-A": "270M"}


# --- lookup and signals -----------------------------------------------------------------------------------------------------------

def _twice(item, names):
    command, own = item
    return best_match(command, names), best_match(command, [n for n in names if n != own])


def matches(rows, names):
    """(name, fit) for every command: with the full list, and without the command's own product."""
    items = [(r[t], truth(r)["product"].lower()) for r in rows for t in TIERS]
    if len(items) < 100:
        pairs = [_twice(x, names) for x in items]
    else:
        with Pool(16) as pool:
            pairs = pool.map(partial(_twice, names=names), items, chunksize=32)
    return [p[0] for p in pairs], [p[1] for p in pairs]


def signals(found, written):
    fit = np.array([f for _, f in found])
    agree = np.array([difflib.SequenceMatcher(None, w, n, autojunk=False).ratio() if w else 0.0 for (n, _), w in zip(found, written)])
    return {"fit": fit, "agreement": agree, "smaller": np.minimum(fit, agree), "larger": np.maximum(fit, agree), "mean": (fit + agree) / 2}


def written_products(path, rows):
    """The product each saved answer names; empty if the answer is not valid."""
    lines = [json.loads(x) for x in saved_lines(Path(path) / "outputs.jsonl")]
    if [(x["id"], x["tier"]) for x in lines] != [(r["id"], t) for r in rows for t in TIERS]:
        raise ValueError(f"{path} was not made on the same commands")
    out = []
    for x in lines:
        try:
            out.append(normalize_text(extract_json(x["text"])["product"]))
        except ValueError:
            out.append("")
    return out


def make_case(found, path, rows):
    on, off = found
    written = written_products(path, rows)
    gold = [normalize_text(truth(r)["product"]) for r in rows for _ in TIERS]
    return {"on": signals(on, written), "off": signals(off, written), "right": np.array([normalize_text(n) == g for (n, _), g in zip(on, gold)])}


# --- counting ---------------------------------------------------------------------------------------------------------------------

def alarm_flags(case, signal, cut):
    return case["right"] & (case["on"][signal] < cut)


def false_alarms(case, signal, cut):
    """% of commands whose product is on the list and was found, but is reported as missing."""
    return 100 * float(alarm_flags(case, signal, cut).mean())


def noticed(case, signal, cut):
    """% of commands without their product on the list that are reported as missing."""
    return 100 * float((case["off"][signal] < cut).mean())


def choose(cases):
    """cases: per list, the runs. (signal, cut-off, all candidates)"""
    table = {}
    for signal in SIGNALS:
        fine = [c for c in CUTS if all(np.mean([false_alarms(x, signal, c) for x in runs]) <= MAX_ALARMS + 1e-9 for runs in cases)]
        if fine:
            table[signal] = (max(fine), float(np.mean([noticed(x, signal, max(fine)) for runs in cases for x in runs])))
    best = max(table, key=lambda s: round(table[s][1], 9))  # max keeps the first one on a tie
    return best, table[best][0], table


def read_choice(root=ROOT):
    path = Path(root) / CHOICE
    if not path.exists():
        raise PermissionError(f"signal and cut-off are not chosen yet ({CHOICE})")
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["signal"], d["cut"]


def tuning_folders(split, root=ROOT):
    names = ["tune-0.8b-A-1epoch", "tune-0.8b-A-s43", "tune-0.8b-A-s44"]
    return [Path(root) / "results" / n / "epoch0" if split == "tune" else folder(n, split, root) for n in names]


# --- report -----------------------------------------------------------------------------------------------------------------------

def report(root=ROOT):
    signal, cut = read_choice(root)
    rows = {s: load_split(s) for s in ("test", "val_b", "tune_typos")}
    found = {(s, k): matches(rows[s], lists()[k]) for s in rows for k in USED}

    @lru_cache(None)
    def cases(model, split, k):
        paths = tuning_folders(split, root) if split == "tune_typos" else [folder(f"{model}-s{s}", split, root) for s in SEEDS]
        return [make_case(found[split, k], p, rows[split]) for p in paths]

    def tiers(model, split, k):
        """Per tier and seed-averaged: noticed, false alarms, wrong product taken although the right one is on the list."""
        out = []
        for c in cases(model, split, k):
            flags = [c["off"][signal] < cut, alarm_flags(c, signal, cut), ~c["right"] & (c["on"][signal] >= cut)]
            out.append([100 * f.reshape(-1, len(TIERS)).mean(axis=0) for f in flags])
        return np.mean(out, axis=0)

    out = ["# Products that are not on the list", "Made by `src/missing_products.py` from saved answers. Rules fixed before scoring "
           f"(`docs/rules.md`). The program reports a product as missing if **{signal}** is below **{cut:.2f}**, chosen on tuning "
           "data. Numbers in % of commands, mean of seeds 42 to 44."]

    lines, fine = [], []
    for k in USED:
        n, a, _ = tiers("0.8b-A", "test", k).mean(axis=1)
        fine.append(n >= NEEDED and a <= ALLOWED)
        lines.append([k, f"{n:.1f}", f"{a:.2f}", "yes" if fine[-1] else "no"])
    out += [f"## Does it work? {'Yes' if all(fine) else 'No'} (0.8B, new products)",
            f"Needed on both lists: at least {NEEDED:.0f}% of the missing products noticed, at most {ALLOWED:.0f}% false alarms.",
            _table(["List", "Missing products noticed", "False alarms", "Within the limits"], lines)]

    products = [r["ground_truth_product"].lower() for r in rows["test"]]
    for split, title in (("test", "New products"), ("val_b", "Familiar products")):
        lines = []
        for k in USED:
            for m, label in MODELS.items():
                n, a, w = tiers(m, split, k)
                extra = []
                if split == "test":
                    seen = (cases(m, split, k)[0]["off"][signal] < cut).reshape(-1, len(TIERS))
                    extra = ["{1:.1f} to {2:.1f}".format(*(100 * x for x in bootstrap_diff(seen, np.zeros_like(seen), groups=products)))]
                lines.append([k, label, f"{n.mean():.1f}", *extra, *(f"{x:.1f}" for x in n), f"{a.mean():.2f}", f"{a[1]:.2f}", f"{w.mean():.2f}"])
        out += [f"## {title} (`{split}`)", "Wrong product taken: the product is on the list, but another one was found and not questioned.",
                _table(["List", "Model", "Noticed", *(["95% by product, seed 42"] if split == "test" else []), *TITLES, "False alarms", "False alarms, misspelled",
                        "Wrong product taken"], lines)]

    lines = []
    for k in USED:
        n, a, w = tiers(None, "tune_typos", k)
        lines += [[k, KIND_NAMES[kind], f"{n[i]:.1f}", f"{a[i]:.2f}", f"{w[i]:.2f}"] for i, kind in enumerate(KINDS)]
    out += ["## Other kinds of typos (25 tuning products, 0.8B)", _table(["List", "Typo", "Noticed", "False alarms", "Wrong product taken"], lines)]

    for k in USED:
        missed, gold = Counter(), [p for p in products for _ in TIERS]
        for c in cases("0.8b-A", "test", k):
            missed.update((gold[i], found["test", k][1][i][0]) for i in np.flatnonzero(c["off"][signal] >= cut))
        lines = [[a, b, str(n)] for (a, b), n in missed.most_common(15)]
        out += [f"## Missing products that are not noticed most often ({k}, 0.8B, all three seeds)", _table(["Wanted, not on the list", "Taken instead", "Answers"], lines)]
    return "\n\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--choose", action="store_true")
    if not p.parse_args().choose:
        (ROOT / "results/missing_products.md").write_text(report(), encoding="utf-8")
        return
    if (ROOT / CHOICE).exists():
        raise SystemExit(f"{CHOICE} already exists")
    rows = load_split("tune")
    cases = []
    for k in USED:
        found = matches(rows, lists()[k])
        cases.append([make_case(found, path, rows) for path in tuning_folders("tune")])
    signal, cut, table = choose(cases)
    detail = {s: {"cut": c, "noticed": round(n, 2), **{k: {"noticed": round(float(np.mean([noticed(x, s, c) for x in runs])), 2),
                                                           "false_alarms": round(float(np.mean([false_alarms(x, s, c) for x in runs])), 2)}
                                                       for k, runs in zip(USED, cases)}} for s, (c, n) in table.items()}
    (ROOT / CHOICE).write_text(json.dumps({"signal": signal, "cut": cut, "candidates": detail}, indent=1))
    print(json.dumps({"signal": signal, "cut": cut, **detail}, indent=1))


if __name__ == "__main__":
    main()
