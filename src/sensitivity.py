"""Extra check, added AFTER the test scores were seen: do the main comparisons survive other ways of counting?

The fixed comparisons (src/compare.py) use seed 42 and treat each product as one unit. Errors also cluster by verb
("grab", "reserve"), so this averages all three seeds and groups by product and by verb. It replaces no fixed result.

python src/sensitivity.py > results/sensitivity.md
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from compare import MAIN_CLAIMS, TEACHER, _table, folder, load_run
from data import ROOT, load_split
from main_runs import SEEDS
from stats import bootstrap_diff, permutation_p

PAIRS = [(a, b) for _, a, b in MAIN_CLAIMS] + [(f"{s}-A", TEACHER) for s in ("2b", "0.8b", "270m")] + [(f"{s}-B", TEACHER) for s in ("2b", "0.8b")]


def verb(command):
    words = [w.strip(".,!") for w in command.lower().split()]
    return words[1] if words[0] == "please" else words[0]


def check(pair):
    rows = load_split("test")
    a, b = (np.concatenate([load_run(folder(f"{n}-s{s}", "test", ROOT), rows) for s in SEEDS], 1) for n in pair)
    cells = [f"{pair[0]} minus {pair[1]}", f"{100 * (a.mean() - b.mean()):+.2f}"]
    for groups in ([r["ground_truth_product"].lower() for r in rows], [verb(r["tier_0_clean"]) for r in rows]):
        _, lo, hi = bootstrap_diff(a, b, groups=groups)
        cells += [f"{100 * lo:+.2f} to {100 * hi:+.2f}", f"{permutation_p(a, b, groups):.4f}"]
    return cells


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        lines = list(pool.map(check, PAIRS))
    print("# Extra check on the main test, added after the scores were seen\n\nMade by `src/sensitivity.py`. All three seeds together, "
          "not corrected for the number of tests. The three seeds count as fixed.\n")
    print(_table(["Comparison", "Difference", "95% by product", "p", "95% by verb", "p"], lines))
