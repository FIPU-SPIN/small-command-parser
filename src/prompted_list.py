"""The product list together with the models that were only prompted. Saved answers only. Added after all other scores were known.

python src/prompted_list.py      writes results/prompted_list.md
"""
import numpy as np

from compare import TEACHER, _table, folder
from data import ROOT, load_split
from main_runs import SEEDS
from product_list import lists, product_found, read_parts, right

TRAINED = {"9B": TEACHER, "2B": "2b-A", "0.8B": "0.8b-A", "270M": "270m-A"}
PROMPTED = {"Qwen4 35B (Q4_K_M)": "Qwen4-35B-A3B-Q4_K_M", "9B": "Qwen3.5-9B", "2B": "Qwen3.5-2B", "0.8B": "Qwen3.5-0.8B", "270M": "gemma-3-270m-it"}


def report(root=ROOT):
    rows = load_split("test")
    found = product_found(rows, lists()["Dataset"])
    models = {f"{k}, fine-tuned": [folder(f"{m}-s{s}", "test", root) for s in SEEDS] for k, m in TRAINED.items()}
    models |= {f"{k}, prompted": [root / f"results/baseline-{m}-few_shot-test"] for k, m in PROMPTED.items()}
    lines = []
    for name, paths in models.items():
        parts = [read_parts(p, rows) for p in paths]
        alone, listed = (100 * np.mean([right(p, f).mean(axis=0) for p in parts], axis=0) for f in (None, found))
        lines.append([name, *(f"{x:.2f}" for x in (alone.mean(), listed.mean(), alone[1], listed[1]))])
    return ("# Prompted models with the product list\n\nMade by `src/prompted_list.py` from saved answers. Main test, 16-bit unless stated otherwise, right answers in %. "
            "Fine-tuned models: mean of seeds 42 to 44.\n\n" + _table(["Model", "All, without list", "All, with list", "Misspelled, without list", "Misspelled, with list"], lines) + "\n")


if __name__ == "__main__":
    (ROOT / "results/prompted_list.md").write_text(report(), encoding="utf-8")
