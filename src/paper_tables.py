"""The tables of the paper and some counts from its text, from the saved answers and the reports in results/.

python src/paper_tables.py > results/paper_tables.md
"""
import json
import re
from functools import lru_cache

import numpy as np

from compare import TEACHER, _table, folder
from copied import both
from data import ROOT, TIERS, load_split, read_raw, saved_lines
from evaluate import judge
from main_runs import EXTRA_SEEDS, SEEDS
from product_list import lists, product_found, read_parts, right
from quantize import formats
from scoring import normalize_text
from sizes import with_format
from summary import planned, read_table, seconds

EIGHT = (*SEEDS, *EXTRA_SEEDS)
STRICT, LENIENT = 0, 1
TRAINED = {TEACHER: "Qwen3.5 9B", "2b-A": "Qwen3.5 2B", "0.8b-A": "Qwen3.5 0.8B", "270m-A": "Gemma 3 270M"}
WITH_TEACHERS = {"2b-A": "2b-B", "0.8b-A": "0.8b-B"}
PROMPTED = {"Qwen4-35B-A3B-Q4_K_M": "Qwen4 35B", "Qwen3.5-9B": "Qwen3.5 9B", "Qwen3.5-2B": "Qwen3.5 2B", "Qwen3.5-0.8B": "Qwen3.5 0.8B", "gemma-3-270m-it": "Gemma 3 270M"}
VERSIONS = ("Clean", "Misspelled", "Conversational", "Self-correcting")
ONES = "one two three four five six seven eight nine".split()
TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
QUANTITY = re.compile(rf"\b(half a dozen|half-dozen|a half dozen|a dozen|two dozen|one dozen|dozen|a couple of|a couple|a pair of|a pair|a single|a few|\d+|(twenty|thirty)([- ]({'|'.join(ONES)}))?"
                      rf"|{'|'.join(TEENS + ONES)})\b")


# --- scores -----------------------------------------------------------------------------------------------------------------------

@lru_cache(None)
def answers(path, split):
    return both(path, load_split(split))


def run_folder(model, seed, split="test", form="16-bit"):
    return folder(f"{with_format(model, form)}-s{seed}", split, ROOT)


def prompted_folder(model, split="test"):
    return ROOT / f"results/baseline-{model}-few_shot-{split}"


def _percent(x, version=None):
    x = x if version is None else x[:, version]
    return 100 * int(x.sum()) / x.size


def emr(model, split="test", kind=STRICT, version=None, seeds=SEEDS, form="16-bit"):
    """Exact match rate in %, one value per seed."""
    return np.array([_percent(answers(run_folder(model, s, split, form), split)[kind], version) for s in seeds])


def prompted(model, split="test", kind=STRICT, version=None):
    return _percent(answers(prompted_folder(model, split), split)[kind], version)


@lru_cache(None)
def found():
    """Does the product list alone find the right product of the main test? [commands, versions]"""
    return product_found(load_split("test"), lists()["Dataset"])


@lru_cache(None)
def with_list(model, form="16-bit", seeds=SEEDS):
    """EMR of the model alone and with the product list, each [seeds, versions]."""
    parts = [read_parts(run_folder(model, s, form=form), load_split("test")) for s in seeds]
    return tuple(np.array([100 * right(p, f).mean(axis=0) for p in parts]) for f in (None, found()))


def file_mb(model, form):
    return json.loads((run_folder(model, 42, form=form) / "run.json").read_text(encoding="utf-8"))["file_mb"]


# --- tables -----------------------------------------------------------------------------------------------------------------------

def accuracy():
    lines = []
    for m, name in TRAINED.items():
        a = emr(m)
        lines.append([f"{name}, fine-tuned", f"{a.mean():.1f}", f"{a.min():.1f} to {a.max():.1f}", *(f"{emr(m, version=v).mean():.1f}" for v in range(4)), f"{emr(m, kind=LENIENT).mean():.1f}"])
    for m, name in PROMPTED.items():
        lines.append([f"{name}, prompted", f"{prompted(m):.1f}", "-", *(f"{prompted(m, version=v):.1f}" for v in range(4)), f"{prompted(m, kind=LENIENT):.1f}"])
    return _table(["Model", "All", "Range", *VERSIONS, "Lenient, all"], lines)


def comparisons():
    first = lambda r: "-" if r["h"] == "H3" else "yes" if r["outcome"] in ("holds", "first rule only", "not confirmed by new seeds") else "no"
    lines = [[r["h"], r["name"], f"{r['mean']:+.2f}", f"{r['lo']:+.2f} to {r['hi']:+.2f}", f"{r['p']:.4f}", first(r), "yes" if r["outcome"] == "holds" else "no"] for r in planned()]
    for r in read_table(ROOT / "results/product_list.md", "The three claims"):
        lines.append(["List", f"{r['Model']}: with minus without the product list, misspelled commands", r["Mean over all seeds"], r["95% over seeds"], r["p (Holm)"], "-",
                      "yes" if r["Result"] == "claimed" else "no"])
    return _table(["", "Comparison", "Difference", "95% over seeds", "Corrected p", "First rule met", "Final rule met"], lines)


def files():
    timed, lines = seconds(), []
    for m, name in TRAINED.items():
        for f in ["16-bit", *formats(m)]:
            a, t = emr(m, form=f), WITH_TEACHERS.get(m)
            lines.append([name, f, f"{file_mb(m, f):.0f}", f"{timed[m, f]:.2f}", f"{a.mean():.1f}", f"{a.min():.1f} to {a.max():.1f}", f"{emr(t, form=f).mean():.1f}" if t else "-"])
    return _table(["Model", "Format", "Size (MB)", "Time (s)", "EMR", "Range", "EMR with teachers"], lines)


def errors():
    lines = []
    for name, folders in [*((f"{n}, fine-tuned", [run_folder(m, s) for s in SEEDS]) for m, n in TRAINED.items()), ("Qwen3.5 9B, prompted", [prompted_folder("Qwen3.5-9B")])]:
        parts = [read_parts(f, load_split("test")) for f in folders]
        lines.append([name, *(f"{100 * np.mean([(p['valid'] & ~p[k]).mean() for p in parts]):.2f}" for k in ("action", "quantity", "product")),
                      f"{100 * np.mean([(~p['valid']).mean() for p in parts]):.2f}"])
    return _table(["Model", "Wrong action", "Wrong quantity", "Wrong product", "No valid JSON"], lines)


def smallest_files():
    names = {**TRAINED, **{b: f"{TRAINED[a]} with teachers" for a, b in WITH_TEACHERS.items()}}
    each = {(m, f): with_list(m, f) for m in names for f in ["16-bit", *formats(m)]}
    lines = []
    for title, pick in [("All", lambda x: x.mean())] + [(v, lambda x, i=i: x[:, i].mean()) for i, v in enumerate(VERSIONS)]:
        limit, cells = pick(each[TEACHER, "16-bit"][0]), []
        for which, allowed in ((0, TRAINED), (0, names), (1, names)):
            gap = {k: pick(x[which]) - limit for k, x in each.items() if k[0] in allowed}
            m, f = min((k for k in gap if gap[k] >= -5), key=lambda k: file_mb(*k))
            cells.append(f"{names[m]}, {f}, {file_mb(m, f):.0f} MB ({gap[m, f]:+.2f})")
        lines.append([title, *cells])
    return _table(["Commands", "Without list, trained on labels only", "Without list, all models", "With product list"], lines)


# --- numbers in the text ----------------------------------------------------------------------------------------------------------

def template(row):
    """The clean command without its product and its quantity."""
    return QUANTITY.sub("<quantity>", normalize_text(row["tier_0_clean"]).replace(normalize_text(row["ground_truth_product"]), "<product>"))


def damaged(row):
    """Is the product name itself misspelled in the misspelled version?"""
    return normalize_text(row["ground_truth_product"]) not in normalize_text(row[TIERS[1]])


def words(text):
    return re.findall(r"[a-z']+", text.lower())


def dataset():
    train, test = read_raw("train"), read_raw("test")
    templates = [{template(r) for r in rows} for rows in (train, test)]
    lines = [["Commands", len(train), len(test)], ["Products", *(len({r["ground_truth_product"].lower() for r in rows}) for rows in (train, test))],
             ["Sentence templates of the clean commands", *map(len, templates)], ["Templates that are in both", *[len(templates[0] & templates[1])] * 2],
             ["Misspelled commands with a misspelled product name", *(sum(map(damaged, rows)) for rows in (train, test))]]
    return _table(["", "Training", "Main test"], [[a, str(b), str(c)] for a, b, c in lines])


def misspelled_names():
    rows = load_split("test")
    hit = np.array([damaged(r) for r in rows])
    lines = []
    for m, name in TRAINED.items():
        x = np.mean([answers(run_folder(m, s), "test")[STRICT][:, 1] for s in SEEDS], axis=0)
        lines.append([name, f"{100 * x[~hit].mean():.1f}", f"{100 * x[hit].mean():.1f}"])
    return _table(["Model, trained on labels", f"Name intact ({(~hit).sum()} commands)", f"Name misspelled ({hit.sum()} commands)"], lines)


def wrong_actions():
    rows = load_split("test")
    known = {w for r in read_raw("train") for t in TIERS for w in words(r[t])}
    new = np.array([words(r["tier_0_clean"])[0] not in known for r in rows])
    lines = []
    for m in ("2b-A", "0.8b-A"):
        wrong = np.mean([~read_parts(run_folder(m, s), rows)["action"] for s in SEEDS], axis=0)
        flips = []
        for s in SEEDS:
            texts = [json.loads(x)["text"] for x in saved_lines(run_folder(m, s) / "outputs.jsonl")]
            flips.append(sum(rows[i // 4]["ground_truth_action"] == "add" and judge(rows[i // 4], TIERS[i % 4], t)["valid"] and json.loads(t)["action"].strip().lower() == "remove"
                             for i, t in enumerate(texts)))
        lines.append([TRAINED[m], f"{100 * wrong[new].mean():.2f}", f"{100 * wrong[~new].mean():.2f}", f"{round(wrong.sum() * len(SEEDS))}", f"{sum(flips)} ({', '.join(map(str, flips))})"])
    return _table(["Model, trained on labels", f"Wrong action, first word not in the training data ({new.sum()} commands)", f"Wrong action, other commands ({(~new).sum()})",
                   "Wrong actions, three seeds", "Add read as remove (seeds 42, 43, 44)"], lines)


def report():
    parts = ["# Tables of the paper", "Made by `src/paper_tables.py` from the saved answers. EMR: exact match rate in %. Lenient: a misspelled product name copied whole from a misspelled command also "
             "counts. Main test: new products. Fine-tuned models: trained on labels, mean and range of seeds 42 to 44. The figures of the paper are drawn by `src/paper_figures.py`."]
    for title, table in (("Results of the 16-bit models on the main test", accuracy), ("Planned comparisons on the main test", comparisons), ("File size, time and EMR of all formats", files),
                         ("Wrong fields on the main test, in % of all answers", errors), ("Smallest file at most 5 points below the fine-tuned 16-bit Qwen3.5 9B", smallest_files),
                         ("Text: the dataset", dataset), ("Text: EMR on misspelled commands", misspelled_names), ("Text: wrong actions", wrong_actions)):
        parts += [f"## {title}", table()]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    print(report(), end="")
