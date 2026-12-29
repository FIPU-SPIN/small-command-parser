"""Dataset splits, prompts and training examples.

Run directly once to create data/splits.json (validation halves, fixed seed).
"""
import csv
import gzip
import json
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from typos import KINDS, other_typo

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
SPLITS = ROOT / "data/splits.json"
TUNING = ROOT / "data/tuning_products.json"
NEW_NAMES = ROOT / "data/new_names.json"  # made by src/names.py
TIERS = ["tier_0_clean", "tier_1_lexical", "tier_2_conversational", "tier_3_cognitive"]
FILES = {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"}
FIVE_GROUPS = [f"train_{part}{n}" for part in ("group", "without") for n in range(1, 6)]
END_OF_TURN = ("<|im_end|>", "<end_of_turn>")  # Qwen, Gemma
IGNORE = -100


def saved_lines(path):
    """Lines of a file with saved answers. The published files are compressed (.gz)."""
    path = Path(path)
    if path.exists():
        return path.read_text(encoding="utf-8").splitlines()
    with gzip.open(f"{path}.gz", "rt", encoding="utf-8") as f:
        return f.read().splitlines()


def read_raw(name):
    with open(RAW / FILES[name], encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def make_splits(seed=42):
    """Split validation in halves by command, balanced by action, without texts that also occur in training."""
    train_texts = {r[t] for r in read_raw("train") for t in TIERS}
    kept = [r for r in read_raw("validation") if not any(r[t] in train_texts for t in TIERS)]
    random.Random(seed).shuffle(kept)
    kept.sort(key=lambda r: r["ground_truth_action"])  # stable: keeps the shuffled order within an action
    ids = [r["id"] for r in kept]
    return {"seed": seed, "val_a": sorted(ids[1::2]), "val_b": sorted(ids[0::2])}


def make_tuning_products(count=25, seed=42):
    """Training products that tuning runs never see. Names that occur in another product's commands are not eligible."""
    clean = {}
    for r in read_raw("train"):
        clean.setdefault(r["ground_truth_product"].lower(), []).append(r["tier_0_clean"].lower())
    text = {p: "\n".join(c) for p, c in clean.items()}
    free = [p for p in sorted(text) if not any(q != p and re.search(rf"\b{re.escape(p)}\b", text[q]) for q in text)]
    return sorted(random.Random(seed).sample(free, count))


def product_group(rows, n, groups, rest=False, seed=42):
    """The commands of product group n (1, 2, ...), or of all other groups. For teachers that label products they never saw."""
    products = sorted({r["ground_truth_product"].lower() for r in rows})
    random.Random(seed).shuffle(products)
    mine = set(products[n - 1::groups])
    return [r for r in rows if (r["ground_truth_product"].lower() in mine) != rest]


def load_split(name):
    """Rows of train, val_a (tuning), val_b (familiar-products test) or test (held-out test).

    tune holds the training commands of 25 products, tune_train all other training commands.
    train_1, train_2, tune_train_1 and tune_train_2 are halves of those splits, by product.
    train_group1 to train_group5 hold 50 training products each, train_without1 to train_without5 the other 200.
    tune_typos and test_typos hold the same commands with other typos, see other_typos().
    """
    if name in ("tune_typos", "test_typos"):
        return other_typos(load_split(name.removesuffix("_typos")))
    if name in ("train_1", "train_2", "tune_train_1", "tune_train_2"):
        return product_group(load_split(name[:-2]), int(name[-1]), 2)
    if name in FIVE_GROUPS:
        return product_group(read_raw("train"), int(name[-1]), 5, rest=name.startswith("train_without"))
    if name in ("train", "test"):
        return read_raw(name)
    if name in ("tune", "tune_train"):
        held = set(json.loads(TUNING.read_text(encoding="utf-8"))["products"])
        return [r for r in read_raw("train") if (r["ground_truth_product"].lower() in held) == (name == "tune")]
    wanted = set(json.loads(SPLITS.read_text(encoding="utf-8"))[name])
    return [r for r in read_raw("validation") if r["id"] in wanted]


def other_typos(rows):
    """Clean commands in lower case, the product with one typo of a kind the dataset never has.

    The four tier columns hold the four kinds, in the order of typos.KINDS, so scoring works as for every other split.
    """
    out = []
    for r in rows:
        clean, product = re.sub(r"[.!?]+$", "", r["tier_0_clean"]).lower(), r["ground_truth_product"].lower()
        texts = {t: re.sub(rf"(?<![\w-]){re.escape(product)}(?![\w-])", other_typo(product, kind, random.Random(f"42-{r['id']}-{kind}")), clean, count=1)
                 for t, kind in zip(TIERS, KINDS)}
        out.append({**{k: v for k, v in r.items() if k != "tier_3_wrong_quantity"}, **texts})
    return out


def new_names():
    """The 1,000 product names of arm N."""
    return json.loads(NEW_NAMES.read_text(encoding="utf-8"))["names"]


def truth(row):
    return {"action": row["ground_truth_action"], "product": row["ground_truth_product"],
            "quantity": int(row["ground_truth_quantity"])}


def answer_text(answer):
    """Compact JSON, the format the few-shot prompt shows."""
    return json.dumps(answer, separators=(",", ":"), ensure_ascii=False)


@lru_cache
def prompt_text(name):
    return (ROOT / f"prompts/{name}.txt").read_text(encoding="utf-8")


def render_ids(tok, prompt, command):
    """Token IDs of the full prompt, thinking off. Both engines get these IDs, never text."""
    messages = [{"role": "system", "content": prompt_text(prompt)}, {"role": "user", "content": command}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


@lru_cache(maxsize=None)  # reading the vocabulary takes 0.15 s
def end_of_turn_id(tok):
    vocabulary = tok.get_vocab()
    return next(vocabulary[t] for t in END_OF_TURN if t in vocabulary)


@dataclass
class Example:
    input_ids: list
    labels: list
    answer_ids: list


def training_example(tok, prompt, command, answer):
    """Prompt + answer + end of turn. Only the answer and the end of turn are learned."""
    prompt_ids = render_ids(tok, prompt, command)
    answer_ids = tok(answer, add_special_tokens=False)["input_ids"] + [end_of_turn_id(tok)]
    return Example(prompt_ids + answer_ids, [IGNORE] * len(prompt_ids) + answer_ids, answer_ids)


if __name__ == "__main__":
    if SPLITS.exists():
        raise SystemExit(f"{SPLITS} already exists")
    splits = make_splits()
    SPLITS.write_text(json.dumps(splits, indent=1))
    print("val_a", len(splits["val_a"]), "val_b", len(splits["val_b"]))
