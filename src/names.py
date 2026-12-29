"""1,000 new product names for arm N, written by the untrained 9B. Nothing close to a product of the dataset is kept.

python src/names.py      (inside a GPU job, see jobs/names.pbs) writes data/new_names.json
"""
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from data import FILES, NEW_NAMES, ROOT, read_raw

COUNT, ROUNDS, PER_REQUEST = 1000, 6, 60
MODEL, GGUF = "Qwen/Qwen3.5-9B", ROOT / "models/gguf/Qwen3.5-9B-BF16.gguf"
CATEGORIES = ("fresh fruit", "fresh vegetables", "meat and poultry", "fish and seafood", "cheese and dairy", "bread and bakery", "breakfast food",
              "pasta, rice and grains", "canned food", "sauces and condiments", "spices and herbs", "snacks", "sweets and desserts",
              "frozen food", "hot drinks", "cold drinks", "cleaning supplies", "laundry", "bathroom and personal care", "medicine cabinet",
              "baby care", "pet supplies", "kitchen tools", "cookware and tableware", "small kitchen appliances", "bedding and textiles",
              "furniture", "home decoration", "garden", "hand tools and hardware", "electronics accessories", "computers and phones", "office supplies",
              "school supplies", "toys and games", "sports equipment", "camping and outdoor", "women's clothing", "men's clothing",
              "shoes and accessories", "jewellery and watches", "car accessories", "musical instruments", "craft supplies")
PROMPT = ("List {n} different products that a shop sells in the category: {category}. One product per line, in lower case, one to three words "
          "each. Mix common and less common products. No brand names, no sizes, no quantities, no numbering, no explanation.")


def _singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if re.search(r"(s|x|z|ch|sh|o)es$", word):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


@lru_cache(maxsize=None)
def _words(name):
    return tuple(_singular(w) for w in name.lower().replace("-", " ").split())


def _one_letter_apart(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]


def _same(a, b):
    """The same name in singular or plural, in another word order, or one letter apart."""
    x, y = _words(a), _words(b)
    return sorted(x) == sorted(y) or _one_letter_apart(" ".join(x), " ".join(y)) or _one_letter_apart(a, b)


def close(a, b):
    """The same name, or one name contains the other as whole words."""
    x, y = f" {' '.join(_words(a))} ", f" {' '.join(_words(b))} "
    return x in y or y in x or _same(a, b)


def held_products():
    """Every product of the dataset. The test names are read for this filter only."""
    return {r["ground_truth_product"].lower() for name in FILES for r in read_raw(name)}


def clean_names(lines, held):
    """(names that may be used, how many lines each filter removed)."""
    kept, removed = [], {"format": 0, "duplicate": 0, "known product": 0}
    for line in lines:
        name = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip(" .,")
        if not re.fullmatch(r"[a-z]+(?:-[a-z]+)*(?: [a-z]+(?:-[a-z]+)*){0,2}", name) or len(name) < 3:
            removed["format"] += 1  # capitals (brands), digits (sizes), more than three words
        elif any(_same(name, k) for k in kept):
            removed["duplicate"] += 1
        elif any(close(name, h) for h in held):
            removed["known product"] += 1
        else:
            kept.append(name)
    return kept, removed


def pick(names, count):
    if len(names) < count:
        raise RuntimeError(f"only {len(names)} names are left, {count} are needed")
    return sorted(random.Random(42).sample(sorted(names), count))


def ask(port, tok, category, seed):
    from evaluate import _open
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(n=PER_REQUEST, category=category)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    body = json.dumps({"prompt": tok(text, add_special_tokens=False)["input_ids"], "n_predict": 600, "temperature": 0.9, "top_p": 0.95,
                       "seed": seed}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"})
    with _open(request, timeout=600) as response:
        lines = json.load(response)["content"].splitlines()
    return [x for x in lines if x.strip()][:PER_REQUEST]


def main():
    from transformers import AutoTokenizer

    from evaluate import PARALLEL, model_info, serve
    if NEW_NAMES.exists():
        raise SystemExit(f"{NEW_NAMES} already exists")
    tok = AutoTokenizer.from_pretrained(MODEL)
    requests = [(c, r) for r in range(ROUNDS) for c in CATEGORIES]
    with serve(GGUF, ROOT / "logs/names_server.log") as port, ThreadPoolExecutor(PARALLEL) as pool:
        answers = list(pool.map(lambda x: ask(port, tok, *x), requests))
    lines = [line for answer in answers for line in answer]
    kept, removed = clean_names(lines, held_products())
    print(f"{len(lines)} lines, {len(kept)} names left, removed {removed}", flush=True)
    names = pick(kept, COUNT)
    NEW_NAMES.write_text(json.dumps({"model": MODEL, **model_info(GGUF), "prompt": PROMPT, "requests": len(requests), "lines": len(lines),
                                     "removed": removed, "left": len(kept), "names": names}, indent=1))


if __name__ == "__main__":
    main()
