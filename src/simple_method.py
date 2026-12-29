"""A parser without a language model: product from the list, quantity from rules, action from a small classifier.

python src/simple_method.py dev words    how often the action is right for action phrases that were left out of the training (words, letters or both)
python src/simple_method.py check        score validation half A
python src/simple_method.py final        score test and val_b, writes results/simple_method.json (rules in docs/simple_method_rules.md)

Needs environments/simple_method.txt.
"""
import difflib, json, re, sys, time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS = ["tier_0_clean", "tier_1_lexical", "tier_2_conversational", "tier_3_cognitive"]

# --- quantity: the last number in the command ---
ONES = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
WORDS = {**{w: i + 1 for i, w in enumerate(ONES)}, "twenty": 20, "thirty": 30, "dozen": 12, "couple": 2, "pair": 2, "single": 1, "half": 0.5}


def words(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def vowels_lost(short, full):
    """Is `short` the word `full` with one or more vowels missing?"""
    if len(short) >= len(full):
        return False
    i = 0
    for c in full:
        if i < len(short) and short[i] == c:
            i += 1
        elif c not in "aeiou":
            return False
    return i == len(short)


def number(token):
    if token.isdigit():
        return int(token)
    if token in WORDS:
        return WORDS[token]
    if token == "for":  # the preposition, not "four"
        return None
    fits = [v for w, v in WORDS.items() if len(w) > 3 and vowels_lost(token, w)]
    return fits[0] if len(fits) == 1 else None


def quantities(tokens):
    """[(value, first token, last token + 1)]"""
    out, i = [], 0
    while i < len(tokens):
        n = number(tokens[i])
        if n is None:
            i += 1
            continue
        j = i + 1
        nxt = number(tokens[j]) if j < len(tokens) and not tokens[j].isdigit() else None
        if n == 0.5:  # half a dozen
            k = j + (j < len(tokens) and tokens[j] == "a")
            if k < len(tokens) and number(tokens[k]) == 12:
                out.append((6, i, k + 1)); i = k + 1
            else:
                i = j
            continue
        if n in (20, 30) and not tokens[i].isdigit() and nxt is not None and 1 <= nxt <= 9:
            n, j = n + nxt, j + 1
        elif nxt == 12 and tokens[i] in ("one", "two"):  # two dozen
            n, j = n * 12, j + 1
        out.append((n, i, j)); i = j
    return out


def last_resort(tokens):
    """No number found: also accept "for" as "four", and short words such as "tn" for "ten"."""
    for i in range(len(tokens) - 1, -1, -1):
        fits = [v for w, v in WORDS.items() if v >= 1 and vowels_lost(tokens[i], w)]
        if len(fits) == 1:
            return [(fits[0], i, i + 1)]
    return []


# --- product: the look-up of the paper; its place in the command is only needed to hide it from the other two steps ---
def hide_product(command, name):
    t, parts = words(command), words(name)
    best = (0.0, 0, 0)
    for size in {len(parts), max(1, len(parts) - 1)}:
        for i in range(len(t) - size + 1):
            m = difflib.SequenceMatcher(None, " ".join(t[i:i + size]), " ".join(parts), autojunk=False)
            if m.real_quick_ratio() > best[0]:
                best = max(best, (m.ratio(), i, i + size))
    return t[:best[1]] + ["productname"] + t[best[2]:]


def prepare(command, name):
    """(text for the classifier, quantity)"""
    t = hide_product(command, name)
    q = quantities(t) or last_resort(t)
    out, last = [], 0
    for _, a, b in q:
        out += t[last:a] + ["numbername"]; last = b
    return " ".join(out + t[last:]), (q[-1][0] if q else None)


def _prep(x):
    return prepare(*x)


def model(kind):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    return make_pipeline({"words": w, "letters": c, "both": make_union(w, c)}[kind], LogisticRegression(C=1.0, max_iter=300))


def load(split):
    from data import load_split
    return load_split(split)


def inputs(rows):
    return [r[t] for r in rows for t in TIERS]


def gold(rows, key):
    return [r["ground_truth_" + key] for r in rows for _ in TIERS]


def dev(kind):
    import numpy as np
    rows = load("train")
    with Pool(4) as pool:
        prep = pool.map(_prep, list(zip(inputs(rows), gold(rows, "product"))), chunksize=400)
    q = np.array([str(p[1]) == str(g) for p, g in zip(prep, gold(rows, "quantity"))]).reshape(-1, 4)
    print("quantity right on training data", (100 * q.mean(axis=0)).round(2))
    bad = [(c, p[1], g) for c, p, g in zip(inputs(rows), prep, gold(rows, "quantity")) if str(p[1]) != str(g)]
    print(len(bad), bad[:6])
    # leave whole action phrases out: the first words of the clean commands, without vowels so that misspelled ones fall in the same group
    y = np.array(gold(rows, "action")); X = np.array([p[0] for p in prep], dtype=object)
    bare = lambda s: re.sub("[aeiou]", "", s)
    phrase = {}
    for r, a in zip(rows, y[::4]):
        phrase.setdefault(bare(" ".join(prepare(r[TIERS[0]], r["ground_truth_product"])[0].split("productname")[0].split("numbername")[0].split()[:2])), a)
    names = sorted(phrase, key=lambda p: (phrase[p], p)); fold = {p: i % 5 for i, p in enumerate(names)}
    group = np.array([next((fold[p] for p in sorted(names, key=len, reverse=True) if f" {p} " in f" {bare(x)} "), -1) for x in X])
    print(len(names), "action phrases,", int((group < 0).sum()), "inputs without one")
    hits = np.zeros(len(y), bool)
    for f in range(5):
        train = np.isin(group, [g for g in range(5) if g != f])
        hits[group == f] = model(kind).fit(X[train], y[train]).predict(X[group == f]) == y[group == f]
    k = group >= 0
    print(kind, "action right with unknown phrases", round(100 * hits[k].mean(), 2), {a: round(100 * hits[k & (y == a)].mean(), 1) for a in sorted(set(y))})


def _look(command, names):
    from misspellings import look_up
    return look_up(command, names)


def score(split, kind="words", names=None, pool=None, clf=None):
    import numpy as np
    rows = load(split); x = inputs(rows)
    found = pool.map(partial(_look, names=names), x, chunksize=40)
    prep = pool.map(_prep, list(zip(x, found)), chunksize=200)
    action = clf.predict([p[0] for p in prep])
    ok = {"product": [a.lower() == g.lower() for a, g in zip(found, gold(rows, "product"))],
          "action": [a == g for a, g in zip(action, gold(rows, "action"))],
          "quantity": [str(p[1]) == str(g) for p, g in zip(prep, gold(rows, "quantity"))]}
    ok = {k: np.array(v).reshape(-1, 4) for k, v in ok.items()}
    ok["all"] = ok["product"] & ok["action"] & ok["quantity"]
    print("##", split, len(x), "inputs")
    for k, v in ok.items():
        print(f"  {k:9s} {100 * v.mean():.2f}", (100 * v.mean(axis=0)).round(2))
    answers = [{"id": r["id"], "tier": t} for r in rows for t in TIERS]
    for a, act, f, p, c in zip(answers, action, found, prep, ok["all"].ravel()):
        a.update(action=str(act), product=f, quantity=p[1], correct=bool(c))
    return {"scores": {k: [round(float(100 * v.mean()), 4), *(100 * v.mean(axis=0)).round(4).tolist()] for k, v in ok.items()}, "answers": answers}


def run(splits, save=None):
    names = sorted({r["ground_truth_product"].lower() for s in ("train", "test") for r in load(s)})  # the main list of the paper, 426 names
    rows = load("train")
    with Pool(10) as pool:
        prep = pool.map(_prep, list(zip(inputs(rows), gold(rows, "product"))), chunksize=400)
        clf = model("words").fit([p[0] for p in prep], gold(rows, "action"))
        out = {s: score(s, names=names, pool=pool, clf=clf) for s in splits}
    if save:
        Path(save).write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "dev":
        dev(sys.argv[2])
    elif sys.argv[1] == "check":
        run(["val_a"])
    elif sys.argv[1] == "final":
        run(["test", "val_b"], ROOT / "results/simple_method.json")
    print(round(time.time() - t), "s")
