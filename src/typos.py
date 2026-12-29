"""Misspelled product names. The rules are fixed in docs/rules.md.

damage() is the rule of the dataset, fitted on training text: a word of four or more letters is chosen with probability 0.25,
then each of its vowels is dropped with probability 0.48. other_typo() makes kinds of mistakes the dataset never has.
"""
import random
import re

WORD_CHOSEN, VOWEL_DROPPED = 0.25, 0.48
DAMAGED, NEW = 0.75, 0.5  # arms P and N: share of names that is damaged, arm N: share that is new
VOWELS = "aeiou"
KINDS = ("swapped", "doubled", "neighbour", "consonant")
KEYBOARD = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
NEIGHBOURS = {ch: [row[j] for j in (i - 1, i + 1) if 0 <= j < len(row)] for row in KEYBOARD for i, ch in enumerate(row)}


def _long(words, usable):
    """Positions of the words that may change: usable ones of four or more letters, or shorter ones if there are none."""
    for size in (4, 1):
        found = [i for i, w in enumerate(words) if len(w) >= size and usable(w)]
        if found:
            return found
    return []


def damage(name, rng):
    """The name with the dataset's kind of misspelling, at least one letter gone. Unchanged only if it has no vowel."""
    words = name.split()
    places = _long(words, lambda w: len(w) > 1 and any(ch in VOWELS for ch in w))
    if not places:
        return name
    while True:
        out = list(words)
        for i in places:
            if rng.random() < WORD_CHOSEN:
                out[i] = "".join(ch for ch in words[i] if ch not in VOWELS or rng.random() >= VOWEL_DROPPED)
        if out != words and all(out):
            return " ".join(out)


def _changes(word, kind):
    """All words that one mistake of this kind can make of a word."""
    n = range(len(word))
    if kind == "swapped":
        made = [word[:i] + word[i + 1] + word[i] + word[i + 2:] for i in n[:-1] if word[i:i + 2].isalpha()]
    elif kind == "doubled":
        made = [word[:i] + word[i] + word[i:] for i in n if word[i].isalpha()]
    elif kind == "neighbour":
        made = [word[:i] + key + word[i + 1:] for i in n for key in NEIGHBOURS.get(word[i], ())]
    else:
        made = [word[:i] + word[i + 1:] for i in n if word[i].isalpha() and word[i] not in VOWELS]
    return [m for m in made if m and m != word]


def other_typo(name, kind, rng):
    """One mistake of the given kind in one word of the name."""
    words = name.split()
    places = _long(words, lambda w: bool(_changes(w, kind)))
    if places:
        i = rng.choice(places)
        words[i] = rng.choice(_changes(words[i], kind))
    return " ".join(words)


def retext(row, name):
    """The row's misspelled command with another text in place of the product. All other words stay as they are."""
    clean = re.sub(r"[.!?]+$", "", row["tier_0_clean"]).lower().split()
    words, product = row["tier_1_lexical"].split(), row["ground_truth_product"].lower().split()
    at = next(i for i in range(len(clean)) if clean[i:i + len(product)] == product)
    return " ".join(words[:at] + [name] + words[at + len(product):])


def misspelled(row, arm, seed, new_names):
    """(command, product) for the misspelled tier of arm P (own name) or N (half of the names are new).

    Both arms use the same draws, so a command that keeps its own name is the same in both.
    """
    rng = random.Random(f"{seed}-{row['id']}")
    damaged, new, pick = rng.random() < DAMAGED, rng.random() < NEW, rng.random()
    product = row["ground_truth_product"]
    if arm == "N" and new:
        product = new_names[int(pick * len(new_names))]
    name = product.lower()
    return retext(row, damage(name, random.Random(f"{seed}-{row['id']}-damage")) if damaged else name), product
