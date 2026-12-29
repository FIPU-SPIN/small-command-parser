import random
from collections import Counter

import pytest

from data import TIERS, load_split
from typos import KINDS, damage, misspelled, other_typo, retext

ROW = {"id": "x1", "ground_truth_product": "beef brisket", "tier_0_clean": "Grab fourteen beef brisket.", "tier_1_lexical": "grb fourteen bf brskt pls"}


def test_damage_drops_only_vowels_and_always_at_least_one():
    rng = random.Random(0)
    for name in ("beef brisket", "tea", "aa batteries", "usb-c cable", "gluten-free bread"):
        for _ in range(300):
            out = damage(name, rng)
            assert out != name and len(out.split()) == len(name.split())
            for before, after in zip(name.split(), out.split()):
                left = iter(before)
                assert all(ch in left for ch in after)  # same letters, same order
                assert Counter(before) - Counter(after) == Counter({k: v for k, v in (Counter(before) - Counter(after)).items() if k in "aeiou"})
    assert all(damage("aa batteries", rng).startswith("aa ") for _ in range(100))  # short words stay
    assert damage("bbq", rng) == "bbq"  # nothing to drop


def test_damage_has_the_shares_seen_in_training():
    """Letters lost per damaged name, for all products together."""
    seen, made, rng = Counter(), Counter(), random.Random(1)
    rows = load_split("train")
    for r in rows:
        k, (i, clean) = len(r["ground_truth_product"].split()), place(r)
        name, now = " ".join(clean[i:i + k]), " ".join(r["tier_1_lexical"].lower().split()[i:i + k])
        if now != name and any(len(w) >= 4 for w in name.split()):
            seen[min(len(name) - len(now), 4)] += 1
            for _ in range(5):
                made[min(len(name) - len(damage(name, rng)), 4)] += 1
    for lost in range(1, 5):
        assert abs(seen[lost] / seen.total() - made[lost] / made.total()) < 0.025, (lost, seen, made)


def place(row):
    clean = row["tier_0_clean"].rstrip(".!?").lower().split()
    name = row["ground_truth_product"].lower().split()
    return next(i for i in range(len(clean)) if clean[i:i + len(name)] == name), clean


def test_retext_changes_only_the_product_words():
    assert retext(ROW, "oat milk") == "grb fourteen oat milk pls"
    for r in load_split("train")[::50]:
        name = r["ground_truth_product"].lower()
        i, _ = place(r)
        words, new = r["tier_1_lexical"].split(), retext(r, "zzz").split()
        assert new[:i] == words[:i] and new[i] == "zzz" and new[i + 1:] == words[i + len(name.split()):]


@pytest.mark.parametrize("kind", KINDS)
def test_other_typos_are_one_small_change_in_a_long_word(kind):
    rng = random.Random(2)
    for name in ("beef brisket", "tea", "aa batteries", "eggs"):
        for _ in range(200):
            out = other_typo(name, kind, rng)
            assert out != name and len(out) - len(name) == {"swapped": 0, "doubled": 1, "neighbour": 0, "consonant": -1}[kind]
            if name == "aa batteries":
                assert out.startswith("aa ")
            if kind == "swapped":
                assert sorted(out) == sorted(name)
            if kind == "neighbour":
                assert sum(a != b for a, b in zip(name, out)) == 1
            if kind == "consonant":
                assert Counter(name) - Counter(out) and not set(Counter(name) - Counter(out)) & set("aeiou -")


def test_arms_share_the_draws():
    rows, names = load_split("train"), [f"new name{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(500)]
    p = [misspelled(r, "P", 42, names) for r in rows]
    n = [misspelled(r, "N", 42, names) for r in rows]
    assert n == [misspelled(r, "N", 42, names) for r in rows] and n != [misspelled(r, "N", 43, names) for r in rows]
    assert [x[1] for x in p] == [r["ground_truth_product"] for r in rows]
    new = [x[1] in names for x in n]
    assert abs(sum(new) / len(rows) - 0.5) < 0.02
    assert all(a == b for a, b, is_new in zip(p, n, new) if not is_new)  # the other half is the same in P and N
    for made in (p, n):
        damaged = [product.lower() not in text for text, product in made]
        assert abs(sum(damaged) / len(rows) - 0.75) < 0.02
    same = [(a[1].lower() in a[0]) == (b[1] in b[0]) for a, b, is_new in zip(p, n, new) if is_new]
    assert sum(same) / len(same) > 0.99
