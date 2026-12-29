import json

import pytest

from data import read_raw
from names import CATEGORIES, clean_names, close, held_products, pick


@pytest.mark.parametrize("a,b", [("almond milk", "almond milk"), ("almond milks", "almond milk"), ("milk almond", "almond milk"),
                                 ("almnd milk", "almond milk"), ("cherries", "cherry"), ("radishes", "radish"), ("tomatoes", "tomato"),
                                 ("almond-milk", "almond milk"), ("avocado oil", "avocado"), ("mouse", "wireless mouse")])
def test_names_that_are_too_close(a, b):
    assert close(a, b) and close(b, a)


@pytest.mark.parametrize("a,b", [("oat milk", "almond milk"), ("scarf", "scale"), ("eggplant", "eggs"), ("rice", "licorice")])
def test_names_that_may_stay(a, b):
    assert not close(a, b)


def test_every_product_of_every_file_is_held():
    products = held_products()
    for name in ("train", "validation", "test"):
        assert {r["ground_truth_product"].lower() for r in read_raw(name)} <= products


def test_planted_products_are_removed_and_counted():
    test = sorted({r["ground_truth_product"].lower() for r in read_raw("test")})
    two = next(p for p in test if len(p.split()) == 2 and len(p) > 9)
    planted = [two, two + "s", " ".join(reversed(two.split())), two[:3] + two[4:]]
    lines = planted + ["quince paste", "quince pastes", "Quince Jam", "500 g flour", "a b c d", "quince paste", "xylophone mallet"]
    kept, removed = clean_names(lines, held_products())
    assert kept == ["quince paste", "xylophone mallet"]
    assert removed == {"format": 3, "duplicate": 2, "known product": 4}


def test_list_numbers_and_bullets_are_not_part_of_a_name():
    assert clean_names(["1. quince paste", "- xylophone mallet", "* chafing dish."], set())[0] == ["quince paste", "xylophone mallet", "chafing dish"]


def test_too_few_names_stop_the_job():
    with pytest.raises(RuntimeError, match="only 999"):
        pick([str(i) for i in range(999)], 1000)
    names = [str(i) for i in range(1500)]
    assert len(set(pick(names, 1000))) == 1000 and pick(names, 1000) == pick(names[::-1], 1000)


def test_categories_are_different():
    assert len(set(CATEGORIES)) == len(CATEGORIES) >= 25
