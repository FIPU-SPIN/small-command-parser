import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import missing_products as m
from data import TIERS

NAMES = ["milk", "almond milk", "plates", "plums"]
ROW = {"id": "a", "ground_truth_action": "add", "ground_truth_product": "almond milk", "ground_truth_quantity": 2, "tier_0_clean": "Add 2 almond milk.",
       "tier_1_lexical": "add 2 almnd mlk", "tier_2_conversational": "2 almond milk", "tier_3_cognitive": "2 almond milk"}


def test_the_own_product_is_taken_off_the_list():
    with_it, without = m.matches([ROW], NAMES)
    assert [x[0] for x in with_it] == ["almond milk"] * 4
    assert without[0] == ("milk", 1.0)  # a related name fits perfectly: fit alone cannot notice this
    assert all(x[0] != "almond milk" for x in without)


def test_agreement_notices_a_related_name():
    signal = m.signals([("milk", 1.0), ("almond milk", 0.9)], ["almond milk", "almond milk"])
    assert signal["fit"].tolist() == [1.0, 0.9]
    assert signal["agreement"][0] < 0.6 and signal["agreement"][1] == 1.0
    assert signal["smaller"][0] == signal["agreement"][0] and signal["larger"][0] == 1.0
    assert signal["mean"][0] == pytest.approx((1 + signal["agreement"][0]) / 2)


def test_no_product_from_the_model_means_no_agreement():
    assert m.signals([("milk", 1.0)], [""])["agreement"].tolist() == [0.0]


def _case(on, off, right=None):
    on, off = np.array(on, float), np.array(off, float)
    return {"on": {k: on for k in m.SIGNALS}, "off": {k: off for k in m.SIGNALS}, "right": np.ones(len(on), bool) if right is None else np.array(right)}


def test_false_alarms_count_only_products_found_correctly():
    case = _case([0.9, 0.3, 0.3, 0.9], [0.2, 0.9, 0.2, 0.2], [True, True, False, True])
    assert m.false_alarms(case, "fit", 0.5) == 25.0
    assert m.noticed(case, "fit", 0.5) == 75.0


def test_choice_takes_the_highest_cut_off_within_one_percent():
    on = [1.0] * 98 + [0.605, 0.405]
    case = _case(on, [0.5] * 50 + [0.7] * 50)
    signal, cut, _ = m.choose([[case], [case]])
    assert (signal, cut) == ("fit", 0.6)  # at 0.61 two of 100 are false alarms; all signals tie, so the first one
    strict = _case([1.0] * 97 + [0.3] * 3, [0.5] * 100)
    assert m.choose([[case], [strict]])[1] == 0.3  # both lists must stay within the limit


def test_test_data_needs_the_frozen_choice(tmp_path):
    with pytest.raises(PermissionError, match="frozen_missing"):
        m.read_choice(tmp_path)
