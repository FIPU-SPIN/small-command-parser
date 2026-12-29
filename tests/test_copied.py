import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import copied as m
from data import TIERS

ROW = {"id": "a", "ground_truth_action": "add", "ground_truth_product": "beef brisket", "ground_truth_quantity": 4, "tier_0_clean": "Add 4 beef brisket.",
       "tier_1_lexical": "grb 4 bf brskt pls", "tier_2_conversational": "4 beef brisket", "tier_3_cognitive": "4 beef brisket", "tier_3_wrong_quantity": 9}


def _accepts(product, action="add", quantity=4, tier=TIERS[1], row=ROW):
    return m.accepted(row, tier, json.dumps({"action": action, "product": product, "quantity": quantity}))


def test_a_copied_whole_name_is_accepted():
    assert _accepts("bf brskt") and _accepts("BF  Brskt")


@pytest.mark.parametrize("wrong", [dict(product="brskt"), dict(product="beef brskt"), dict(product="bf brskt", action="remove"), dict(product="bf brskt", quantity=9)])
def test_everything_else_stays_wrong(wrong):
    assert not _accepts(**wrong)


def test_only_misspelled_commands_with_a_damaged_name():
    assert not _accepts("4 beef", tier=TIERS[0])
    assert not _accepts("grb 4", row={**ROW, "tier_1_lexical": "grb 4 beef brisket"})
    assert not m.accepted(ROW, TIERS[1], "no json")


def test_both_scores(tmp_path):
    from evaluate import judge
    texts = ['{"action":"add","product":"beef brisket","quantity":4}', '{"action":"add","product":"bf brskt","quantity":4}',
             '{"action":"add","product":"beef","quantity":4}', "x"]
    lines = [{"id": "a", "tier": t, "text": x, **judge(ROW, t, x)} for t, x in zip(TIERS, texts)]
    (tmp_path / "outputs.jsonl").write_text("\n".join(map(json.dumps, lines)))
    strict, lenient = m.both(tmp_path, [ROW])
    assert strict.tolist() == [[True, False, False, False]] and lenient.tolist() == [[True, True, False, False]]
    with pytest.raises(ValueError):
        m.both(tmp_path, [{**ROW, "id": "b"}])
