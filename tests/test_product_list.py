import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import product_list as m
from data import TIERS, load_split, saved_lines, truth
from names import _same


def test_the_three_lists():
    lists = m.lists()
    main = set(lists["Dataset"])
    assert {k: len(v) for k, v in lists.items()} == {"Dataset": 426, "Longer": 1426, "Harder": 1426}
    assert all(main < set(lists[k]) for k in ("Longer", "Harder"))
    assert lists == m.lists()  # always the same draw


def test_harder_names_share_words_but_are_no_product():
    lists = m.lists()
    main = lists["Dataset"]
    words = {w for n in main for w in n.split()}
    for name in set(lists["Harder"]) - set(main):
        assert set(name.split()) <= words
        assert not any(_same(name, p) for p in main), name


ROWS = [{"id": "a", "ground_truth_action": "add", "ground_truth_product": "plates", "ground_truth_quantity": 4,
         "tier_0_clean": "Add 4 plates.", "tier_1_lexical": "add 4 plts", "tier_2_conversational": "um, 4 plates", "tier_3_cognitive": "4 plates"}]


def _run(tmp_path, answers):
    lines = [{"id": "a", "tier": t, "valid": True, "correct": all(x), "action": x[0], "product": x[1], "quantity": x[2]} for t, x in zip(TIERS, answers)]
    (tmp_path / "outputs.jsonl").write_text("\n".join(map(json.dumps, lines)))
    return tmp_path


def test_the_list_repairs_the_product_only(tmp_path):
    run = _run(tmp_path, [(1, 1, 1), (1, 0, 1), (0, 0, 1), (1, 0, 0)])
    parts = m.read_parts(run, ROWS)
    alone, listed = m.right(parts), m.right(parts, m.product_found(ROWS, ["plates", "plums"]))
    assert alone.tolist() == [[True, False, False, False]]
    assert listed.tolist() == [[True, True, False, False]]  # a wrong action or quantity stays wrong


def test_a_wrong_name_from_the_list_does_harm(tmp_path):
    parts = m.read_parts(_run(tmp_path, [(1, 1, 1)] * 4), ROWS)
    assert not m.right(parts, m.product_found(ROWS, ["plums"])).any()


def test_answers_for_other_commands_are_refused(tmp_path):
    with pytest.raises(ValueError):
        m.read_parts(_run(tmp_path, [(1, 1, 1)] * 4), [{**ROWS[0], "id": "b"}])


def test_same_as_judging_the_repaired_answer():
    """The short way (flags of the saved answers) equals writing the name into the answer and judging it again. Tuning data."""
    from evaluate import judge
    from misspellings import _with_product, look_up
    rows, names = load_split("tune"), m.lists()["Dataset"]
    run = m.ROOT / "results/tune-0.8b-A-s44/epoch0"
    fast = m.right(m.read_parts(run, rows), m.product_found(rows, names))
    texts = [json.loads(x)["text"] for x in saved_lines(run / "outputs.jsonl")]
    slow = [judge(rows[i // 4], TIERS[i % 4], _with_product(t, look_up(rows[i // 4][TIERS[i % 4]], names)))["correct"] for i, t in enumerate(texts)]
    assert np.array_equal(fast.ravel(), slow)


def test_smallest_file_within_the_limit():
    files = {"big": 900, "mid": 500, "small": 100}
    assert m.smallest(files, {"big": -1.0, "mid": -5.0, "small": -5.1}) == "mid"
    assert m.smallest(files, {"big": -9.0, "mid": -9.0, "small": -9.0}) is None
