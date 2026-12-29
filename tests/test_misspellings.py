import json

import numpy as np
import pytest

import compare
import misspellings as m
from data import TIERS, load_split, truth


def tuned(a, p, n):
    """Scores per tier as the tuning runs give them; the other tiers are 99."""
    return {arm: [[99, x, 99, 99] for x in values] for arm, values in zip("APN", (a, p, n))}


def test_the_better_arm_wins_and_a_tie_goes_to_p():
    assert m.choose(tuned([91, 91, 91], [92, 93, 94], [93, 94, 95]))[0] == "N"
    assert m.choose(tuned([91, 91, 91], [95, 94, 93], [93, 94, 95]))[0] == "P"


def test_stop_rule_at_its_limits():
    assert m.choose(tuned([91, 91, 91], [91, 91, 91], [92, 92, 92]))[0] == "N"  # exactly 1 point is enough
    winner, why = m.choose(tuned([91, 91, 91], [91, 91, 91], [91.9, 91.9, 91.9]))
    assert winner is None and "0.90" in why
    scores = tuned([91] * 3, [91] * 3, [95] * 3)
    scores["N"] = [[98.5, 95, 98.5, 98.5]] * 3
    assert m.choose(scores)[0] == "N"  # exactly 0.5 lost
    scores["N"] = [[98.4, 95, 98.4, 98.4]] * 3
    assert m.choose(scores)[0] is None


def test_each_rule_alone_blocks_a_claim():
    good = [3.0, 3.5, 2.5, 3.2, 2.8]
    assert m.outcome(0.01, good) == "claimed" == m.outcome(0.01, [-d for d in good])
    assert m.outcome(0.06, good) == "same direction, not confirmed"
    assert m.outcome(0.01, [3.0, 3.5, -0.1, 3.2, 2.8]) == "no clear difference"
    assert m.outcome(0.01, [9.0, 0.2, 0.1, 0.3, 0.2]) == "same direction, not confirmed"  # the interval includes zero


def test_lookup_prefers_the_exact_and_longest_name():
    names = ["milk", "almond milk", "oat milk", "rosemary sprigs", "plums", "plates"]
    assert m.look_up("Add 2 almond milk, please.", names) == "almond milk"
    assert m.look_up("place 30 rsmary sprgs pls", names) == "rosemary sprigs"
    assert m.look_up("rm 4 plts rn", names) == "plates"


ROWS = {s: load_split(s)[::20] for s in ("test", "val_b", "test_typos", "train")}


@pytest.fixture
def results(tmp_path, monkeypatch):
    """Made-up answers for every run the report needs. N is much better on misspelled commands."""
    for module in (m, compare):
        monkeypatch.setattr(module, "load_split", lambda s: ROWS[s])
    monkeypatch.setattr(m, "new_names", lambda: ["sea salt", "chafing dish"])
    rng = np.random.default_rng(0)
    for run, split in m.needed("N"):
        out = tmp_path / "results" / f"check-{run}-{split}"
        out.mkdir(parents=True)
        chance = 0.95 if "-N-" in run or "teacher" in run else 0.5
        with open(out / "outputs.jsonl", "w") as f:
            for r in ROWS[split]:
                for t in TIERS:
                    right = bool(rng.random() < (chance if t == TIERS[1] or split == "test_typos" else 0.99))
                    answer = truth(r) if right else {**truth(r), "product": "wrong"}
                    f.write(json.dumps({"id": r["id"], "tier": t, "text": json.dumps(answer), "correct": right, "valid": True}) + "\n")
    return tmp_path


def test_report_on_made_up_results(results):
    text = m.report("N", results)
    claims = [line for line in text.splitlines() if line.startswith("| ") and " minus " in line][:4]
    assert ["0.8b-N minus 0.8b-A", "0.8b-N minus 0.8b-P", "2b-N minus 2b-A", "270m-N minus 270m-A"] == [c.split("|")[1].strip() for c in claims]
    assert all("claimed" in c for c in claims)
    for part in ("Other typos", "Against the fine-tuned 9B", "share a word", "List lookup", "Familiar products", "Teachers"):
        assert part in text, part


def test_a_missing_seed_is_named(results):
    (results / "results/check-2b-A-s46-test/outputs.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="check-2b-A-s46-test"):
        m.report("N", results)


def test_needed_scores():
    need = m.needed("N")
    assert len(need) == len(set(need))
    assert {s for r, s in need if r == "0.8b-B-s49"} == {"test", "val_b", "test_typos"} == {s for r, s in need if r == "9b-N-s44"}
    assert ("0.8b-P-s49", "test") in need and ("2b-P-s42", "test") not in need
