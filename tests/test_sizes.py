import json

import numpy as np
import pytest

from compare import TEACHER
from data import TIERS, load_split
from main_runs import EXTRA_SEEDS, SEEDS
from quantize import formats, name
from sizes import MODELS, PAIRS, at_same_size, h3_claim, outcome, report

ROWS = load_split("tune")
MB = {TEACHER: (17921, 9517, 5670, 4000, 3694), "2b": (3776, 2001, 1274, 950), "0.8b": (1517, 801, 524, 394), "270m": (543, 285, 247, 231)}
SHARE = {TEACHER: 0.97, "2b": 0.94, "0.8b": 0.90, "270m": 0.81}


def test_the_larger_model_never_gets_a_larger_file():
    teacher = {"Q8_0": 9517, "Q4_K_M": 5670, "IQ3_XXS": 4000, "IQ2_M": 3694}
    assert at_same_size(teacher, 3776) == "IQ2_M"
    assert at_same_size({"Q8_0": 2001, "Q4_K_M": 1274, "IQ3_XXS": 950}, 1517) == "Q4_K_M"


def test_no_format_fits():
    with pytest.raises(ValueError, match="100"):
        at_same_size({"Q8_0": 2001, "IQ3_XXS": 950}, 100)


def test_claim_needs_all_three_conditions():
    assert h3_claim(0.01, [4, 1, 3], 0.5, 5) and h3_claim(0.01, [-4, -1, -3], -5, -0.5)
    assert not h3_claim(0.20, [4, 1, 3], 0.5, 5)
    assert not h3_claim(0.01, [4, -1, 3], 0.5, 5)
    assert not h3_claim(0.01, [4, 1, 3], -0.5, 6)


def test_outcome_uses_the_words_fixed_in_the_plan():
    assert outcome(0.01, [4, 1, 3], 0.5, 5) == "claimed: larger model"
    assert outcome(0.01, [-4, -1, -3], -5, -0.5) == "claimed: smaller model"
    assert outcome(0.01, [4, 1, 3], -0.5, 6) == "same direction (larger model), not confirmed"
    assert outcome(0.01, [4, -1, 3], -0.5, 6) == "not confirmed, the sign changes between seeds"


def test_pairs_and_models_are_the_planned_ones():
    assert PAIRS == [(TEACHER, "2b-A"), ("2b-A", "0.8b-A"), ("0.8b-A", "270m-A")]
    assert MODELS == [TEACHER, "2b-A", "2b-B", "0.8b-A", "0.8b-B", "270m-A"]


@pytest.fixture
def scored(tmp_path):
    rng = np.random.default_rng(0)

    def save(run, share, mb):
        folder = tmp_path / f"results/check-{run}-tune"
        folder.mkdir(parents=True)
        right = rng.random((len(ROWS), 4)) < share
        (folder / "outputs.jsonl").write_text("".join(
            json.dumps({"id": r["id"], "tier": t, "correct": bool(ok)}) + "\n" for r, line in zip(ROWS, right) for t, ok in zip(TIERS, line)))
        (folder / "run.json").write_text(json.dumps({"file_mb": mb}))
    for model in MODELS:
        key = model if model == TEACHER else model.rsplit("-", 1)[0]
        for seed in SEEDS:
            run = f"{model}-s{seed}"
            save(run, SHARE[key], MB[key][0])
            for fmt, mb in zip(formats(run), MB[key][1:]):
                save(name(run, fmt), SHARE[key], mb)
    for seed in EXTRA_SEEDS:
        save(f"0.8b-A-s{seed}", SHARE["0.8b"], MB["0.8b"][0])
    return tmp_path


def test_report_holds_the_three_pairs(scored):
    text = report(scored, main="tune", familiar="tune")
    assert text.count("claimed: larger model") == 3
    assert "9B, IQ2_M (3694 MB)" in text and "2B, Q4_K_M (1274 MB)" in text and "0.8B, Q4_K_M (524 MB)" in text


def test_report_names_a_missing_run(scored):
    (scored / "results/check-2b-A-Q4_K_M-s43-tune/outputs.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="2b-A-Q4_K_M-s43"):
        report(scored, main="tune", familiar="tune")
