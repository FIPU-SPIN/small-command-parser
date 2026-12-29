import json

import numpy as np
import pytest

from compare import MAIN_CLAIMS, claim, compare, verdict
from data import TIERS, load_split

ROWS = load_split("tune")


def save(root, run, correct, rows=ROWS):
    folder = root / f"results/check-{run}-tune"
    folder.mkdir(parents=True)
    with open(folder / "outputs.jsonl", "w") as f:
        for row, line in zip(rows, correct):
            for tier, ok in zip(TIERS, line):
                f.write(json.dumps({"id": row["id"], "tier": tier, "correct": bool(ok)}) + "\n")


def results(root, share_a=0.95, share_b=0.80, seeds=(42, 43, 44)):
    rng = np.random.default_rng(0)
    for seed in seeds:
        save(root, f"x-A-s{seed}", rng.random((len(ROWS), 4)) < share_a)
        save(root, f"x-B-s{seed}", rng.random((len(ROWS), 4)) < share_b)


def test_compare_reports_points_for_every_seed_and_tier(tmp_path):
    results(tmp_path)
    r = compare("x-A", "x-B", "tune", tmp_path)
    assert r["diff"] == pytest.approx(15, abs=2) and r["lo"] < r["diff"] < r["hi"] and r["p"] < 0.001
    assert r["per_seed"][0] == pytest.approx(r["diff"]) and len(r["per_seed"]) == 3
    assert set(r["tiers"]) == set(TIERS) and all(t["diff"] == pytest.approx(15, abs=5) for t in r["tiers"].values())
    back = compare("x-B", "x-A", "tune", tmp_path)
    assert back["diff"] == pytest.approx(-r["diff"])


def test_compare_refuses_different_commands(tmp_path):
    results(tmp_path, seeds=(43, 44))
    good = np.ones((len(ROWS), 4), bool)
    save(tmp_path, "x-A-s42", good)
    save(tmp_path, "x-B-s42", good, rows=ROWS[::-1])
    with pytest.raises(ValueError, match="same commands"):
        compare("x-A", "x-B", "tune", tmp_path)


def test_compare_names_a_missing_seed(tmp_path):
    results(tmp_path, seeds=(42, 43))
    with pytest.raises(FileNotFoundError, match="x-A-s44"):
        compare("x-A", "x-B", "tune", tmp_path)


def test_claim_needs_a_significant_first_seed_and_the_same_sign_in_all_three():
    assert claim(p=0.01, per_seed=[1.0, 0.4, 0.2]) and not claim(p=0.01, per_seed=[1.0, 0.4, -0.1])
    assert claim(p=0.01, per_seed=[-1.0, -0.4, -0.2]) and not claim(p=0.2, per_seed=[1.0, 0.4, 0.2])


def test_matches_and_breaks_follow_the_design():
    assert verdict(diff=-1.0, lo=-1.9) == "matches" and verdict(diff=-1.0, lo=-2.1) == "between"
    assert verdict(diff=-5.1, lo=-7.0) == "breaks" and verdict(diff=-4.9, lo=-7.0) == "between"


def test_the_eight_main_claims():
    assert MAIN_CLAIMS == [
        ("H1", "2b-B", "2b-A"), ("H1", "0.8b-B", "0.8b-A"),
        ("H4", "2b-A", "2b-lora"), ("H4", "0.8b-A", "0.8b-lora"), ("H4", "270m-A", "270m-lora"),
        ("H5", "2b-D", "2b-C"), ("H5", "0.8b-D", "0.8b-C"), ("H5", "270m-D", "270m-C")]


def test_the_whole_report_can_be_made(tmp_path):
    from compare import TEACHER, UNTRAINED, report
    from main_runs import run_names
    metrics = json.dumps({"valid_json": 1.0, "tier1_copied": None, "tier3_wrong_quantity": 0.1})
    good, rng = np.ones((len(ROWS), 4), bool), np.random.default_rng(0)
    for run in run_names() + [f"{TEACHER}-s{s}" for s in (42, 43, 44)]:
        save(tmp_path, run, good if "-A-" in run else rng.random((len(ROWS), 4)) < 0.9)
    for name in UNTRAINED:
        save(tmp_path, name, good)
        (tmp_path / f"results/check-{name}-tune").rename(tmp_path / f"results/baseline-{name}-few_shot-tune")
    for folder in (tmp_path / "results").iterdir():
        (folder / "metrics.json").write_text(metrics)
        (folder / "run.json").write_text('{"file_mb": 100.0}')
    text = report(tmp_path, main="tune", familiar="tune")
    assert text.count("| yes |") == 5  # the two H1 and three H4 comparisons involve A, which is always right
    assert text.count("| matches |") == 6 and "Qwen4-35B-A3B-Q4_K_M, few-shot" in text
