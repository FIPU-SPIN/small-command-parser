"""Arms A, P and N in training, the splits with other typos, and the runs and lock of the misspellings experiment."""
import json
import re
from collections import Counter
from functools import lru_cache

import pytest
from transformers import AutoTokenizer

import train
from data import ROOT, TIERS, answer_text, load_split, training_example, truth
from main_runs import (WINNER, check_lock, extra_names, make_configs, misspelling_configs, misspelling_names, run_names, tuning_configs,
                       tuning_names)
from train import Settings, build_examples, check_settings, commands_and_answers

FROZEN = json.loads((ROOT / "configs/frozen.json").read_text(encoding="utf-8"))
NAMES = [f"gadget {a}{b}{c}" for a in "bcdfghjklm" for b in "aeiou" for c in "bcdfghjklmnpqrstvwxy"]


@pytest.fixture(autouse=True)
def names(monkeypatch):
    monkeypatch.setattr(train, "new_names", lambda: NAMES)


def settings(text, split="train", seed=42):
    return Settings(model="Qwen/Qwen3.5-0.8B", mode="full", lr=1e-6, seed=seed, train_split=split, text=text)


@lru_cache
def made(text, split="train", seed=42):
    return commands_and_answers(settings(text, split, seed))


def test_arm_a_gives_exactly_the_examples_of_before():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    s = settings("A")
    s.limit = 50
    rows = load_split("train")[:50]
    assert build_examples(tok, s) == [training_example(tok, "minimal", r[t], answer_text(truth(r))) for r in rows for t in TIERS]
    assert made("A") == [(r[t], answer_text(truth(r))) for r in load_split("train") for t in TIERS]


@pytest.mark.parametrize("text", ["P", "N"])
def test_only_the_misspelled_tier_changes(text):
    a, b = made("A"), made(text)
    assert len(b) == 38_400
    changed = Counter(i % 4 for i, (x, y) in enumerate(zip(a, b)) if x != y)
    assert set(changed) == {1} and changed[1] > 7000


def test_labels_follow_the_names():
    for (_, before), (_, p), (_, n) in zip(made("A")[1::4], made("P")[1::4], made("N")[1::4]):
        before, p, n = json.loads(before), json.loads(p), json.loads(n)
        assert p == before and (n["action"], n["quantity"]) == (before["action"], before["quantity"])
        assert n["product"] == before["product"] or n["product"] in NAMES
    new = sum(json.loads(n)["product"] in NAMES for _, n in made("N")[1::4])
    assert abs(new / 9600 - 0.5) < 0.02


@pytest.mark.parametrize("text", ["P", "N"])
def test_tuning_runs_never_see_a_tuning_product(text):
    held = {truth(r)["product"].lower() for r in load_split("tune")}
    assert not held & {json.loads(answer)["product"].lower() for _, answer in made(text, "tune_train")}


def test_other_seeds_get_other_texts():
    assert made("P", seed=43) != made("P") and made("P", seed=43)[0::4] == made("P")[0::4]


def test_only_labels_can_be_combined_with_new_text():
    with pytest.raises(ValueError, match="text"):
        check_settings(Settings(model="m", mode="full", lr=1e-6, seed=1, text="X"))
    with pytest.raises(ValueError, match="target A"):
        check_settings(Settings(model="m", mode="full", lr=1e-6, seed=1, text="N", target="C", teacher_answers="x"))
    with pytest.raises(ValueError, match="test set"):
        check_settings(Settings(model="m", mode="full", lr=1e-6, seed=1, select_split="test_typos"))


@pytest.mark.parametrize("split", ["test", "tune"])
def test_other_typos_split(split):
    rows, typos = load_split(split), load_split(f"{split}_typos")
    assert typos == load_split(f"{split}_typos") and [r["id"] for r in typos] == [r["id"] for r in rows]
    for r, t in zip(rows, typos):
        assert truth(r) == truth(t) and "tier_3_wrong_quantity" not in t
        clean = r["tier_0_clean"].rstrip(".!?").lower()
        assert not any(re.search(rf"(?<![\w-]){re.escape(r['ground_truth_product'].lower())}(?![\w-])", t[x]) for x in TIERS)
        assert all(t[x] != clean and abs(len(t[x]) - len(clean)) <= 1 for x in TIERS)
    assert any("," in r["tier_0_clean"] for r in load_split("test"))  # a product may be followed by a comma


def test_tuning_runs():
    configs = {c["run"]: c for c in tuning_configs(FROZEN)}
    assert list(configs) == tuning_names() and len(configs) == 8 and "tune-0.8b-A-s42" not in configs
    first = json.loads((ROOT / "configs/tune-0.8b-A-1epoch.json").read_text(encoding="utf-8"))
    for name, c in configs.items():
        s, old = Settings(**c), Settings(**first)
        assert name == f"tune-0.8b-{s.text}-s{s.seed}" and (s.train_split, s.select_split) == ("tune_train", "tune")
        old.run, old.seed, old.text = s.run, s.seed, s.text
        assert s == old  # nothing else differs from the run that exists


@pytest.mark.parametrize("winner", ["P", "N"])
def test_main_runs(winner):
    configs = {c["run"]: c for c in misspelling_configs(FROZEN, winner)}
    assert list(configs) == misspelling_names(winner) and len(configs) == 33
    assert Counter(n.rsplit("-s", 1)[0] for n in configs) == {
        "0.8b-P": 8, "0.8b-N": 8, f"2b-{winner}": 5, "2b-A": 2, f"270m-{winner}": 5, "270m-A": 2, f"9b-{winner}": 3}
    before = {c["run"].rsplit("-s", 1)[0]: c for c in make_configs(FROZEN)}
    before["9b-A"] = json.loads((ROOT / "configs/teacher-9b-lora-lr2e-5-s42.json").read_text(encoding="utf-8"))
    for name, c in configs.items():
        s = Settings(**c)
        old = Settings(**before[name.split("-")[0] + "-A"])
        assert name.split("-")[1] == s.text and name.endswith(f"-s{s.seed}")
        old.run, old.seed, old.text = s.run, s.seed, s.text
        assert s == old
    assert not set(configs) & {*run_names(), *extra_names()}


@pytest.mark.parametrize("split", ["test", "val_b", "test_typos"])
def test_lock_waits_for_the_new_runs(split, tmp_path):
    def finish(names):
        for name in names:
            (tmp_path / "results" / name).mkdir(parents=True)
            (tmp_path / "results" / name / "summary.json").write_text("{}")
    finish(run_names() + extra_names())
    with pytest.raises(PermissionError, match="winner"):
        check_lock(split, tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / WINNER).write_text('{"winner": "N"}')
    finish(misspelling_names("N")[1:])
    with pytest.raises(PermissionError, match=misspelling_names("N")[0]):
        check_lock(split, tmp_path)
    finish(misspelling_names("N")[:1])
    check_lock(split, tmp_path)


def test_a_stopped_experiment_opens_the_old_lock_again(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / WINNER).write_text('{"winner": null}')
    for name in run_names() + extra_names():
        (tmp_path / "results" / name).mkdir(parents=True)
        (tmp_path / "results" / name / "summary.json").write_text("{}")
    check_lock("test", tmp_path)
