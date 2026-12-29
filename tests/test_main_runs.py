import json
from collections import Counter

import pytest

from data import ROOT
from main_runs import WINNER, check_lock, extra_names, make_configs, missing, run_names, write_configs
from train import Settings, check_settings

FROZEN = json.loads((ROOT / "configs/frozen.json").read_text(encoding="utf-8"))
FROZEN.setdefault("students_lora", {m: {"mode": "lora", "lr": 6e-5, "epochs": 1, "batch": 16, "weight_decay": 0.01}
                                    for m in FROZEN["students_full"]})


def test_there_are_42_runs_with_the_frozen_settings():
    configs = make_configs(FROZEN)
    assert len(configs) == 42 and len({c["run"] for c in configs}) == 42
    count = Counter(c["run"].split("-")[1] for c in configs)
    assert count == {"A": 9, "B": 6, "C": 9, "D": 9, "lora": 9}
    for c in configs:
        kind = "students_lora" if c["mode"] == "lora" else "students_full"
        assert all(c[k] == v for k, v in FROZEN[kind][c["model"]].items())
        assert c["train_split"] == "train" and c["select_split"] == "val_a" and c["epochs"] == 1
        assert c["run"].endswith(f"-s{c['seed']}")
        assert Settings(**c).target == ("A" if c["mode"] == "lora" else c["run"].split("-")[1])
    assert [c["seed"] for c in configs] == sorted(c["seed"] for c in configs)  # seed 42 runs first


def test_gemma_never_gets_probabilities():
    assert not [c for c in make_configs(FROZEN) if "gemma" in c["model"] and c["target"] == "B"]


def test_each_target_uses_its_own_teacher_file():
    for c in make_configs(FROZEN):
        assert ("teacher_cache" in c) == (c["target"] == "B")
        assert c.get("teacher_cache", "").endswith("five-teachers-train.safetensors") == (c["target"] == "B")
        assert ("teacher_answers" in c) == (c["target"] in "CD")
        if c["target"] in "CD":
            assert ("Qwen4" in c["teacher_answers"]) == (c["target"] == "D") and any(ROOT.glob(c["teacher_answers"] + "*"))
            check_settings(Settings(**c))
        if c["target"] == "B":
            assert (c["temperature"], c["mix"]) == (1.0, 0.9)


def test_configs_need_the_lora_settings_and_are_never_overwritten(tmp_path):
    with pytest.raises(ValueError, match="students_lora"):
        make_configs({k: v for k, v in FROZEN.items() if k != "students_lora"})
    write_configs(make_configs(FROZEN), tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 42
    with pytest.raises(FileExistsError):
        write_configs(make_configs(FROZEN), tmp_path)


def finish(root, names):
    for name in names:
        (root / "results" / name).mkdir(parents=True)
        (root / "results" / name / "summary.json").write_text("{}")


def test_check_names_the_runs_that_are_not_finished(tmp_path):
    assert len(missing(tmp_path)) == 42
    finish(tmp_path, run_names()[1:])
    assert missing(tmp_path) == run_names()[:1]


@pytest.mark.parametrize("split", ["test", "val_b"])
def test_test_sets_stay_locked_until_every_run_is_finished(split, tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / WINNER).write_text('{"winner": null}')  # the misspellings runs have their own test
    finish(tmp_path, run_names()[1:])
    with pytest.raises(PermissionError, match=run_names()[0]):
        check_lock(split, tmp_path)
    check_lock("val_a", tmp_path)
    finish(tmp_path, run_names()[:1] + extra_names()[1:])
    with pytest.raises(PermissionError, match=extra_names()[0]):  # the extra seeds are scored together too
        check_lock(split, tmp_path)
    finish(tmp_path, extra_names()[:1])
    check_lock(split, tmp_path)


def test_extra_seeds_differ_from_seed_42_only_in_the_seed():
    extra = {c["run"]: c for c in make_configs(FROZEN, extra=True)}
    assert list(extra) == extra_names() and len(extra) == 10
    first = {c["run"]: c for c in make_configs(FROZEN)}
    for target in "AB":
        for seed in (45, 46, 47, 48, 49):
            name = f"0.8b-{target}-s{seed}"
            assert extra[name] == {**first[f"0.8b-{target}-s42"], "run": name, "seed": seed}


@pytest.mark.parametrize("split", ["test", "val_b"])
def test_training_can_never_select_on_a_test_set(split):
    with pytest.raises(ValueError, match="test set"):
        check_settings(Settings(model="m", mode="full", lr=1e-6, seed=1, select_split=split))
