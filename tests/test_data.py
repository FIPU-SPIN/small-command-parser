import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from data import TIERS, answer_text, load_split, render_ids, training_example, truth

COMMAND = "grb fourteen bf brskt pls"
ANSWER = '{"action":"add","product":"beef brisket","quantity":14}'
STUDENTS = [("Qwen/Qwen3.5-0.8B", "<|im_end|>"), ("google/gemma-3-270m-it", "<end_of_turn>")]


@lru_cache
def tokenizer(model):
    return AutoTokenizer.from_pretrained(model)


def test_split_sizes_and_balance():
    a, b = load_split("val_a"), load_split("val_b")
    assert (len(a), len(b)) == (595, 596)
    ca, cb = (Counter(r["ground_truth_action"] for r in s) for s in (a, b))
    assert all(abs(ca[k] - cb[k]) <= 1 for k in ("add", "remove", "update"))


def test_validation_halves_do_not_overlap():
    assert not {r["id"] for r in load_split("val_a")} & {r["id"] for r in load_split("val_b")}


def test_no_training_text_in_validation():
    train = {r[t] for r in load_split("train") for t in TIERS}
    assert not any(r[t] in train for s in ("val_a", "val_b") for r in load_split(s) for t in TIERS)


def test_train_and_test_are_complete():
    assert (len(load_split("train")), len(load_split("test"))) == (9600, 1200)


def test_answer_text_uses_the_few_shot_format():
    row = {"ground_truth_action": "add", "ground_truth_product": "beef brisket", "ground_truth_quantity": "14"}
    assert answer_text(truth(row)) == ANSWER


def test_few_shot_prompt_has_the_expected_tokens():
    tok = tokenizer("Qwen/Qwen3.5-9B")
    for item in json.loads((Path(__file__).parent / "expected_prompts.json").read_text(encoding="utf-8")):
        assert render_ids(tok, "few_shot", item["command"]) == item["ids"]


@pytest.mark.parametrize("model,end", STUDENTS)
def test_training_prompt_equals_inference_prompt(model, end):
    tok = tokenizer(model)
    ex = training_example(tok, "minimal", COMMAND, ANSWER)
    n = len(ex.input_ids) - len(ex.answer_ids)
    assert ex.input_ids[:n] == render_ids(tok, "minimal", COMMAND)
    assert ex.input_ids[n:] == ex.answer_ids
    assert ex.labels == [-100] * n + ex.answer_ids


@pytest.mark.parametrize("model,end", STUDENTS)
def test_answer_ends_the_turn(model, end):
    tok = tokenizer(model)
    assert tok.decode(training_example(tok, "minimal", COMMAND, ANSWER).answer_ids) == ANSWER + end


@pytest.mark.parametrize("model,end", STUDENTS)
def test_prompt_contains_instruction_and_command(model, end):
    tok = tokenizer(model)
    text = tok.decode(render_ids(tok, "minimal", COMMAND))
    assert "Return only JSON" in text and COMMAND in text


def test_vocabulary_is_read_once_per_tokenizer():
    from data import end_of_turn_id

    class Tok:
        reads = 0

        def get_vocab(self):
            self.reads += 1
            return {"<|im_end|>": 7}

    tok = Tok()
    assert [end_of_turn_id(tok) for _ in range(3)] == [7, 7, 7] and tok.reads == 1


def test_tuning_products_are_kept_out_of_tuning_training():
    from data import TIERS, load_split, truth
    full, rest, held = load_split("train"), load_split("tune_train"), load_split("tune")
    products = {truth(r)["product"].lower() for r in held}
    assert len(products) == 25 and len(rest) + len(held) == len(full)
    assert not products & {truth(r)["product"].lower() for r in rest}
    assert not any(f" {p} " in f" {r['tier_0_clean'].lower().strip(' .!?')} " for p in products for r in rest)
    assert {r["ground_truth_action"] for r in held} == {r["ground_truth_action"] for r in full}


def test_tuning_products_do_not_change():
    import json
    from data import TUNING, make_tuning_products
    assert json.loads(TUNING.read_text(encoding="utf-8"))["products"] == make_tuning_products()


@pytest.mark.parametrize("base", ["train", "tune_train"])
def test_halves_share_no_product_and_cover_the_split(base):
    from data import load_split, truth
    halves = [load_split(f"{base}_{n}") for n in (1, 2)]
    products = [{truth(r)["product"].lower() for r in h} for h in halves]
    assert not products[0] & products[1] and abs(len(products[0]) - len(products[1])) <= 1
    ids = {r["id"] for h in halves for r in h}
    assert len(ids) == sum(map(len, halves)) and ids == {r["id"] for r in load_split(base)}
    assert load_split(f"{base}_1") == halves[0]  # the same every time


def test_five_groups_of_50_products_and_their_teachers_never_overlap():
    from data import load_split, truth
    products = lambda name: {truth(r)["product"].lower() for r in load_split(name)}
    everything, seen = products("train"), []
    for n in range(1, 6):
        group, rest = products(f"train_group{n}"), products(f"train_without{n}")
        assert (len(group), len(rest)) == (50, 200)
        assert not group & rest and group | rest == everything
        seen += [r["id"] for r in load_split(f"train_group{n}")]
        assert len(load_split(f"train_group{n}")) + len(load_split(f"train_without{n}")) == 9600
    assert sorted(seen) == sorted(r["id"] for r in load_split("train"))


def test_saved_lines_reads_plain_and_compressed_files(tmp_path):
    import gzip
    from data import saved_lines
    (tmp_path / "a.jsonl").write_text("é\n2\n", encoding="utf-8")
    with gzip.open(tmp_path / "b.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write("é\n2\n")
    assert saved_lines(tmp_path / "a.jsonl") == saved_lines(tmp_path / "b.jsonl") == ["é", "2"]
    with pytest.raises(FileNotFoundError):
        saved_lines(tmp_path / "c.jsonl")
