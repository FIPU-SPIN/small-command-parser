import json
import math

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from data import TIERS, answer_text, load_split, truth
from kd import ProbCache, check_cache, kd_loss, mean_entropy, read_metadata, save_cache, vocabulary_hash
from teacher import top_logprobs
from train import Settings, answer_logits, build_examples, check_settings, collate, combined_loss, label_loss
from test_train import EXAMPLES, tiny_model

QWEN, GEMMA = "Qwen/Qwen3.5-0.8B", "google/gemma-3-270m-it"


def write_cache(path, vocabulary="v"):
    """Three examples with 2, 1 and 3 answer tokens, 2 stored tokens each."""
    ids = torch.arange(12).reshape(6, 2)
    logprobs = torch.log(torch.tensor([[0.5, 0.5]] * 6))
    save_cache(path, ids, logprobs, [2, 1, 3], {"vocabulary": vocabulary, "model": "m", "split": "train"})
    return path


def test_kd_known_value():
    loss = kd_loss(torch.zeros(1, 4), torch.tensor([[0, 1]]), torch.log(torch.tensor([[0.75, 0.25]])), 1.0)
    assert loss.item() == pytest.approx(0.75 * math.log(3), abs=1e-5)


def test_kd_zero_when_equal():
    z, ids = torch.randn(5, 8), torch.arange(8).repeat(5, 1)
    assert kd_loss(z, ids, z.log_softmax(-1), 2.0).item() == pytest.approx(0, abs=1e-5)


def test_kd_punishes_mass_on_tokens_the_teacher_did_not_store():
    ids, teacher = torch.tensor([[0, 1]]), torch.log(torch.tensor([[0.5, 0.5]]))
    inside, outside = torch.tensor([[5.0, 5.0, 0.0]]), torch.tensor([[5.0, 5.0, 9.0]])
    assert kd_loss(outside, ids, teacher, 1.0) > kd_loss(inside, ids, teacher, 1.0) + 1


def test_cache_returns_examples_in_the_requested_order(tmp_path):
    ids, logprobs = ProbCache(write_cache(tmp_path / "c.safetensors")).get([2, 0])
    assert ids.tolist() == [[6, 7], [8, 9], [10, 11], [0, 1], [2, 3]] and logprobs.shape == (5, 2)


def test_entropy_of_a_coin_flip(tmp_path):
    assert mean_entropy(ProbCache(write_cache(tmp_path / "c.safetensors"))) == pytest.approx(math.log(2), abs=1e-3)


def test_gemma_cannot_use_qwen_probabilities(tmp_path):
    cache = write_cache(tmp_path / "c.safetensors", vocabulary_hash(AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")))
    check_cache(cache, QWEN)
    with pytest.raises(ValueError, match="tokenizer"):
        check_cache(cache, GEMMA)


def test_cache_must_fit_the_training_examples(tmp_path):
    cache = ProbCache(write_cache(tmp_path / "c.safetensors"))
    cache.check_lengths([2, 1, 3])
    with pytest.raises(ValueError, match="do not match"):
        cache.check_lengths([2, 2, 3])


def test_top_logprobs_match_the_full_distribution():
    model, batch = tiny_model(), collate(EXAMPLES, pad_id=0)
    ids, logprobs = top_logprobs(model, batch, k=3)
    full = answer_logits(model, batch)[0].log_softmax(-1)
    assert ids.shape == (5, 3) and torch.allclose(logprobs, full.topk(3).values, atol=1e-5)
    assert torch.allclose(full.gather(1, ids), logprobs, atol=1e-5)


def test_combined_loss_mixes_labels_and_teacher():
    logits, targets = torch.randn(3, 6), torch.tensor([0, 1, 2])
    ids, logprobs = torch.arange(6).repeat(3, 1), torch.randn(3, 6).log_softmax(-1)
    settings = Settings(model=QWEN, mode="full", lr=1e-5, seed=1, target="B", temperature=2.0, mix=0.9)
    expected = 0.1 * label_loss(logits, targets, 0.0) + 0.9 * kd_loss(logits, ids, logprobs, 2.0)
    assert combined_loss(logits, targets, settings, (ids, logprobs)).item() == pytest.approx(expected.item(), abs=1e-5)


@pytest.mark.parametrize("target,missing", [("B", "teacher_cache"), ("C", "teacher_answers"), ("D", "teacher_answers")])
def test_targets_need_their_teacher_file(target, missing):
    with pytest.raises(ValueError, match=missing):
        check_settings(Settings(model=QWEN, mode="full", lr=1e-5, seed=1, target=target))


@pytest.mark.parametrize("target", ["C", "D"])
def test_answer_targets_learn_the_teacher_text_not_the_label(target, tmp_path):
    row, wrong = load_split("train")[0], '{"action":"add","product":"mnt laves","quantity":3}'
    with open(tmp_path / "outputs.jsonl", "w") as f:
        for t in TIERS:
            f.write(json.dumps({"id": row["id"], "tier": t, "text": wrong}) + "\n")
    tok = AutoTokenizer.from_pretrained(QWEN)
    settings = Settings(model=QWEN, mode="full", lr=1e-5, seed=1, target=target, limit=1, teacher_answers=str(tmp_path / "outputs.jsonl"))
    examples = build_examples(tok, settings)
    assert len(examples) == 4 and all(tok.decode(e.answer_ids) == wrong + "<|im_end|>" for e in examples)
    assert wrong != answer_text(truth(row))


def test_probabilities_must_come_from_the_split_that_is_trained_on(tmp_path):
    cache = write_cache(tmp_path / "c.safetensors", vocabulary_hash(AutoTokenizer.from_pretrained(QWEN)))
    settings = dict(model=QWEN, mode="full", lr=1e-5, seed=1, target="B", teacher_cache=str(cache))
    check_settings(Settings(**settings))
    with pytest.raises(ValueError, match="split"):
        check_settings(Settings(**settings, train_split="tune_train"))


def test_examples_come_from_the_training_split():
    settings = Settings(model=QWEN, mode="full", lr=1e-5, seed=1, limit=2, train_split="tune")
    tok = AutoTokenizer.from_pretrained(QWEN)
    assert tok.decode(build_examples(tok, settings)[0].answer_ids).startswith(answer_text(truth(load_split("tune")[0])))


def half_teacher(tmp_path, n, trained_on, labels, base="tune_train"):
    """A stored summary and stored probabilities; example i of the full split has i % 3 + 1 tokens with id i."""
    from data import load_split
    (tmp_path / f"results/half-{n}").mkdir(parents=True)
    (tmp_path / f"results/half-{n}/summary.json").write_text(json.dumps({"settings": {"train_split": trained_on}}))
    base = [r["id"] for r in load_split(base)]
    mine = {r["id"] for r in load_split(labels)}
    numbers = [i * 4 + t for i, x in enumerate(base) if x in mine for t in range(4)]
    lengths = [i % 3 + 1 for i in numbers]
    ids = torch.tensor([[i] for i, n_tokens in zip(numbers, lengths) for _ in range(n_tokens)])
    path = tmp_path / f"half-{n}.safetensors"
    save_cache(path, ids, torch.zeros(len(ids), 1), lengths,
               {"vocabulary": "v", "model": f"models/half-{n}", "split": labels, "prompt": "minimal", "k": 1})
    return path


def test_joined_halves_are_in_the_order_of_the_full_split(tmp_path):
    from teacher import join_teachers
    one = half_teacher(tmp_path, 1, "tune_train_1", "tune_train_2")
    two = half_teacher(tmp_path, 2, "tune_train_2", "tune_train_1")
    join_teachers([one, two], "tune_train", tmp_path / "joined.safetensors", root=tmp_path)
    cache, count = ProbCache(tmp_path / "joined.safetensors"), 4 * len(load_split("tune_train"))
    assert cache.lengths == [i % 3 + 1 for i in range(count)]
    assert cache.ids[:, 0].tolist() == [i for i in range(count) for _ in range(i % 3 + 1)]
    assert read_metadata(tmp_path / "joined.safetensors")["split"] == "tune_train"


def test_a_half_teacher_may_not_label_what_it_was_trained_on(tmp_path):
    from teacher import join_teachers
    one = half_teacher(tmp_path, 1, "tune_train_1", "tune_train_1")
    two = half_teacher(tmp_path, 2, "tune_train_1", "tune_train_2")
    with pytest.raises(ValueError, match="trained on"):
        join_teachers([one, two], "tune_train", tmp_path / "joined.safetensors", root=tmp_path)


def five_teachers(tmp_path):
    return [half_teacher(tmp_path, n, f"train_without{n}", f"train_group{n}", base="train") for n in range(1, 6)]


def test_five_joined_teachers_are_in_the_order_of_the_full_split(tmp_path):
    from teacher import join_teachers
    join_teachers(five_teachers(tmp_path)[::-1], "train", tmp_path / "joined.safetensors", root=tmp_path)
    cache = ProbCache(tmp_path / "joined.safetensors")
    assert cache.lengths == [i % 3 + 1 for i in range(38400)]
    assert cache.ids[:, 0].tolist() == [i for i in range(38400) for _ in range(i % 3 + 1)]


def test_every_command_needs_exactly_one_teacher(tmp_path):
    from teacher import join_teachers
    paths = five_teachers(tmp_path)
    with pytest.raises(ValueError, match="exactly once"):
        join_teachers(paths[:4], "train", tmp_path / "joined.safetensors", root=tmp_path)
    with pytest.raises(ValueError, match="exactly once"):
        join_teachers(paths + paths[:1], "train", tmp_path / "joined.safetensors", root=tmp_path)


def test_a_teacher_that_saw_one_labelled_product_is_refused(tmp_path):
    from teacher import join_teachers
    paths = five_teachers(tmp_path)
    (tmp_path / "results/half-3/summary.json").write_text(json.dumps({"settings": {"train_split": "train_without4"}}))
    with pytest.raises(ValueError, match="trained on"):
        join_teachers(paths, "train", tmp_path / "joined.safetensors", root=tmp_path)
