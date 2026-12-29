import json

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from data import IGNORE, Example
from train import answer_logits, collate, epoch_batches, label_loss, lr_factor, pick_best, prepare_run


def example(prompt_len, answer):
    prompt = list(range(10, 10 + prompt_len))
    return Example(prompt + answer, [IGNORE] * prompt_len + answer, answer)


EXAMPLES = [example(3, [40, 41]), example(6, [50, 51, 52])]


def tiny_model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=4)).eval()


def test_collate_pads_on_the_right():
    batch = collate(EXAMPLES, pad_id=0)
    assert batch["input_ids"].tolist() == [[10, 11, 12, 40, 41, 0, 0, 0, 0], [10, 11, 12, 13, 14, 15, 50, 51, 52]]
    assert batch["attention_mask"].sum(1).tolist() == [5, 9]
    assert batch["labels"][0].tolist() == [IGNORE] * 3 + [40, 41] + [IGNORE] * 4


def test_answer_logits_are_the_ones_that_predict_the_answer():
    model, batch = tiny_model(), collate(EXAMPLES, pad_id=0)
    logits, targets = answer_logits(model, batch)
    assert targets.tolist() == [40, 41, 50, 51, 52]
    full = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    expected = torch.stack([full[0, 2], full[0, 3], full[1, 5], full[1, 6], full[1, 7]])
    assert torch.allclose(logits, expected, atol=1e-5)


def test_padding_does_not_change_the_answer_logits():
    model = tiny_model()
    alone, _ = answer_logits(model, collate(EXAMPLES[:1], pad_id=0))
    padded, _ = answer_logits(model, collate(EXAMPLES, pad_id=0))
    assert torch.allclose(alone, padded[:2], atol=1e-5)


def test_label_loss_and_smoothing():
    logits, targets = torch.zeros(2, 4), torch.tensor([1, 2])
    assert label_loss(logits, targets, 0.0).item() == pytest.approx(1.386294, abs=1e-5)  # ln 4
    sure = torch.full((1, 4), -20.0)
    sure[0, 1] = 20.0
    assert label_loss(sure, torch.tensor([1]), 0.1).item() > label_loss(sure, torch.tensor([1]), 0.0).item()


def test_every_epoch_uses_every_example_once_in_a_new_order():
    first, second = epoch_batches(100, 16, seed=42, epoch=0), epoch_batches(100, 16, seed=42, epoch=1)
    assert sorted(i for b in first for i in b) == list(range(100)) and max(map(len, first)) == 16
    assert first != second and first == epoch_batches(100, 16, seed=42, epoch=0)
    assert first != epoch_batches(100, 16, seed=43, epoch=0)


def test_learning_rate_warms_up_then_falls_to_zero():
    total = 1000  # 3% warm-up = 30 steps
    assert 0 < lr_factor(0, total) < 0.05
    assert lr_factor(29, total) == pytest.approx(1.0) and lr_factor(30, total) == pytest.approx(1.0, abs=1e-3)
    assert lr_factor(515, total) == pytest.approx(0.5, abs=0.01) and lr_factor(999, total) < 0.001


def test_best_epoch_is_the_highest_and_earliest():
    assert pick_best([{"emr": 0.80}, {"emr": 0.85}, {"emr": 0.85}]) == 1


def test_finished_or_saved_runs_are_never_overwritten(tmp_path):
    prepare_run("new", tmp_path)
    (tmp_path / "models/saved").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        prepare_run("saved", tmp_path)
    (tmp_path / "results/scored").mkdir(parents=True)
    (tmp_path / "results/scored/summary.json").write_text("{}")
    with pytest.raises(FileExistsError):
        prepare_run("scored", tmp_path)


@pytest.mark.gpu
@pytest.mark.parametrize("mode,lr", [("full", 3e-5), ("lora", 2e-4)])
def test_small_model_can_memorise_16_examples(mode, lr):
    from data import TIERS, answer_text, load_split, training_example, truth
    from train import Settings, fit, load_for_training
    settings = Settings(model="Qwen/Qwen3.5-0.8B", mode=mode, lr=lr, epochs=30, seed=42)
    model, tok = load_for_training(settings)
    examples = [training_example(tok, "minimal", r[t], answer_text(truth(r))) for r in load_split("train")[:4] for t in TIERS]
    log = fit(model, examples, settings, pad_id=tok.pad_token_id or 0)
    print(json.dumps(log[-1]))
    assert log[-1]["last_loss"] < 0.1  # "loss" is the mean since the previous log line


def test_shared_embedding_table_is_saved_once(tmp_path):
    from safetensors.torch import load_file
    from train import save_full
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=4, tie_word_embeddings=True)
    model = LlamaForCausalLM(config)
    save_full(model, tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    assert sum(t.numel() for t in saved.values()) == sum(p.numel() for p in model.parameters())
    assert {t.dtype for t in saved.values()} == {torch.bfloat16}
    assert model.lm_head.weight.dtype == torch.float32  # the training weights stay 32-bit


def test_merged_lora_of_a_model_with_a_shared_embedding_table(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from train import merge_lora
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, tie_word_embeddings=True)
    torch.manual_seed(0)
    base = LlamaForCausalLM(config).to(torch.bfloat16)
    base.save_pretrained(tmp_path / "base")
    size = sum(p.numel() for p in base.parameters())
    model = get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.5)
    model.save_pretrained(tmp_path / "adapter")
    merge_lora(tmp_path / "base", tmp_path / "adapter", tmp_path / "merged", device="cpu")
    merged = AutoModelForCausalLM.from_pretrained(tmp_path / "merged", dtype=torch.bfloat16)
    ids = torch.arange(10, 20)[None]
    assert sum(p.numel() for p in merged.parameters()) == size
    with torch.no_grad(), model.disable_adapter():
        before = model(ids).logits
    with torch.no_grad():
        assert torch.allclose(merged(ids).logits, model.eval()(ids).logits, atol=0.05)
        assert not torch.allclose(merged(ids).logits, before, atol=0.05)
