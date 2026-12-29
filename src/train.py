"""Train one model from a config file, then score every epoch on validation half A and keep the best.

python src/train.py configs/<run>.json      (inside a GPU job, see jobs/train.pbs)
"""
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from data import IGNORE, ROOT, TIERS, answer_text, load_split, new_names, render_ids, saved_lines, training_example, truth
from evaluate import CODE_AT_START, model_info, run_eval, serve, to_gguf
from kd import ProbCache, check_cache, kd_loss, read_metadata
from main_runs import TEST_SETS
from typos import misspelled

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "generation_config.json")
NOT_LORA = ("vision", "visual", "audio", "lm_head", "embed", "projector", "mtp")


@dataclass
class Settings:
    model: str
    mode: str  # full or lora
    lr: float
    seed: int
    run: str = ""
    target: str = "A"
    epochs: int = 3
    batch: int = 16
    smoothing: float = 0.0
    weight_decay: float = 0.01
    checkpointing: bool = False
    limit: int = 0  # only the first N training commands, for timing runs
    train_split: str = "train"
    select_split: str = "val_a"  # scored after training, chooses the epoch
    teacher_cache: str = ""  # target B: stored probabilities
    temperature: float = 1.0
    mix: float = 0.5  # target B: weight of the teacher, the labels get the rest
    teacher_answers: str = ""  # targets C and D: outputs.jsonl of a teacher run on the training split
    text: str = "A"  # misspelled training commands: A as in the dataset, P more damaged names, N also new names


def check_settings(settings):
    """Stop before loading anything if the target cannot work."""
    if settings.select_split in TEST_SETS:
        raise ValueError(f"{settings.select_split} is a test set, nothing may be chosen on it")
    if settings.target not in ("A", "B", "C", "D"):
        raise ValueError(f"unknown target {settings.target}")
    if settings.text not in ("A", "P", "N"):
        raise ValueError(f"unknown text {settings.text}")
    if settings.text != "A" and settings.target != "A":
        raise ValueError("new text needs target A, no teacher has seen it")
    if settings.target == "B":
        if not settings.teacher_cache:
            raise ValueError("target B needs teacher_cache")
        check_cache(settings.teacher_cache, settings.model)
        if read_metadata(settings.teacher_cache)["split"] != settings.train_split:
            raise ValueError(f"{settings.teacher_cache} was made for another split than {settings.train_split}")
    if settings.target in ("C", "D") and not settings.teacher_answers:
        raise ValueError(f"target {settings.target} needs teacher_answers")


def prepare_run(run, root=ROOT):
    """Folders for a new run. Refuses names that already have weights or results."""
    models, results = Path(root) / "models" / run, Path(root) / "results" / run
    if models.exists() or (results / "summary.json").exists():
        raise FileExistsError(f"run {run} already exists")
    results.mkdir(parents=True, exist_ok=True)
    return models, results


def collate(examples, pad_id):
    """Pad on the right. Both model families read left to right, so padding cannot influence the answer."""
    width = max(len(e.input_ids) for e in examples)

    def pad(values, filler):
        return values + [filler] * (width - len(values))
    return {"input_ids": torch.tensor([pad(e.input_ids, pad_id) for e in examples]),
            "attention_mask": torch.tensor([pad([1] * len(e.input_ids), 0) for e in examples]),
            "labels": torch.tensor([pad(e.labels, IGNORE) for e in examples])}


def answer_logits(model, batch):
    """Logits at the positions that predict answer tokens, and those tokens. In order: example, then position."""
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = causal.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state
    targets = batch["labels"][:, 1:]
    learned = targets != IGNORE
    return causal.lm_head(hidden[:, :-1][learned]).float(), targets[learned]


def label_loss(logits, targets, smoothing):
    return F.cross_entropy(logits, targets, label_smoothing=smoothing)


def combined_loss(logits, targets, settings, teacher=None):
    """Label loss, or for target B a mix of label loss and distance to the teacher (token ids, log-probabilities)."""
    loss = label_loss(logits, targets, settings.smoothing)
    if teacher is None:
        return loss
    return (1 - settings.mix) * loss + settings.mix * kd_loss(logits, *teacher, settings.temperature)


def epoch_batches(count, size, seed, epoch):
    order = list(range(count))
    random.Random(f"{seed}-{epoch}").shuffle(order)
    return [order[i:i + size] for i in range(0, count, size)]


def lr_factor(step, total, warmup=0.03):
    warm = max(1, round(warmup * total))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def pick_best(metrics):
    """Index of the highest EMR; the earliest one on a tie."""
    return max(range(len(metrics)), key=lambda i: (metrics[i]["emr"], -i))


def load_for_training(settings):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(settings.seed)
    tok = AutoTokenizer.from_pretrained(settings.model)
    # AutoModelForCausalLM loads the text part only
    dtype = torch.float32 if settings.mode == "full" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(settings.model, dtype=dtype, device_map={"": 0})
    if settings.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if settings.mode == "lora":
        from peft import LoraConfig, get_peft_model
        names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not any(s in n for s in NOT_LORA)]
        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=names, task_type="CAUSAL_LM"))
    return model, tok


def fit(model, examples, settings, pad_id, on_epoch=None, cache=None):
    """The training loop. Returns a log; calls on_epoch(model, epoch) after each epoch."""
    import bitsandbytes as bnb
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(parameters, lr=settings.lr, weight_decay=settings.weight_decay)
    total = settings.epochs * math.ceil(len(examples) / settings.batch)
    log, step, seen, start = [], 0, [], time.time()
    model.train()
    for epoch in range(settings.epochs):
        for picks in epoch_batches(len(examples), settings.batch, settings.seed, epoch):
            batch = {k: v.cuda() for k, v in collate([examples[i] for i in picks], pad_id).items()}
            for group in optimizer.param_groups:
                group["lr"] = settings.lr * lr_factor(step, total)
            with torch.autocast("cuda", torch.bfloat16):
                logits, targets = answer_logits(model, batch)
            teacher = [t.cuda() for t in cache.get(picks)] if cache else None
            loss = combined_loss(logits, targets, settings, teacher)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            seen.append(loss.detach())
            if step % 100 == 0 or step == total:
                losses = torch.stack(seen)
                value = losses.mean().item()
                if not math.isfinite(value):
                    raise RuntimeError(f"loss is {value} at step {step}")
                log.append({"step": step, "of": total, "loss": value, "last_loss": losses[-1].item(),
                            "max_loss": losses.max().item(), "seconds": round(time.time() - start, 1)})
                print(json.dumps(log[-1]), flush=True)
                seen = []
        if on_epoch:
            on_epoch(model, epoch)
            model.train()
    return log


def save_full(model, folder):
    """Save 16-bit weights without touching the 32-bit training weights."""
    converted, state = {}, {}
    for name, tensor in model.state_dict().items():
        # Tensors that share memory (tied embeddings) must still share it, or the table is saved twice
        key = (tensor.data_ptr(), tensor.shape)
        if key not in converted:
            converted[key] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
        state[name] = converted[key]
    model.save_pretrained(folder, state_dict=state)


def merge_lora(base, adapter, folder, device=0):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": device})
    PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(folder)


def copy_tokenizer(model, folder):
    """Original tokenizer files, byte for byte, so the converter recognises them."""
    from huggingface_hub import snapshot_download
    source = Path(model) if Path(model).is_dir() else Path(snapshot_download(model, allow_patterns=list(TOKENIZER_FILES)))
    for name in TOKENIZER_FILES:
        if (source / name).exists():
            shutil.copyfile(source / name, Path(folder) / name)


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def commands_and_answers(settings):
    """Training commands with the correct answer. Arms P and N change the misspelled tier only."""
    names, out = new_names() if settings.text == "N" else [], []
    for r in load_split(settings.train_split)[:settings.limit or None]:
        for t in TIERS:
            command, answer = r[t], truth(r)
            if settings.text != "A" and t == TIERS[1]:
                command, answer["product"] = misspelled(r, settings.text, settings.seed, names)
            out.append((command, answer_text(answer)))
    return out


def build_examples(tok, settings):
    if settings.target in ("C", "D"):
        rows = load_split(settings.train_split)[:settings.limit or None]
        # C: few-shot 9B, D: few-shot Qwen4. The teacher's text exactly as it came, right or wrong
        lines = saved_lines(settings.teacher_answers)
        answers = {(x["id"], x["tier"]): x["text"] for x in map(json.loads, lines)}
        return [training_example(tok, "minimal", r[t], answers[r["id"], t]) for r in rows for t in TIERS]
    return [training_example(tok, "minimal", command, answer) for command, answer in commands_and_answers(settings)]


def main():
    settings = Settings(**json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    check_settings(settings)
    # RUN_ROOT sends short test runs to temporary storage
    models_dir, results_dir = prepare_run(settings.run, os.environ.get("RUN_ROOT", ROOT))
    scratch = Path(os.environ["TMPDIR"]) / settings.run
    model, tok = load_for_training(settings)
    examples = build_examples(tok, settings)
    print("SETTINGS", json.dumps(asdict(settings)), "| examples", len(examples), flush=True)
    cache = None
    if settings.target == "B":
        cache = ProbCache(settings.teacher_cache)
        cache.check_lengths([len(e.answer_ids) for e in examples])

    def keep(model, epoch):
        if settings.mode == "full":
            save_full(model, scratch / f"epoch{epoch}")
        else:
            model.save_pretrained(scratch / f"adapter{epoch}")

    torch.cuda.reset_peak_memory_stats()
    log = fit(model, examples, settings, tok.pad_token_id or 0, keep, cache)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model  # the llama.cpp server needs the GPU now
    free_gpu()

    metrics = []
    for epoch in range(settings.epochs):
        folder = scratch / f"epoch{epoch}"
        if settings.mode == "lora":
            merge_lora(settings.model, scratch / f"adapter{epoch}", folder)
            free_gpu()
        copy_tokenizer(settings.model, folder)
        gguf = to_gguf(folder, scratch / f"epoch{epoch}.gguf")
        out = results_dir / f"epoch{epoch}"
        out.mkdir(exist_ok=True)
        with serve(gguf, out / "server.log") as port:
            metrics.append(run_eval(port, load_split(settings.select_split), out, lambda command: render_ids(tok, "minimal", command),
                                    {**asdict(settings), "epoch": epoch, "split": settings.select_split, **model_info(gguf)}))
        print("RESULT", settings.run, "epoch", epoch, json.dumps(metrics[-1]), flush=True)

    best = pick_best(metrics)
    models_dir.parent.mkdir(exist_ok=True)
    shutil.copytree(scratch / f"epoch{best}", models_dir.with_name(models_dir.name + ".part"))
    models_dir.with_name(models_dir.name + ".part").rename(models_dir)
    (results_dir / "summary.json").write_text(json.dumps({
        "settings": asdict(settings), "code": CODE_AT_START, "best_epoch": best, settings.select_split: metrics[best], "examples": len(examples),
        "training_hours": log[-1]["seconds"] / 3600, "seconds_per_step": log[-1]["seconds"] / log[-1]["step"],
        "peak_gib": round(peak, 1), "log": log}, indent=1))
    print("BEST", settings.run, "epoch", best, "EMR", metrics[best]["emr"])


if __name__ == "__main__":
    main()
