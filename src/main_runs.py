"""The 42 main student runs, the 10 extra seeds of the 0.8B, the runs with new training text, and the lock on the test sets.

python src/main_runs.py --write     one config per run in configs/, from configs/frozen.json (--write-extra: the extra seeds,
                                    --write-tuning and --write-misspelling: docs/rules.md)
python src/main_runs.py --check     which runs are not finished yet
"""
import argparse
import json
import sys
from pathlib import Path

from data import ROOT

STUDENTS = {"2b": "Qwen/Qwen3.5-2B", "0.8b": "Qwen/Qwen3.5-0.8B", "270m": "google/gemma-3-270m-it"}
SEEDS = (42, 43, 44)
EXTRA_SEEDS = (45, 46, 47, 48, 49)  # 0.8B, targets A and B only (docs/rules.md)
TEST_SETS = ("val_b", "test", "test_typos")
WINNER = "configs/frozen_misspellings.json"  # P or N, chosen on tuning products; null if the experiment was stopped
TARGETS = {
    "A": {},
    "B": {"teacher_cache": "teacher_cache/five-teachers-train.safetensors"},
    "C": {"teacher_answers": "results/teacher-Qwen3.5-9B-few_shot-train/outputs.jsonl"},
    "D": {"teacher_answers": "results/teacher-Qwen4-35B-A3B-Q4_K_M-few_shot-train/outputs.jsonl"},
    "lora": {},
}


def _runs():
    """(student, target, seed), seed by seed. Gemma has another tokenizer, so it cannot learn from probabilities (B)."""
    return [(s, t, seed) for seed in SEEDS for s in STUDENTS for t in TARGETS if (s, t) != ("270m", "B")]


def run_names():
    return [f"{s}-{t}-s{seed}" for s, t, seed in _runs()]


def _extra_runs():
    return [("0.8b", t, seed) for seed in EXTRA_SEEDS for t in "AB"]


def extra_names():
    return [f"{s}-{t}-s{seed}" for s, t, seed in _extra_runs()]


def make_configs(frozen, extra=False):
    if "students_lora" not in frozen:
        raise ValueError("frozen settings have no students_lora yet")
    configs = []
    for student, target, seed in _extra_runs() if extra else _runs():
        model = STUDENTS[student]
        c = {"run": f"{student}-{target}-s{seed}", "model": model,
             **frozen["students_lora" if target == "lora" else "students_full"][model],
             "target": "A" if target == "lora" else target, "seed": seed, "train_split": "train", "select_split": "val_a",
             **TARGETS[target]}
        if target == "B":
            c.update(temperature=frozen["target_B"]["temperature"], mix=frozen["target_B"]["mix"])
        configs.append(c)
    return configs


def _text_config(frozen, run, model, text, seed, train_split="train", select_split="val_a"):
    settings = {**frozen["teacher"], "checkpointing": True} if model == "9b" else {"model": STUDENTS[model], **frozen["students_full"][STUDENTS[model]]}
    return {"run": run, **settings, "target": "A", "text": text, "seed": seed, "train_split": train_split, "select_split": select_split}


def _tuning_runs():
    """0.8B on tuning products. A with seed 42 exists (tune-0.8b-A-1epoch)."""
    return [(text, seed) for seed in SEEDS for text in "APN" if (text, seed) != ("A", 42)]


def tuning_names():
    return [f"tune-0.8b-{text}-s{seed}" for text, seed in _tuning_runs()]


def tuning_configs(frozen):
    return [_text_config(frozen, name, "0.8b", *run, "tune_train", "tune") for name, run in zip(tuning_names(), _tuning_runs())]


def _misspelling_runs(winner):
    runs = [("0.8b", text, seed) for seed in SEEDS + EXTRA_SEEDS for text in "PN"]
    for student in ("2b", "270m"):
        runs += [(student, winner, seed) for seed in (*SEEDS, 45, 46)] + [(student, "A", seed) for seed in (45, 46)]
    return sorted(runs + [("9b", winner, seed) for seed in SEEDS], key=lambda run: run[2])  # seed 42 runs first


def misspelling_names(winner):
    return [f"{model}-{text}-s{seed}" for model, text, seed in _misspelling_runs(winner)]


def misspelling_configs(frozen, winner):
    return [_text_config(frozen, name, *run) for name, run in zip(misspelling_names(winner), _misspelling_runs(winner))]


def read_winner(root=ROOT):
    path = Path(root) / WINNER
    if not path.exists():
        raise PermissionError(f"the winner of the tuning runs is not chosen yet ({WINNER})")
    return json.loads(path.read_text(encoding="utf-8"))["winner"]


def write_configs(configs, folder):
    paths = [Path(folder) / f"{c['run']}.json" for c in configs]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    for path, c in zip(paths, configs):
        path.write_text(json.dumps(c, indent=1))


def missing(root=ROOT, names=None):
    return [name for name in names or run_names() if not (Path(root) / "results" / name / "summary.json").exists()]


def check_lock(split, root=ROOT):
    """The test sets are scored only when no run can be influenced by them any more."""
    if split not in TEST_SETS:
        return
    left = missing(root, run_names() + extra_names())
    if not left and (winner := read_winner(root)):
        left = missing(root, misspelling_names(winner))
    if left:
        raise PermissionError(f"{split} stays closed, these runs are not finished: {', '.join(left)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--write-extra", action="store_true")
    p.add_argument("--write-tuning", action="store_true")
    p.add_argument("--write-misspelling", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    frozen = json.loads((ROOT / "configs/frozen.json").read_text(encoding="utf-8"))
    if a.write or a.write_extra:
        write_configs(make_configs(frozen, extra=a.write_extra), ROOT / "configs")
    if a.write_tuning:
        write_configs(tuning_configs(frozen), ROOT / "configs")
    if a.write_misspelling:
        write_configs(misspelling_configs(frozen, read_winner()), ROOT / "configs")
    if a.check:
        names = run_names() + extra_names() + (misspelling_names(read_winner()) if (ROOT / WINNER).exists() and read_winner() else [])
        left = missing(names=names)
        print(f"{len(names) - len(left)} of {len(names)} finished", *left, sep="\n")
        sys.exit(bool(left))


if __name__ == "__main__":
    main()
