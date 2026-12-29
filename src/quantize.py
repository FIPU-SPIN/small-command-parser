"""Turn trained models into quantized GGUF files and score them (docs/rules.md).

python src/quantize.py --runs 0.8b-A-s42+2b-A-s42 --split val_b+test --work $TMPDIR
"""
import argparse
import os
import random
import re
import subprocess
import sys
from pathlib import Path

from data import ROOT, TIERS, answer_text, load_split, render_ids, truth
from evaluate import LLAMA, to_gguf
from main_runs import SEEDS, check_lock

FORMATS = {"students": ["Q8_0", "Q4_K_M", "IQ3_XXS"], "teacher": ["Q8_0", "Q4_K_M", "IQ3_XXS", "IQ2_M"]}
CHUNKS = 170       # of 512 tokens
TEXTS = 1600       # commands per calibration sample; Gemma needs about 1,400 to fill the chunks
KEPT = ROOT / "models/gguf-q"      # files for the speed test
IMATRIX = ROOT / "models/imatrix"


def formats(run):
    return FORMATS["teacher" if run.startswith("teacher") else "students"]


def name(run, fmt):
    """The format goes before the seed, so compare.py reads quantized models like any other model."""
    model, seed = run.rsplit("-", 1)
    return f"{model}-{fmt}-{seed}"


def is_kept(run):
    """Seed 42 of the 9B and of the students trained on labels stay on disk for the speed test."""
    return run.endswith("-s42") and (run.startswith("teacher") or "-A-" in run)


def calibration_rows(sample, count=TEXTS):
    """(training command, tier). Samples 1, 2 and 3 share no command."""
    rows = load_split("train")
    random.Random(42).shuffle(rows)
    block = rows[(sample - 1) * count:sample * count]
    if len(block) < count:
        raise ValueError(f"not enough training commands for sample {sample}")
    return [(row, TIERS[i % len(TIERS)]) for i, row in enumerate(block)]


def calibration_text(tok, sample):
    """What the model reads and writes in use: minimal prompt plus the correct answer."""
    return "\n".join(tok.decode(render_ids(tok, "minimal", row[tier])) + answer_text(truth(row)) for row, tier in calibration_rows(sample))


def calibration_problem(log):
    """Why the calibration data cannot be used, or None."""
    if f"computing over {CHUNKS} chunks" not in log:
        return f"llama-imatrix did not use {CHUNKS} chunks"
    if re.search(r"\bnan\b", log, re.I):
        return "llama-imatrix met a value that is not a number"
    return None


def _llama(tool, arguments, log_path=None):
    env = dict(os.environ, LD_LIBRARY_PATH=os.environ["LLAMA_LD"])
    done = subprocess.run([str(LLAMA / "build/bin" / tool), *map(str, arguments)], env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace")
    if log_path:
        Path(log_path).write_text(done.stdout)
    if done.returncode:
        raise RuntimeError(f"{tool} failed\n" + "\n".join(done.stdout.splitlines()[-15:]))
    return done.stdout


def make_imatrix(tok, bf16, run):
    """Calibration data of one trained model. Each seed uses its own sample of training commands."""
    out = IMATRIX / f"{run}.gguf"
    if out.exists():
        return out
    IMATRIX.mkdir(parents=True, exist_ok=True)
    text, part = IMATRIX / f"{run}.txt", IMATRIX / f"{run}.part.gguf"
    text.write_text(calibration_text(tok, SEEDS.index(int(run.rsplit("-s", 1)[1])) + 1), encoding="utf-8")
    log = _llama("llama-imatrix", ["-m", bf16, "-f", text, "-o", part, "-ngl", 99, "-c", 512, "--chunks", CHUNKS, "--parse-special"],
                 IMATRIX / f"{run}.log")
    problem = calibration_problem(log)
    if problem:
        raise RuntimeError(f"{run}: {problem}, see {IMATRIX / run}.log")
    part.rename(out)
    return out


def make(bf16, imatrix, fmt, out):
    """Write one quantized file. Never overwrites, and leaves nothing behind if it fails."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    part = out.with_suffix(".part")
    try:
        _llama("llama-quantize", [*(["--imatrix", imatrix] if imatrix else []), bf16, part, fmt, 16])
    except RuntimeError:
        part.unlink(missing_ok=True)
        raise
    part.rename(out)
    return out


def run_all(run, splits, work):
    from transformers import AutoTokenizer
    todo = {f: [s for s in splits if not (ROOT / f"results/check-{name(run, f)}-{s}/metrics.json").exists()] for f in formats(run)}
    todo = {f: s for f, s in todo.items() if s}
    if not todo:
        print(run, "is already scored")
        return
    bf16 = to_gguf(ROOT / "models" / run, Path(work) / f"{run}.gguf")
    imatrix = make_imatrix(AutoTokenizer.from_pretrained(ROOT / "models" / run), bf16, run)
    for fmt, left in todo.items():
        KEPT.mkdir(parents=True, exist_ok=True)
        gguf = (KEPT if is_kept(run) else Path(work)) / f"{name(run, fmt)}.gguf"
        if not gguf.exists():
            make(bf16, None if fmt == "Q8_0" else imatrix, fmt, gguf)
        for split in left:
            subprocess.run([sys.executable, str(ROOT / "src/evaluate.py"), "--gguf", str(gguf), "--tokenizer", f"models/{run}",
                            "--split", split, "--prompt", "minimal", "--out", str(ROOT / f"results/check-{name(run, fmt)}-{split}")], check=True)
        if not is_kept(run):
            gguf.unlink()
    bf16.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    splits = a.split.split("+")
    for split in splits:
        check_lock(split)
    for run in a.runs.split("+"):
        run_all(run, splits, a.work)


if __name__ == "__main__":
    main()
