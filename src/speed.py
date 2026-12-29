"""How fast does each file answer on a CPU, one request at a time? (docs/rules.md)

CUDA_VISIBLE_DEVICES="" python src/speed.py --runs 0.8b-A-s42+2b-A-s42 --split test --work $TMPDIR --out results/speed
python src/speed.py --report results/speed > results/speed.md
"""
import argparse
import json
import os
import platform
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from compare import _table
from data import ROOT, TIERS, load_split, render_ids, saved_lines
from evaluate import MAX_NEW, _open, code_version, judge, serve, to_gguf
from main_runs import check_lock
from quantize import KEPT, formats, name

COMMANDS, TEACHER_COMMANDS = 50, 10
THREADS, PASSES = (4, 8), 3


def check_gpu_hidden():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('a GPU may be visible: run with CUDA_VISIBLE_DEVICES=""')


def log_shows_gpu(log):
    return bool(re.search(r"offloaded [1-9]\d*/\d+ layers|CUDA\d+ model buffer", log))


def inputs(rows, commands=COMMANDS):
    """(command, tier). Shuffled first: the test file alternates add, remove, update. A smaller sample is part of the larger one."""
    rows = list(rows)
    random.Random(42).shuffle(rows)
    return [(row, tier) for row in rows[:commands] for tier in TIERS]


def order(files, threads, passes, seed=42):
    """(pass, file, threads): every pass visits everything once, in its own order, so a busy node does not hit only some files."""
    rng, plan = random.Random(seed), []
    for number in range(1, passes + 1):
        cells = [(number, f, t) for f in files for t in threads]
        rng.shuffle(cells)
        plan += cells
    return plan


def summary(lines):
    """Median time per file and thread count, over all requests and within each pass."""
    rows = []
    for file, threads in sorted({(x["file"], x["threads"]) for x in lines}):
        mine = [x for x in lines if (x["file"], x["threads"]) == (file, threads)]
        passes = [float(np.median([x["ms"] for x in mine if x["pass"] == p])) for p in sorted({x["pass"] for x in mine})]
        rows.append({"file": file, "threads": threads, "requests": len(mine), "median_ms": float(np.median([x["ms"] for x in mine])),
                     "pass_medians": passes, "unsteady": max(passes) > 1.1 * min(passes)})
    # unsteady: the passes differ by more than 10%
    return rows


def ask(port, ids):
    body = json.dumps({"prompt": ids, "n_predict": MAX_NEW, "temperature": 0, "cache_prompt": False}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    with _open(request, timeout=600) as response:
        answer = json.load(response)
    ms, t = 1000 * (time.perf_counter() - start), answer["timings"]
    return {"ms": ms, "prompt_ms": t["prompt_ms"], "prompt_tokens": t["prompt_n"], "answer_ms": t["predicted_ms"],
            "answer_tokens": t["predicted_n"], "text": answer["content"]}


def make_files(runs, work):
    """All files of a run: both 16-bit types, made here, and the quantized ones kept by quantize.py."""
    files = {}
    for run in runs:
        for kind in ("BF16", "F16"):
            files[f"{run}:{kind}"] = to_gguf(ROOT / "models" / run, Path(work) / f"{run}-{kind}.gguf", kind.lower())
        for fmt in formats(run):
            files[f"{run}:{fmt}"] = KEPT / f"{name(run, fmt)}.gguf"
    gone = [str(f) for f in files.values() if not Path(f).exists()]
    if gone:
        raise FileNotFoundError(", ".join(gone))
    return files


def measure(runs, split, work, out, passes=PASSES, limit=None):
    from transformers import AutoTokenizer
    check_gpu_hidden()
    check_lock(split)
    out = Path(out)
    out.mkdir(parents=True)  # never overwrites
    files, rows = make_files(runs, work), load_split(split)
    common = {r["id"] for r, _ in inputs(rows, TEACHER_COMMANDS)}
    prompts = {}
    for run in runs:
        tok = AutoTokenizer.from_pretrained(ROOT / "models" / run)
        items = inputs(rows, TEACHER_COMMANDS if run.startswith("teacher") else COMMANDS)[:limit]
        prompts[run] = [(row["id"], tier, render_ids(tok, "minimal", row[tier])) for row, tier in items]
    cores = sorted(os.sched_getaffinity(0))
    info = {"split": split, "host": platform.node(), "cores": cores, "job": os.environ.get("PBS_JOBID"), "passes": passes, "code": code_version(),
            "cpu": re.search(r"Model name:\s*(.*)", subprocess.run(["lscpu"], capture_output=True, text=True).stdout)[1],
            "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(out / "requests.jsonl", "w", encoding="utf-8") as f:
        for number, file, threads in order(sorted(files), THREADS, passes):
            begin, run = time.time(), file.split(":")[0]
            os.sched_setaffinity(0, cores[:threads])  # the server inherits it
            log = out / f"server-{number}-{file.replace(':', '-')}-{threads}.log"
            with serve(files[file], log, ["-ngl", "0", "--device", "none", "--parallel", "1", "-c", "1024", "-t", str(threads), "-tb", str(threads)]) as port:
                if log_shows_gpu(log.read_text(errors="replace")):
                    raise RuntimeError(f"the server uses the GPU, see {log}")
                ask(port, prompts[run][0][2])  # not counted
                for key, tier, ids in prompts[run]:
                    f.write(json.dumps({"file": file, "mb": Path(files[file]).stat().st_size / 1e6, "threads": threads, "pass": number, "id": key, "tier": tier,
                                        "common": key in common, "load": os.getloadavg()[0], **ask(port, ids)}, ensure_ascii=False) + "\n")
            os.sched_setaffinity(0, cores)
            f.flush()
            print(f"pass {number} {file} {threads} threads: {time.time() - begin:.0f} s", flush=True)
    (out / "run.json").write_text(json.dumps(info, indent=1))  # only when complete


def _both(lines, split, root):
    """Per file: {(id, tier): answer} on the CPU and on the GPU, for the inputs asked on the CPU."""
    for file in sorted({x["file"] for x in lines}):
        run, fmt = file.split(":")
        model = run if fmt in ("BF16", "F16") else name(run, fmt)
        path = Path(root) / f"results/check-{model}-{split}/outputs.jsonl"
        gpu = {(x["id"], x["tier"]): x["text"] for x in map(json.loads, saved_lines(path))}
        cpu = {(x["id"], x["tier"]): x["text"] for x in lines if x["file"] == file}
        yield file, cpu, {k: gpu[k] for k in cpu}


def different_answers(lines, split, root=ROOT):
    """Per file: how many inputs got another answer on the CPU than on the GPU, and how many inputs there are."""
    return {file: (sum(gpu[k].strip() != text.strip() for k, text in cpu.items()), len(cpu)) for file, cpu, gpu in _both(lines, split, root)}


def right_answers(lines, split, root=ROOT):
    """Per file: right answers on the CPU and on the GPU, for the same inputs."""
    rows = {r["id"]: r for r in load_split(split)}
    return {file: tuple(sum(judge(rows[i], tier, text)["correct"] for (i, tier), text in side.items()) for side in (cpu, gpu))
            for file, cpu, gpu in _both(lines, split, root)}


def report(lines, info, root=ROOT):
    different, right = different_answers(lines, info["split"], root), right_answers(lines, info["split"], root)
    rows, table = summary(lines), []
    common = {(r["file"], r["threads"]): r["median_ms"] for r in summary([x for x in lines if x["common"]])}
    for r in sorted(rows, key=lambda r: (-max(x["mb"] for x in lines if x["file"].split(":")[0] == r["file"].split(":")[0]),
                                         -next(x["mb"] for x in lines if x["file"] == r["file"]), r["file"], r["threads"])):
        mine = [x for x in lines if (x["file"], x["threads"]) == (r["file"], r["threads"])]
        run, fmt = r["file"].split(":")
        d, n = different[r["file"]]
        table.append([run.removesuffix("-s42"), fmt, f"{mine[0]['mb']:.0f}", str(r["threads"]), f"{r['median_ms']:.0f}",
                      f"{np.median([x['prompt_ms'] for x in mine]):.0f}", f"{np.median([x['answer_ms'] for x in mine]):.0f}",
                      f"{common[r['file'], r['threads']]:.0f}", ", ".join(f"{p:.0f}" for p in r["pass_medians"]) + (" (unsteady)" if r["unsteady"] else ""),
                      f"{d} of {n}", "{} / {}".format(*right[r["file"]])])
    return "\n\n".join([
        "# CPU speed",
        f"Made by `src/speed.py`. One request at a time ({info['cpu']}), a **server CPU on a node shared with other jobs, not a laptop**. "
        "Seed 42, minimal prompt, the GPU hidden. Milliseconds per answer, medians. The 9B answered 40 inputs per pass, the others 200; "
        "compare models with the column for the 40 inputs they share. \"Unsteady\": the passes differ by more than 10%.",
        _table(["Model", "Format", "MB", "Threads", "Time per answer", "Reading the prompt", "Writing the answer", "Time on the 40 shared inputs", "Median of each pass",
                "Answers that differ from the GPU", "Right on the CPU / GPU"], table)]) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs")
    p.add_argument("--split")
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--passes", type=int, default=PASSES)
    p.add_argument("--limit", type=int)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report:
        lines = [json.loads(x) for x in saved_lines(a.report / "requests.jsonl")]
        print(report(lines, json.loads((a.report / "run.json").read_text(encoding="utf-8"))), end="")
    else:
        measure(a.runs.split("+"), a.split, a.work, a.out, a.passes, a.limit)


if __name__ == "__main__":
    main()
