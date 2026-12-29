"""Generate answers with llama.cpp and score them. One run = one folder in results/, never overwritten.

python src/evaluate.py --gguf M.gguf --tokenizer Qwen/Qwen3.5-9B --split val_a --prompt few_shot --out results/x
"""
import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from data import ROOT, TIERS, load_split, render_ids, saved_lines, truth
from main_runs import check_lock
from scoring import extract_json, matches_ground_truth, normalize_text

LLAMA = ROOT / "tools/llama.cpp"
MAX_NEW = 64
PARALLEL = 8
FIELDS = ("action", "product", "quantity")


def to_gguf(model_dir, out, outtype="bf16"):
    """Convert a Transformers model folder to a 16-bit GGUF file."""
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    command = [sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(model_dir), "--outtype", outtype, "--outfile", str(out)]
    if config["model_type"].startswith("qwen3_5"):
        command.append("--no-mtp")  # unused block: inflates the file and has no calibration data
    subprocess.run(command, check=True)
    return Path(out)


def gguf_info(path):
    from gguf import GGUFReader
    parameters = sum(int(t.n_elements) for t in GGUFReader(path).tensors)
    size = Path(path).stat().st_size
    return {"file_mb": size / 1e6, "parameters": parameters, "bits_per_weight": size * 8 / parameters}


def model_info(gguf):
    """What every scored run records about its model file and the engine."""
    tag = subprocess.run(["git", "-C", str(LLAMA), "describe", "--tags"], capture_output=True, text=True).stdout.strip()
    return {"llama_cpp": tag, **gguf_info(gguf)}


@contextmanager
def serve(gguf, log_path, extra=()):
    """Start llama-server on a free port, wait until it is ready, stop it at the end."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    binary = LLAMA / "build/bin/llama-server"
    command = [str(binary), "-m", str(gguf), "-ngl", "99", "-fa", "on", "--parallel", str(PARALLEL), "-c", "8192",
               "--port", str(port), *extra]
    env = dict(os.environ, LD_LIBRARY_PATH=os.environ["LLAMA_LD"])
    with open(log_path, "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.time() + 900
            while True:
                if process.poll() is not None or time.time() > deadline:
                    tail = "\n".join(Path(log_path).read_text(errors="replace").splitlines()[-15:])
                    raise RuntimeError(f"llama-server did not start, see {log_path}\n{tail}")
                try:
                    with _open(f"http://127.0.0.1:{port}/health", timeout=5):
                        break
                except OSError:
                    time.sleep(1)
            yield port
        finally:
            process.terminate()
            process.wait()


def _open(request, timeout):
    # The cluster proxy must never see requests to the local server
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout)


def complete_all(port, prompts):
    """Greedy answers in input order. Raises RuntimeError if any request fails."""
    def complete(ids):
        body = json.dumps({"prompt": ids, "n_predict": MAX_NEW, "temperature": 0, "cache_prompt": False}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"})
        with _open(request, timeout=600) as response:
            return json.load(response)["content"]

    pool = ThreadPoolExecutor(PARALLEL)
    try:
        return list(pool.map(complete, prompts))
    except Exception as error:
        raise RuntimeError(f"evaluation stopped, a request failed: {error}") from error
    finally:
        pool.shutdown(cancel_futures=True)


def judge(row, tier, text):
    """Everything we count about one answer."""
    gold = truth(row)
    result = {"valid": False, "correct": False, "copied": None, "distractor": False, **{f: False for f in FIELDS}}
    try:
        answer = extract_json(text)
    except ValueError:
        return result
    result["valid"], result["correct"] = True, bool(matches_ground_truth(answer, gold))
    result["action"] = normalize_text(answer["action"]) == normalize_text(gold["action"])
    result["product"] = normalize_text(answer["product"]) == normalize_text(gold["product"])
    result["quantity"] = answer["quantity"] == gold["quantity"]
    if not result["product"]:
        result["copied"] = normalize_text(answer["product"]) in normalize_text(row[tier])
    result["distractor"] = str(answer["quantity"]) == str(row.get("tier_3_wrong_quantity"))
    return result


def score(rows, texts):
    """Metrics for answers ordered by command, then tier."""
    inputs = [(row, tier) for row in rows for tier in TIERS]
    if len(inputs) != len(texts):
        raise ValueError(f"{len(texts)} answers for {len(inputs)} inputs")
    judged = [(tier, judge(row, tier, text)) for (row, tier), text in zip(inputs, texts)]

    def rate(key, tier=None):
        return float(np.mean([j[key] for t, j in judged if tier in (None, t)]))

    copied = [j["copied"] for t, j in judged if t == TIERS[1] and j["copied"] is not None]
    return {
        "emr": rate("correct"),
        "emr_by_tier": {t: rate("correct", t) for t in TIERS},
        "field_accuracy": {f: rate(f) for f in FIELDS},
        "valid_json": rate("valid"),
        # share of the wrong Tier 1 products that were copied from the noisy command
        "tier1_copied": float(np.mean(copied)) if copied else None,
        # share of Tier 3 answers that give the corrected-away quantity (held-out test only)
        "tier3_wrong_quantity": rate("distractor", TIERS[3]) if "tier_3_wrong_quantity" in rows[0] else None,
    }


def code_version():
    """Commit of this project; ends in -dirty if a tracked file was changed since."""
    done = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True)
    return done.stdout.strip()


CODE_AT_START = code_version()  # a long run must not pick up later commits


def run_eval(port, rows, out_dir, render, info=None):
    """Answer and score all tiers of all rows. Writes nothing but the final results, and only when complete."""
    out_dir = Path(out_dir)
    if (out_dir / "metrics.json").exists():
        raise FileExistsError(f"{out_dir} already holds a finished run")
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    texts = complete_all(port, [render(row[tier]) for row in rows for tier in TIERS])
    metrics = score(rows, texts)
    details = {"inputs": len(texts), "seconds": round(time.time() - start, 1), "host": platform.node(),
               "date": datetime.now().isoformat(timespec="seconds"),
               "code": CODE_AT_START,
               "versions": {p: version(p) for p in ("torch", "transformers", "peft")}, **(info or {})}
    inputs = [(row, tier) for row in rows for tier in TIERS]
    with open(out_dir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for (row, tier), text in zip(inputs, texts):
            f.write(json.dumps({"id": row["id"], "tier": tier, "text": text, **judge(row, tier, text)}, ensure_ascii=False) + "\n")
    (out_dir / "run.json").write_text(json.dumps(details, indent=1))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


def correct_matrix(run_dir):
    """Right or wrong as [commands, tiers], in the order of the split."""
    lines = saved_lines(Path(run_dir) / "outputs.jsonl")
    return np.array([json.loads(line)["correct"] for line in lines], bool).reshape(-1, len(TIERS))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--split", choices=["train", "tune", "val_a", "val_b", "test", "tune_typos", "test_typos"], required=True)
    p.add_argument("--prompt", choices=["minimal", "few_shot"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server-args", default="", help="extra llama-server arguments, space separated")
    a = p.parse_args()
    check_lock(a.split)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if (a.out / "metrics.json").exists():
        raise FileExistsError(f"{a.out} already holds a finished run")
    a.out.mkdir(parents=True, exist_ok=True)
    info = {"model": a.gguf.name, "tokenizer": a.tokenizer, "split": a.split, "prompt": a.prompt,
            "server_args": a.server_args, **model_info(a.gguf)}
    with serve(a.gguf, a.out / "server.log", a.server_args.split()) as port:
        metrics = run_eval(port, load_split(a.split), a.out, lambda command: render_ids(tok, a.prompt, command), info)
    print("RESULT", a.out.name, json.dumps(metrics))


if __name__ == "__main__":
    main()
