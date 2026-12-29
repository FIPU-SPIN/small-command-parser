"""Score every saved answer again and make every report again. Stops with an error if anything differs from the saved files. No GPU.

python src/reproduce.py
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"  # the work is split over processes already; must be set before NumPy is loaded

from data import ROOT, TIERS, load_split, saved_lines
from evaluate import judge, score
from gate import decide

RESULTS = ROOT / "results"
PRINTED = {"main": ["compare.py"], "more_seeds": ["more_seeds.py"], "sensitivity": ["sensitivity.py"], "sizes": ["sizes.py"], "paper_tables": ["paper_tables.py"],
           "speed": ["speed.py", "--report", "results/speed"]}
WRITTEN = {"product_list": ["product_list.py"], "missing_products": ["missing_products.py"], "copied": ["copied.py"]}
TEACHERS = [f"results/baseline-{m}-few_shot-val_a" for m in ("Qwen3.5-9B", "Qwen4-35B-A3B-Q4_K_M")]


def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return math.isclose(a, b, abs_tol=1e-12) if isinstance(a, float) and isinstance(b, float) else a == b


def problem(path):
    """What is wrong with one file of saved answers, or None."""
    folder = path.parent
    rows = load_split(json.loads((folder / "run.json").read_text(encoding="utf-8"))["split"])
    lines = [json.loads(x) for x in saved_lines(folder / "outputs.jsonl")]
    if [(x["id"], x["tier"]) for x in lines] != [(r["id"], t) for r in rows for t in TIERS]:
        return f"{folder.relative_to(ROOT)}: other commands"
    if any(judge(rows[i // 4], x["tier"], x["text"]) != {k: v for k, v in x.items() if k not in ("id", "tier", "text")} for i, x in enumerate(lines)):
        return f"{folder.relative_to(ROOT)}: an answer is scored differently"
    if not same(score(rows, [x["text"] for x in lines]), json.loads((folder / "metrics.json").read_text(encoding="utf-8"))):
        return f"{folder.relative_to(ROOT)}: other metrics"


def run(command):
    done = subprocess.run([sys.executable, str(ROOT / "src" / command[0]), *command[1:]], cwd=ROOT, capture_output=True, encoding="utf-8",
                          env={**os.environ, "PYTHONUTF8": "1"})
    if done.returncode:
        raise SystemExit(f"{command[0]} failed\n{done.stderr}")
    return done.stdout


def report_problem(name):
    path = RESULTS / f"{name}.md"
    before = path.read_text(encoding="utf-8")
    if name in PRINTED:
        after = run(PRINTED[name])
    else:
        run(WRITTEN.get(name) or ["summary.py"])
        after = path.read_text(encoding="utf-8")
        path.write_text(before, encoding="utf-8", newline="\n")
    return None if after == before else f"results/{name}.md differs"


def decision_problem():
    """The report on Qwen4 holds the date it was made, which is left out here."""
    undated = lambda text: re.sub(r"\(\d{4}-\d\d-\d\d\)", "", text)
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(ROOT)
        decide(*TEACHERS, Path(folder) / "new.md")
        new = (Path(folder) / "new.md").read_text(encoding="utf-8")
    return None if undated(new) == undated((RESULTS / "qwen4_decision.md").read_text(encoding="utf-8")) else "results/qwen4_decision.md differs"


def main():
    files = sorted(RESULTS.rglob("outputs.jsonl.gz"))
    with Pool() as pool:
        found = [p for p in pool.imap_unordered(problem, files, chunksize=4) if p]
    print(f"{len(files)} files of saved answers scored again, {len(found)} differ", flush=True)
    with ThreadPoolExecutor(4) as pool:
        reports = list(pool.map(report_problem, [n for n in (*PRINTED, *WRITTEN) if n != "paper_tables"])) + [decision_problem()]
    pictures = {p: p.read_bytes() for p in RESULTS.glob("*.png")}  # drawn again below, but not compared: they depend on the fonts of the computer
    reports += [report_problem("summary"), report_problem("paper_tables")]  # both read other reports, so they come last
    for path, content in pictures.items():
        path.write_bytes(content)
    different = [p for p in reports if p]
    print(f"{len(reports)} reports made again, {len(different)} differ")
    print(*found, *different, sep="\n", end="")
    sys.exit(bool(found or different or not files))


if __name__ == "__main__":
    main()
