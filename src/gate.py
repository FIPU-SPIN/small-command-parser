"""Decide whether Qwen4 joins as a second teacher, and write the decision down.

python src/gate.py results/<9B run> results/<Qwen4 run> results/qwen4_decision.md
"""
import json
import sys
from datetime import date
from pathlib import Path

from data import TIERS, saved_lines
from evaluate import correct_matrix
from stats import bootstrap_diff, qwen4_joins


def ids(run_dir):
    return [json.loads(line)["id"] for line in saved_lines(Path(run_dir) / "outputs.jsonl")]


def decide(nine_dir, qwen4_dir, out):
    if ids(nine_dir) != ids(qwen4_dir):
        raise ValueError("the two runs were not made on the same commands")
    nine, qwen4 = correct_matrix(nine_dir), correct_matrix(qwen4_dir)
    result = qwen4_joins(nine, qwen4)
    diff, lo, hi = (100 * x for x in bootstrap_diff(qwen4, nine))
    m9, m4 = (json.loads((Path(d) / "metrics.json").read_text(encoding="utf-8")) for d in (nine_dir, qwen4_dir))
    rows = [("All tiers", m9["emr"], m4["emr"])] + [(t, m9["emr_by_tier"][t], m4["emr_by_tier"][t]) for t in TIERS]
    rows.append(("Valid JSON", m9["valid_json"], m4["valid_json"]))
    table = "\n".join(f"| {name} | {100 * a:.1f} | {100 * b:.1f} |" for name, a, b in rows)
    Path(out).write_text(f"""# Does Qwen4 join as a second teacher?

Qwen4 joins: **{"yes" if result["joins"] else "no"}** ({date.today().isoformat()})

Rule: significantly better on Tier 1 (exact McNemar, p < 0.05) and at most 1 point worse overall.
Both teachers few-shot, {len(nine)} validation commands x 4 tiers. Qwen3.5 9B at 16-bit, Qwen4 at 4-bit.

| Correct (%) | Qwen3.5 9B | Qwen4 35B |
|---|---|---|
{table}

- Tier 1 difference: {result["tier1_diff"]:+.1f} points, p = {result["tier1_p"]:.4f}
- Overall difference: {diff:+.1f} points (95% interval {lo:+.1f} to {hi:+.1f})
- Runs: `{nine_dir}`, `{qwen4_dir}`
""", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(decide(*sys.argv[1:4])))
    print(Path(sys.argv[3]).read_text(encoding="utf-8"))
