import json

import pytest

from data import TIERS
from gate import decide


def write_run(folder, wrong_tier1, first_id=0, commands=200):
    folder.mkdir()
    with open(folder / "outputs.jsonl", "w") as f:
        for i in range(commands):
            for t in TIERS:
                f.write(json.dumps({"id": f"c{first_id + i}", "tier": t, "correct": not (t == TIERS[1] and i < wrong_tier1)}) + "\n")
    (folder / "metrics.json").write_text(json.dumps({"emr": 0.9, "emr_by_tier": {t: 0.9 for t in TIERS}, "valid_json": 1.0}))
    return folder


def test_decision_is_written_down(tmp_path):
    result = decide(write_run(tmp_path / "nine", 60), write_run(tmp_path / "qwen4", 20), tmp_path / "decision.md")
    assert result["joins"] is True and result["tier1_diff"] == pytest.approx(20)
    assert "Qwen4 joins: **yes**" in (tmp_path / "decision.md").read_text(encoding="utf-8")


def test_no_is_written_down_too(tmp_path):
    decide(write_run(tmp_path / "nine", 20), write_run(tmp_path / "qwen4", 20), tmp_path / "decision.md")
    assert "Qwen4 joins: **no**" in (tmp_path / "decision.md").read_text(encoding="utf-8")


def test_refuses_runs_on_different_commands(tmp_path):
    with pytest.raises(ValueError, match="same commands"):
        decide(write_run(tmp_path / "nine", 20), write_run(tmp_path / "qwen4", 20, first_id=5), tmp_path / "decision.md")
