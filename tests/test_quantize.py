from collections import Counter

import pytest

from data import load_split
from evaluate import LLAMA
from quantize import calibration_problem, calibration_rows, formats, make, name


def test_name_puts_the_format_before_the_seed():
    assert name("0.8b-A-s42", "Q4_K_M") == "0.8b-A-Q4_K_M-s42"
    assert name("teacher-9b-lora-lr2e-5-s43", "IQ2_M") == "teacher-9b-lora-lr2e-5-IQ2_M-s43"


def test_only_the_teacher_gets_the_smallest_format():
    assert formats("teacher-9b-lora-lr2e-5-s42") == ["Q8_0", "Q4_K_M", "IQ3_XXS", "IQ2_M"]
    assert formats("2b-A-s42") == ["Q8_0", "Q4_K_M", "IQ3_XXS"]


def test_calibration_uses_training_commands_and_seeds_share_none():
    samples = [{r["id"] for r, _ in calibration_rows(k, 1600)} for k in (1, 2, 3)]
    assert all(len(s) == 1600 for s in samples)
    assert not samples[0] & samples[1] and not samples[0] & samples[2] and not samples[1] & samples[2]
    assert set.union(*samples) <= {r["id"] for r in load_split("train")}


def test_calibration_mixes_the_four_tiers_equally():
    assert set(Counter(t for _, t in calibration_rows(1, 1600)).values()) == {400}


def test_incomplete_calibration_is_a_problem():
    good = "compute_imatrix: computing over 170 chunks, n_ctx=512\n[1]2.1,[2]2.0,\nFinal estimate: PPL = 2.1 +/- 0.1"
    assert calibration_problem(good) is None
    assert "170" in calibration_problem(good.replace("170 chunks", "160 chunks"))
    assert "number" in calibration_problem(good.replace("[2]2.0", "[2]nan"))


def test_make_refuses_to_overwrite(tmp_path):
    out = tmp_path / "x.gguf"
    out.write_text("old")
    with pytest.raises(FileExistsError):
        make(tmp_path / "in.gguf", None, "Q8_0", out)
    assert out.read_text(encoding="utf-8") == "old"


@pytest.mark.skipif(not LLAMA.exists(), reason="llama.cpp is not built")
def test_make_stops_when_llama_quantize_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_LD", "")
    with pytest.raises(RuntimeError, match="llama-quantize"):
        make(tmp_path / "missing.gguf", None, "Q8_0", tmp_path / "x.gguf")
    assert not (tmp_path / "x.gguf").exists()
