import json

import pytest

from data import answer_text, load_split, truth
from speed import check_gpu_hidden, different_answers, inputs, log_shows_gpu, order, report, right_answers, summary


def test_inputs_are_50_commands_with_all_actions():
    items = inputs(load_split("test"))
    assert len(items) == 200 and len({r["id"] for r, _ in items}) == 50
    few = inputs(load_split("test"), commands=10)  # for the 9B
    assert len(few) == 40 and all(x in items for x in few)
    every = {r["ground_truth_action"] for r in load_split("test")}
    assert {r["ground_truth_action"] for r, _ in items} == every == {r["ground_truth_action"] for r, _ in few}


def test_every_pass_visits_every_file_and_thread_count_once():
    plan = order(["a", "b", "c"], (4, 8), 3)
    assert len(plan) == 18 and len(set(plan)) == 18
    assert [p for p, _, _ in plan] == sorted(p for p, _, _ in plan)
    assert plan == order(["a", "b", "c"], (4, 8), 3)
    assert [x[1:] for x in plan[:6]] != [x[1:] for x in plan[6:12]]


def test_summary_reports_the_median_and_the_spread_between_passes():
    lines = [{"file": "a", "threads": 4, "pass": p, "ms": ms} for p, ms in ((1, 100), (1, 120), (2, 110), (2, 130), (3, 200), (3, 220))]
    row = summary(lines)[0]
    assert row["median_ms"] == 125 and row["pass_medians"] == [110, 120, 210]
    assert row["unsteady"] and not summary(lines[:4])[0]["unsteady"]  # more than 10% between passes


def test_stops_if_a_gpu_is_visible(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="GPU"):
        check_gpu_hidden()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with pytest.raises(RuntimeError, match="GPU"):
        check_gpu_hidden()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    check_gpu_hidden()


def test_a_server_that_uses_the_gpu_is_noticed():
    assert log_shows_gpu("load_tensors: offloaded 25/25 layers to GPU")
    assert log_shows_gpu("load_tensors:        CUDA0 model buffer size =  1436.03 MiB")
    assert not log_shows_gpu("load_tensors: offloaded 0/25 layers to GPU\nload_tensors:   CPU_Mapped model buffer size =  1436.03 MiB")


def test_report_compares_the_answers_with_the_gpu(tmp_path):
    line = {"file": "0.8b-A-s42:Q4_K_M", "mb": 524.0, "threads": 4, "ms": 100.0, "prompt_ms": 40.0, "answer_ms": 60.0, "answer_tokens": 15, "tier": "tier_0_clean"}
    folder = tmp_path / "results/check-0.8b-A-Q4_K_M-s42-test"
    folder.mkdir(parents=True)
    gold = {r["id"]: answer_text(truth(r)) for r in load_split("test")[:3]}
    a, b, c = gold
    gpu = {a: gold[a], b: gold[b], c: "wrong"}
    (folder / "outputs.jsonl").write_text("".join(json.dumps({"id": i, "tier": "tier_0_clean", "text": t}) + "\n" for i, t in gpu.items()))
    lines = [dict(line, id=i, text=t, common=True, **{"pass": p}) for p in (1, 2) for i, t in ((a, gold[a]), (b, "wrong"), (c, "also wrong"))]
    assert different_answers(lines, "test", tmp_path) == {"0.8b-A-s42:Q4_K_M": (2, 3)}
    assert right_answers(lines, "test", tmp_path) == {"0.8b-A-s42:Q4_K_M": (1, 2)}  # CPU, GPU
    text = report(lines, {"split": "test", "host": "node", "cpu": "EPYC"}, tmp_path)
    assert "| 0.8b-A | Q4_K_M | 524 |" in text and "| 2 of 3 | 1 / 2 |" in text
