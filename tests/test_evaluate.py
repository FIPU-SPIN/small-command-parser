import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import gguf
import numpy as np
import pytest

from data import TIERS, answer_text, truth
from evaluate import LLAMA, complete_all, correct_matrix, gguf_info, run_eval, score

ROW = {
    "id": "c1", "ground_truth_action": "add", "ground_truth_product": "beef brisket", "ground_truth_quantity": "14",
    "tier_0_clean": "Grab fourteen beef brisket.", "tier_1_lexical": "grb fourteen bf brskt pls",
    "tier_2_conversational": "So, uh, yeah, put fourteen beef brisket, I think.",
    "tier_3_cognitive": "Pop in 21 beef brisket, no sorry, fourteen.", "tier_3_wrong_quantity": "21",
}
ROWS_10 = [dict(ROW, id=f"c{i}") for i in range(10)]
GOLD = answer_text(truth(ROW))
COPIED_MISSPELLING = '{"action":"add","product":"bf brskt","quantity":14}'
WRONG_QUANTITY = '{"action":"add","product":"beef brisket","quantity":21}'


def number_prompt(command):
    return [1, 2, 3]


class FakeServer:
    """Speaks the part of llama-server's /completion that we use."""

    def __init__(self):
        outer = self
        self.limit, self.seen, self.lock, self.requests = None, 0, threading.Lock(), []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    outer.seen += 1
                    outer.requests.append(body)
                    broken = outer.limit is not None and outer.seen > outer.limit
                self.send_response(500 if broken else 200)
                self.end_headers()
                if not broken:
                    self.wfile.write(json.dumps({"content": outer.answer(body)}).encode())

            def log_message(self, *args):
                pass

        self.answer = lambda body: GOLD
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def fail_after(self, n):
        self.limit = n


@pytest.fixture
def fake_server():
    server = FakeServer()
    yield server
    server.http.shutdown()
    server.http.server_close()


def test_answers_come_back_in_input_order(fake_server):
    fake_server.answer = lambda body: str(body["prompt"][0])
    assert complete_all(fake_server.port, [[i] for i in range(50)]) == [str(i) for i in range(50)]


def test_requests_are_greedy_and_limited(fake_server):
    complete_all(fake_server.port, [[1]])
    sent = fake_server.requests[0]
    assert (sent["temperature"], sent["n_predict"], sent["cache_prompt"]) == (0, 64, False)


def test_local_server_is_reached_despite_the_cluster_proxy(fake_server, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    assert complete_all(fake_server.port, [[1]]) == [GOLD]


def test_server_failure_leaves_no_metrics(fake_server, tmp_path):
    fake_server.fail_after(3)
    with pytest.raises(RuntimeError):
        run_eval(fake_server.port, ROWS_10, tmp_path / "r", number_prompt)
    assert not (tmp_path / "r/metrics.json").exists()


def test_refuses_existing_run(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "r/metrics.json").write_text("{}")
    with pytest.raises(FileExistsError):
        run_eval(0, ROWS_10, tmp_path / "r", number_prompt)


def test_finished_run_can_be_read_back(fake_server, tmp_path):
    fake_server.answer = lambda body: GOLD
    metrics = run_eval(fake_server.port, ROWS_10, tmp_path / "r", number_prompt, {"model": "m", "seed": 42})
    assert metrics["emr"] == 1.0 and json.loads((tmp_path / "r/metrics.json").read_text(encoding="utf-8")) == metrics
    matrix = correct_matrix(tmp_path / "r")
    assert matrix.shape == (10, 4) and matrix.all()
    info = json.loads((tmp_path / "r/run.json").read_text(encoding="utf-8"))
    assert (info["model"], info["seed"], info["inputs"]) == ("m", 42, 40)
    assert {"date", "host", "seconds"} <= info.keys()


def test_score_counts():
    m = score([ROW], [GOLD, COPIED_MISSPELLING, "not json", WRONG_QUANTITY])
    assert m["emr"] == 0.25 and m["valid_json"] == 0.75
    assert m["emr_by_tier"] == dict(zip(TIERS, [1.0, 0.0, 0.0, 0.0]))
    assert m["field_accuracy"] == {"action": 0.75, "product": 0.5, "quantity": 0.5}
    assert m["tier1_copied"] == 1 and m["tier3_wrong_quantity"] == 1


def test_wrong_quantity_is_skipped_without_the_column():
    row = {k: v for k, v in ROW.items() if k != "tier_3_wrong_quantity"}
    assert score([row], [GOLD] * 4)["tier3_wrong_quantity"] is None


def test_score_refuses_missing_answers():
    with pytest.raises(ValueError):
        score([ROW], [GOLD] * 3)


def test_gguf_info_counts_parameters_and_bits(tmp_path):
    path = tmp_path / "m.gguf"
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_tensor("blk.0.x", np.zeros((100, 100), np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    info = gguf_info(path)
    assert info["parameters"] == 10_000 and info["bits_per_weight"] == pytest.approx(32, abs=0.5)
    assert info["file_mb"] == pytest.approx(path.stat().st_size / 1e6)


def test_run_keeps_the_code_version_it_started_with(fake_server, tmp_path, monkeypatch):
    import evaluate
    started_with = evaluate.CODE_AT_START
    monkeypatch.setattr(evaluate, "code_version", lambda: "committed-while-running")
    run_eval(fake_server.port, ROWS_10, tmp_path / "r", number_prompt)
    assert json.loads((tmp_path / "r/run.json").read_text(encoding="utf-8"))["code"] == started_with


@pytest.mark.skipif(not LLAMA.exists(), reason="llama.cpp is not built")
def test_model_info_names_the_engine_and_the_size(tmp_path):
    import gguf
    import numpy as np
    from evaluate import model_info
    path = tmp_path / "m.gguf"
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_tensor("a", np.zeros((4, 8), np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    info = model_info(path)
    assert info["llama_cpp"].startswith("b") and info["parameters"] == 32 and info["file_mb"] > 0
