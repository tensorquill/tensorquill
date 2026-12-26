"""The trigger's payload names a run's private names as the printed lines do (cleaned), not as the records hold them."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tensorquill.evidence import watch
from tensorquill.trigger import Trigger


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "*")


def test_the_webhook_carries_a_private_name_of_the_run_as_the_printed_lines_show_it(tmp_path):
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        hidden = "/Users/someone/private-project/shard.weight"
        rows = [{"run_id": "r", "rank": 0, "attempt": 1, "step": s, "grad_norm": 1.0} for s in range(40)]
        rows[30] = {**rows[30], "grad_norm": "nan", "grad_norms": {hidden: "nan"}}
        source = tmp_path / "w.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows))
        out = watch(source, interval=0.0, polls=4, trigger=Trigger(webhook=f"http://127.0.0.1:{server.server_port}/h"))
    finally:
        server.shutdown()
        server.server_close()
    (body,) = bodies
    assert b"private-project" not in body
    sent = json.loads(body)
    assert sent["incident"]["gradients"] == ["<redacted:private_path>"]
    assert sent["summary"] == "NaN or Inf at step 30 in <redacted:private_path>"
    assert json.loads(out.read_text())["incidents"][0]["gradients"] == [hidden]  # the evidence file keeps the name
