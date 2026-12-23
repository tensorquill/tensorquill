"""A rejected weight reduction on one rank of two: from the records files to every reader, and, where the server is
served, the same through Flight, the store, the judge and the page."""

import json
import subprocess
from pathlib import Path

from tensorquill import evidence as ev
from tensorquill import evidence_status, mcp_server
from tensorquill.trigger import Trigger

from _judge_harness import HAS_BINARY, HAS_PYARROW, judged, start_server
from test_batch_plan_judge import write
from test_capture_stopped_every_reader import _command
from test_judge_cross_and_bad_parts import _wait
from test_reader_evidence import _serving
from test_whole_norms import two_ranks

REASON = "weight norm reduction raised NotImplementedError"


def _all_ranks(source, output, monkeypatch, capsys):
    """What the command, the MCP server and the trigger say of both ranks, from their files or a store's run."""
    summary = _command(monkeypatch, capsys, str(source), "--rank", "all", "-o", str(output))
    view = json.loads(output.read_text())
    assert view["run_state"]["state"] == "degraded"
    assert REASON in summary
    block = view["whole_norms"]
    assert block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 5.0
    assert "w" not in block["groups"][0].get("weights", {}).get("params", {})
    assert any(g["ranks"] == [1] and g["parameters"] == ["w"] and g["step"] == 3
               for g in block["not_checked"])
    status = mcp_server.get_all_ranks_status(mcp_server.Source(source), {})
    assert status["whole_norms"] == block
    assert status["run_state"]["state"] == "degraded"
    trigger = Trigger("false", kinds=["stalled_weights"])
    trigger.look(view, output)
    assert trigger._run_state == "degraded" and not trigger._units


def _files(paths, output, monkeypatch, capsys):
    """Each rank's file read back alone: the rank that refused, and the other, which its refusal does not touch."""
    last = ev.load_records(paths[1])[-1]
    assert last["weights_not_read"] == {"w": REASON} and last["weight_norms"] == {"b": 2.0}
    for rank, value in ((0, "checked"), (1, "unavailable")):
        printed = _command(monkeypatch, capsys, str(paths[rank]), "-o", str(output))
        evidence = json.loads(output.read_text())
        assert evidence["kind_checks"]["stalled_weights"]["value"] == value
        assert evidence["kind_checks"]["grad_spike"]["value"] == "checked"
        gaps = [item for item in evidence.get("not_checked", []) if item["check"] == "weight_norms"]
        assert [(gap["step"], gap["parameters"]) for gap in gaps] == ([(3, ["w"])] if rank else [])
        assert (REASON in printed) == bool(rank)
    assert evidence["run_state"]["state"] == "degraded"


def _served(tmp_path, paths, output, monkeypatch, capsys):
    from tensorquill.flight import send_file

    store = tmp_path / "store"
    run = store / "runs/r"
    server = start_server(store, "--watchdog-seconds", "0.2")
    try:
        for rank, path in paths.items():
            assert send_file(path, server.endpoint, "r", rank)
        assert send_file(paths[1], server.endpoint, "r", 1)
        _wait(lambda: judged(store, "r", {0: 3, 1: 3}), "both reports")
        _wait(lambda: ((ev.read_watchdog(run / "watchdog.json") or {}).get("replica") or {}).get("whole_norms"),
              "the joint report")
        last = ev.load_records(run, rank=1)[-1]
        assert last["weights_not_read"] == {"w": REASON}
        assert last["weight_norms"] == {"b": 2.0}
        reports = [ev.read_server_report(run / f"rank={rank}")["report"] for rank in paths]
        assert reports[0]["kind_checks"]["stalled_weights"]["value"] == "checked"
        refused = reports[1]["kind_checks"]["stalled_weights"]
        assert refused["value"] == "unavailable" and REASON in refused["reason"]
        folder = run / "rank=1"
        read_back = evidence_status._report_evidence(folder, ev.read_server_report(folder), None)
        assert read_back["not_checked"] == ev.build_evidence(paths[1])["not_checked"]

        _all_ranks(run, output, monkeypatch, capsys)

        page = Path(__file__).resolve().parents[2] / "server/ui/js/logic/checked.js"
        script = """
            import { readFileSync } from 'node:fs';
            const { checkedParts } = await import(process.argv[1]);
            console.log(JSON.stringify(checkedParts(JSON.parse(readFileSync(0, 'utf8')), [], {}, false)));
        """
        result = subprocess.run(["node", "--input-type=module", "-e", script, page.as_uri()],
                                input=json.dumps(reports), capture_output=True, text=True, check=True)
        checks = json.loads(result.stdout)
        assert "stalled_weights" not in checks["clear"]
        gap, = [item for item in checks["notChecked"] if item["kind"] == "stalled_weights"]
        assert gap["ranks"] == [1] and REASON in gap["reason"]
    finally:
        assert server.terminate() == 0


def test_weight_refusal_survives_store_and_readers(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    rows = two_ranks(range(4), weights={
        3: {0: {"w": 6.0}, 1: {"b": 2.0}},
    }, extra={(0, 3): {"weights_unchanged": []}, (1, 3): {"weights_not_read": {"w": REASON}}})
    paths = {}
    for rank, records in rows.items():
        for row in records:
            row["ts"] = float(row["step"])
        paths[rank] = write(tmp_path / "records", records, end=True)
    output = tmp_path / "evidence.json"
    _files(paths, output, monkeypatch, capsys)
    _all_ranks(tmp_path / "records", output, monkeypatch, capsys)
    if _serving():
        assert HAS_BINARY and HAS_PYARROW, "the served checks need the server binary and pyarrow"
        _served(tmp_path, paths, output, monkeypatch, capsys)
