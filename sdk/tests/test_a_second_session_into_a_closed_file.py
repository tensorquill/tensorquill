"""A second session appends to a records file an earlier session closed, and its sink fails so that capture stops.

Capture knows a records file only through a sink's `path` attribute (`sink.records_file_of`). The shipped file sink, a
subclass of it, and an object of the script's own that names the file it hands its records to by `path` all read
stopped in every reader. An object of the script's own without `path` leaves capture no file: no end marker is cleared
or written and no stop notice is left, and its one warning alone tells of the stop. Once a record of the second
session reaches the file, the readers of one rank say it was written after the earlier close and the readers of every
rank count the rank current, alike after a stop and a clean close; a stop before any record reaches it leaves the file
reading closed, as the earlier session left it. Each session runs in a process of its own; the readers run here.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import mcp_server, sink

SRC = Path(__file__).resolve().parents[1] / "src"
RUN = "two-sessions"
SESSION = """
import contextlib, json, os, resource, signal, sys, time, warnings
import torch
from torch import nn
import tensorquill

FAIL_FROM = 9
AFTER = 5
BOUND = 300


class Sub(tensorquill.JsonlSink):
    def write(self, records):
        keep = [r for r in records if r.get("step") is None or r["step"] < FAIL_FROM]
        if keep:
            super().write(keep)
        if len(keep) < len(records):
            raise OSError("the records disk is gone")


class Own:
    def __init__(self, inner, fail_from, named):
        self.inner, self.fail_from = inner, fail_from
        if named:
            self.path = inner.path

    def write(self, records):
        if self.fail_from == "first":
            raise OSError("the records disk is gone")
        keep = [r for r in records if self.fail_from is None or r.get("step") is None or r["step"] < self.fail_from]
        if keep:
            self.inner.write(keep)
        if len(keep) < len(records):
            raise OSError("the records disk is gone")

    def close(self):
        self.inner.close()


route, session = sys.argv[1], int(sys.argv[2])
strict = sys.argv[3:] == ["strict"]
path = os.path.join(os.environ["TENSORQUILL_DIR"], "two-sessions.rank0.jsonl")
torch.manual_seed(5)
model = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 1))
opt = torch.optim.SGD(model.parameters(), lr=1e-3)
trained = []
opt.register_step_post_hook(lambda *args: trained.append(1))
given = {}
if session == 2 and route == "subclass":
    given["sink"] = Sub(path)
elif session == 2 and route.startswith("own_"):
    fail_from = None if route.endswith("_closed") else "first" if route == "own_first" else FAIL_FROM
    given["sink"] = Own(tensorquill.JsonlSink(path), fail_from, route.startswith("own_path"))
stopping = session == 2 and not route.endswith("_closed")
start, last = (0, 8) if session == 1 else (6, 11)
step, ran, after = start, 0, None
with contextlib.nullcontext([]) if strict else warnings.catch_warnings(record=True) as said:
    if not strict:
        warnings.simplefilter("always")
    s = tensorquill.init(model, run_id="two-sessions", every=1, start_step=start, heartbeat_seconds=None,
                         stack_seconds=None, quiet=True, **given)
    x, y = torch.randn(8, 4), torch.randn(8, 1)
    while True:
        if stopping:
            if after is None and s.writer_error is not None:
                after = 0
            if after == AFTER:
                break
            if after is None and ran >= BOUND:
                print(f"capture had not stopped after {BOUND} steps")
                sys.exit(3)
            if after is None and step > start:
                s.flush()
                time.sleep(0.02)
        elif step > last:
            break
        if session == 2 and route == "refused" and step == FAIL_FROM:
            s.flush()
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (os.path.getsize(path), resource.RLIM_INFINITY))
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        opt.step()
        ran += 1
        after = None if after is None else after + 1
        step += 1
    s.close()
print(json.dumps({"stopped": [str(w.message) for w in said if "stopped capturing" in str(w.message)],
                  "ran": ran, "trained": len(trained), "after": after}))
"""


def _env(records: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL")}
    env.update(PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1", TENSORQUILL_DIR=str(records), RANK="0",
               LOCAL_RANK="0", WORLD_SIZE="1")
    return env


def _said(done: subprocess.CompletedProcess, stopping: bool) -> dict:
    """What a second session printed: its recorded stop warnings, the steps its loop ran, the optimizer steps taken
    and the steps run after `session.writer_error` was first seen set. A session that stops steps on until then
    (calling `flush()` and yielding 20 ms each step, for at most 300 steps) and then 5 steps more."""
    assert done.returncode == 0, (done.stdout[-1000:], done.stderr[-3000:])
    said = json.loads(done.stdout.strip().splitlines()[-1])
    assert said["trained"] == said["ran"]
    if stopping:
        assert said["after"] == 5, said
    else:
        assert said["ran"] == 6 and said["after"] is None, said
    return said


def _sessions(tmp_path: Path, route: str) -> tuple[Path, dict]:
    """Session 1 (steps 0..8, the default file sink, closed), kept as it was in `first`, and session 2 (from step 6,
    by `route`) in `records`; what session 2 printed."""
    pytest.importorskip("torch")
    records = tmp_path / "records"
    records.mkdir()
    script = tmp_path / "session.py"
    script.write_text(SESSION, encoding="utf-8")
    for session in (1, 2):
        done = subprocess.run([sys.executable, "-B", str(script), route, str(session)], env=_env(records),
                              cwd=tmp_path, capture_output=True, text=True, timeout=600)
        if session == 1:
            assert done.returncode == 0, done.stderr[-3000:]
            assert sink.read_end_marker(records / f"{RUN}.rank0.jsonl")["state"] == "closed"
            shutil.copytree(records, tmp_path / "first")
    said = _said(done, not route.endswith("_closed"))
    assert bool(said["stopped"]) is not route.endswith("_closed"), said
    return records, said


def _stop_words() -> str:
    """The warning a sink that raises OSError("the records disk is gone") at its write gives, in capture's words."""
    from tensorquill import capture, capture_stats

    return (f"TensorQuill stopped capturing for this session: its sink raised "
            f"{capture_stats._short(OSError('the records disk is gone'))}. Training goes on and does not wait; the "
            f"records written before that are kept, the steps still queued for the writer are passed over, "
            + capture.STOP_SAID)


def _readers(monkeypatch, capsys, tmp_path: Path, records: Path, name: str = "out") -> dict:
    """What each reader of the records says of rank 0: its end where the reader states one, and its state."""
    out = tmp_path / name
    for folder in (out, out / "rep", out / "rep0"):
        folder.mkdir()

    def command(*args: str) -> str:
        monkeypatch.setattr(sys, "argv", ["tensorquill", *args])
        capsys.readouterr()
        try:
            ev.main()
        except SystemExit:
            pass
        return capsys.readouterr().out

    command(str(records), "--rank", "0", "-o", str(out / "one.json"))
    command(str(records), "--rank", "all", "-o", str(out / "all.json"))
    command("report", str(records), "-o", str(out / "rep") + "/")
    command("report", str(records), "--rank", "0", "-o", str(out / "rep0") + "/")
    copy = out / "copy"
    shutil.copytree(records, copy)
    command("compare", str(records), str(copy), "-o", str(out / "compare.json"))
    listed = json.loads(command("runs", str(records), "--json"))[0]
    one = json.loads((out / "one.json").read_text())
    every = json.loads((out / "all.json").read_text())
    report = json.loads(next((out / "rep").glob("*.report.json")).read_text())
    rank0 = json.loads(next((out / "rep0").glob("*.report.json")).read_text())
    compared = json.loads((out / "compare.json").read_text())
    incidents = mcp_server.list_incidents(mcp_server.Source(records / f"{RUN}.rank0.jsonl"), {})
    status = mcp_server.get_all_ranks_status(mcp_server.Source(records), {})
    return {
        "rank_end": one["run_end"]["state"],
        "rank_report_end": rank0["progress"]["run_end"]["state"],
        "listing_end": listed["end"]["state"],
        "listing_stopped": listed["end"].get("capture_stopped_ranks"),
        "all_unknown": every["unknown_ranks"],
        "all_detection": every["ranks"][0]["detection"]["state"],
        "report_rank_state": report["scope"]["rank_states"][0]["state"],
        "compare_state": compared["runs"][0]["run_state"],
        "incidents_state": incidents["run_state"]["state"],
        "status_state": (status.get("run_state") or {}).get("state"),
        "status_reports": sorted(entry["state"] for entry in status.get("reports") or ()),
    }


STOPPED = {"rank_end": "capture_stopped", "rank_report_end": "capture_stopped", "listing_end": "not_closed",
           "listing_stopped": [0], "all_unknown": [0], "all_detection": "capture_stopped",
           "report_rank_state": "capture_stopped", "compare_state": "unknown", "incidents_state": "unknown",
           "status_state": "unknown", "status_reports": ["capture_stopped"]}


@pytest.mark.parametrize("route", [
    pytest.param("refused", marks=pytest.mark.skipif(sys.platform == "win32", reason="no file-size limit on Windows")),
    "subclass", "own_path"])
def test_a_stop_through_the_file_sink_or_an_object_that_names_its_file_reads_stopped_in_every_reader(
        tmp_path, monkeypatch, capsys, route):
    """The shipped file sink with its write refused by the operating system (a file-size limit, nothing of
    TensorQuill patched), a subclass of it whose write raises, and an object of the script's own that names its
    file by `path` and hands its records on to a `JsonlSink`: every reader gives the same answer for each."""
    records, said = _sessions(tmp_path, route)
    assert len(said["stopped"]) == 1
    if route != "refused":
        assert said["stopped"] == [_stop_words()]
    assert not sink.end_marker_path(records / f"{RUN}.rank0.jsonl").exists()
    assert sink.stop_notice_path(records / f"{RUN}.rank0.jsonl").exists()
    assert _readers(monkeypatch, capsys, tmp_path, records) == STOPPED


def test_a_clean_close_through_an_object_that_names_its_file_reads_closed(tmp_path, monkeypatch, capsys):
    records, said = _sessions(tmp_path, "own_path_closed")
    assert said["stopped"] == []
    assert sink.read_end_marker(records / f"{RUN}.rank0.jsonl")["state"] == "closed"
    found = _readers(monkeypatch, capsys, tmp_path, records)
    assert found["rank_end"] == found["rank_report_end"] == found["listing_end"] == "closed"
    assert found["all_unknown"] == [] and not found["listing_stopped"]


def _not_known_to_have_finished(found: dict) -> None:
    assert found["rank_end"] == found["rank_report_end"] == "written_after_close"
    assert found["listing_end"] == "not_closed"
    assert found["all_unknown"] == [] and not found["listing_stopped"]
    assert found["all_detection"] == found["report_rank_state"] == "current"
    assert found["status_reports"] == ["current"]
    assert "closed" not in found.values() and "capture_stopped" not in found.values()
    assert found["compare_state"] == found["incidents_state"] == found["status_state"] == "degraded"


def test_a_stop_behind_an_object_without_path_is_warned_once_and_reads_current(tmp_path, monkeypatch, capsys):
    """Capture knows no file: it clears no end marker and leaves no stop notice. The stop is told by one warning, in
    the words a file sink's stop gives, and by nothing at the 5 steps run after it was taken or at `close()`; every
    step trains, also under `python -W error`. The readers of one rank say the file was written after the earlier
    close; the readers of every rank count the rank current and judge it on its stored steps."""
    records, said = _sessions(tmp_path, "own_object")
    assert said["stopped"] == [_stop_words()]
    assert sink.read_end_marker(records / f"{RUN}.rank0.jsonl")["state"] == "written_after_close"
    assert not sink.stop_notice_path(records / f"{RUN}.rank0.jsonl").exists()
    _not_known_to_have_finished(_readers(monkeypatch, capsys, tmp_path, records))
    strict = tmp_path / "strict"
    strict.mkdir()
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which `-W error` would turn
    # into a failed import before TensorQuill runs. Only that message is let through; every other warning is an error.
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-B",
                           str(tmp_path / "session.py"), "own_object", "2", "strict"], env=_env(strict), cwd=tmp_path,
                          capture_output=True, text=True, timeout=600)
    assert _said(done, True)["stopped"] == []
    assert done.stderr.count("TensorQuill stopped capturing") == 1, done.stderr[-3000:]
    alone = _readers(monkeypatch, capsys, tmp_path, strict, "out-strict")
    assert alone["rank_end"] == alone["rank_report_end"] == alone["listing_end"] == "not_closed"
    assert alone["all_detection"] == alone["report_rank_state"] == "current" and alone["all_unknown"] == []
    assert alone["compare_state"] == alone["incidents_state"] == alone["status_state"] == "healthy"


def test_a_clean_close_behind_an_object_without_path_reads_as_a_stop_does(tmp_path, monkeypatch, capsys):
    records, said = _sessions(tmp_path, "own_object_closed")
    assert said["stopped"] == []
    _not_known_to_have_finished(_readers(monkeypatch, capsys, tmp_path, records))


def test_a_clean_close_behind_an_object_without_path_into_a_fresh_file_reads_as_a_stop_does(
        tmp_path, monkeypatch, capsys):
    """With no earlier session the clean close leaves no end marker and no stop notice, and every reader gives the
    answers the stop behind such an object gives in a fresh file under `python -W error`
    (`test_a_stop_behind_an_object_without_path_is_warned_once_and_reads_current`)."""
    pytest.importorskip("torch")
    records = tmp_path / "records"
    records.mkdir()
    script = tmp_path / "session.py"
    script.write_text(SESSION, encoding="utf-8")
    done = subprocess.run([sys.executable, "-B", str(script), "own_object_closed", "2"], env=_env(records),
                          cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert _said(done, False)["stopped"] == []
    assert not sink.end_marker_path(records / f"{RUN}.rank0.jsonl").exists()
    assert not sink.stop_notice_path(records / f"{RUN}.rank0.jsonl").exists()
    alone = _readers(monkeypatch, capsys, tmp_path, records)
    assert alone["rank_end"] == alone["rank_report_end"] == alone["listing_end"] == "not_closed"
    assert alone["all_detection"] == alone["report_rank_state"] == "current" and alone["all_unknown"] == []
    assert alone["compare_state"] == alone["incidents_state"] == alone["status_state"] == "healthy"


def test_a_stop_before_any_record_reaches_a_closed_file_leaves_it_as_the_earlier_session_left_it(
        tmp_path, monkeypatch, capsys):
    """The object without `path` raises at its first write, so nothing of the second session reaches the file and
    no end marker is cleared: the file and its marker are the earlier session's, and every reader reads them as it
    read them after the earlier session, the readers of one rank as closed."""
    records, said = _sessions(tmp_path, "own_first")
    assert said["stopped"] == [_stop_words()]
    first = tmp_path / "first"
    assert sink.read_end_marker(records / f"{RUN}.rank0.jsonl")["state"] == "closed"
    for name in (f"{RUN}.rank0.jsonl", f"{RUN}.rank0.end.json"):
        assert (records / name).read_bytes() == (first / name).read_bytes()
    assert not sink.stop_notice_path(records / f"{RUN}.rank0.jsonl").exists()
    found = _readers(monkeypatch, capsys, tmp_path, records)
    assert found["rank_end"] == found["rank_report_end"] == found["listing_end"] == "closed"
    assert found == _readers(monkeypatch, capsys, tmp_path, first, "out-first")
