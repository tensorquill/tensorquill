"""The cases of `WAVE_AS_CONTRACT.md` (the folder route): `fixtures/folder_route/cases.json`.

The conversion and line cases exercise the Python sender. The folder tests cover end markers, stop
notices, beats, closing at exit, and a real server reading and resuming a folder without modifying it.
The server cases require a binary and the storage checks require pyarrow.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import flight, manifest, sink

from conftest import closes_its_files

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDER = HERE / "fixtures" / "folder_route"
TEXT = (FOLDER / "cases.json").read_text()
DOCUMENT = json.loads(TEXT)
CASES = DOCUMENT["cases"]
NAMES = DOCUMENT["names"]
RULES = DOCUMENT["rules"]
DEADLINE = 20.0  # seconds: a wait for something that never comes ends here


def of(kind):
    return [c for c in CASES if c["kind"] == kind]


def ids(cases):
    return [c["name"] for c in cases]


def _make_cases():
    spec = importlib.util.spec_from_file_location("folder_route_make_cases", FOLDER / "make_cases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAKE = _make_cases()


def line_bytes(case):
    return bytes.fromhex(case["line_hex"]) if "line_hex" in case else case["line"].encode("utf-8")


def same_row(got, want):
    """Rows as cases.json writes them, compared with each value's type (1 is not 1.0)."""
    return json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)


# --- Section 2: conversion, as today's sender makes it --------------------------------------------------------


CONVERSION = of("conversion")


@pytest.mark.parametrize("case", CONVERSION, ids=ids(CONVERSION))
def test_today_s_python_gives_each_conversion_case(case):
    """Without pyarrow: the skip, the left-out count, and the row where Arrow's check moves nothing."""
    records, skipped = flight.parse_lines([line_bytes(case)], case["run_id"])
    assert skipped == case["skipped"]
    left_out = 0
    for record in records:
        try:
            flight.check(record, None, flight._sender_fields(record))
        except flight.MalformedRecordError:
            left_out += 1
    assert left_out == case["left_out"]
    sent = len(records) - left_out
    assert (case["row"] is not None) == (sent == 1)
    if sent and not case["arrow_moves"]:
        assert same_row(MAKE.encode_row(flight._row(records[0])), case["row"])
    if records and not case["arrow_moves"]:  # without the schema, only where Arrow's check moves nothing
        assert _record_to_row(records[0], None, case["row"]) == case["record_to_row"]


def _record_to_row(record, schema, row):
    """Section 2.1: what `flight.record_to_row` makes of a record against the case's row, as the case writes it."""
    try:
        return "same" if same_row(MAKE.encode_row(flight.record_to_row(record, schema)), row) else "differs"
    except flight.MalformedRecordError as error:
        return {"refuses": error.field}


@pytest.mark.parametrize("case", CONVERSION, ids=ids(CONVERSION))
def test_the_sender_stores_each_conversion_case(case):
    """With pyarrow: the row today's sender sends (`rows_to_send`), as Arrow reads it back."""
    pytest.importorskip("pyarrow")
    records, _ = flight.parse_lines([line_bytes(case)], case["run_id"])
    moved, refused = [], []
    batch, _, left_out = flight.rows_to_send(records, flight.flight_schema(), moved, refused)
    rows = batch.to_pylist()
    assert left_out == case["left_out"]
    assert [key for _, key in moved] == case["moved"]
    assert same_row(MAKE.encode_row(rows[0]), case["row"]) if rows else case["row"] is None
    if records:  # with the schema, record_to_row gives the sender's row wherever it takes the record
        assert _record_to_row(records[0], flight.flight_schema(), case["row"]) == case["record_to_row"]


(MIXED,) = of("mixed")


def test_a_file_of_step_and_scalar_only_records_is_read_in_one_pass():
    """Section 2.5, without pyarrow: every line is a record of the run, and one is the scalar-only record."""
    lines = MIXED["file"].encode("utf-8").split(b"\n")[:-1]
    records, skipped = flight.parse_lines(lines, MIXED["run_id"])
    assert skipped == MIXED["skipped"]
    assert [r["step"] for r in records] == [r["step"] for r in MIXED["rows"]]
    assert [flight.is_scalar_record(r) for r in records] == [r["seq"] is not None for r in MIXED["rows"]]


def test_a_file_of_step_and_scalar_only_records_is_sent_as_one_batch():
    """Section 2.5, with pyarrow: one batch, the scalar-only row's step not among the training steps."""
    pytest.importorskip("pyarrow")
    lines = MIXED["file"].encode("utf-8").split(b"\n")[:-1]
    records, _ = flight.parse_lines(lines, MIXED["run_id"])
    batch, steps, left_out = flight.rows_to_send(records, flight.flight_schema())
    assert steps == MIXED["training_steps"] and left_out == MIXED["left_out"]
    assert [{k: r[k] for k in ("step", "seq", "record_version")} for r in batch.to_pylist()] == MIXED["rows"]


LINES = of("lines")


@pytest.mark.parametrize("case", LINES, ids=ids(LINES))
def test_today_s_python_reads_each_lines_case(case, tmp_path):
    path = tmp_path / f"{case['run_id']}.rank0.jsonl"
    offset = 0
    for read in case["reads"]:
        path.write_bytes(read["file"].encode("utf-8"))
        lines, offset = flight.read_lines(path, offset, 50, case["max_bytes"])
        assert [line.decode("utf-8") for line in lines] == read["lines"]
        assert offset == read["offset"]


def test_a_torn_tail_is_given_its_newline_and_skipped(tmp_path):
    """Section 6: the next session's sink repairs the fragment, which a reader then skips and counts."""
    (case,) = of("torn")
    path = tmp_path / f"{case['run_id']}.rank0.jsonl"
    path.write_bytes(case["file"].encode("utf-8"))
    writer = sink.JsonlSink(path)
    writer.write([case["appended"]])
    writer.close()
    lines, _ = flight.read_lines(path, 0, 50, 1 << 20)
    records, skipped = flight.parse_lines(lines, case["run_id"])
    assert [r["step"] for r in records] == case["expect"]["records"]
    assert skipped == case["expect"]["skipped"]


def test_the_names_today_s_readers_take():
    (case,) = [c for c in of("names") if c["name"] == "names_records_and_second_writer"]
    for name, parts in case["files"].items():
        got = sink.records_file_parts(name)
        assert (list(got) if got is not None else None) == parts, name


def test_the_proposed_names_are_taken_for_nothing_else():
    """Section 5.2: the beat file and the stop notice match no name a reader of a folder takes today."""
    (case,) = [c for c in of("names") if c["name"] == "names_beat_file_and_stop_notice_are_no_records_file"]
    run, rank, pid = case["run_id"], case["rank"], case["pid"]
    stems = [f"{run}.rank{rank}", f"{run}.rank{rank}.{pid}"]
    made = [NAMES[key].format(stem=stem) for stem in stems for key in ("beat_file", "stop_notice")]
    assert sorted(made) == sorted(case["proposed"])
    for name in case["proposed"]:
        assert sink.records_file_parts(name) is None, name
        assert manifest._RANK_FILE.fullmatch(name) is None, name
        for suffix in (sink.RECORDS_SUFFIX, sink.END_SUFFIX, manifest.MANIFEST_SUFFIX, ".offset"):
            assert not name.endswith(suffix), (name, suffix)
    records = Path(f"{stems[0]}.jsonl")
    taken = case["taken"]
    assert records.name == taken[0] and sink.records_file_parts(records.name) == (run, rank, None)
    assert sink.end_marker_path(records).name == taken[1] == NAMES["end_marker"].format(stem=stems[0])
    assert flight.offset_path(records).name == taken[2]
    assert f"{run}{manifest.MANIFEST_SUFFIX}" == taken[3]


# --- Sections 5 and 6: the folder's end states, the beat file, a killed job -----------------------------------


def folder_state(folder):
    """The rank's state from what the folder holds (sections 5.1, 5.3, 5.4 and 6, the recommended options)."""
    stopped = {"state": "capture_stopped", "reason": "sink_error", "step": 7}
    if folder.get("stop") == "present":  # a notice whose size is the file's; a stale one is no notice
        return {"state": "capture_stopped", "ended": stopped}
    marker = folder.get("marker")
    if marker == "closed":
        return {"state": "finished", "ended": {"state": "closed", "outcome": "closed"}}
    if marker == "raised":
        return {"state": "finished", "ended": {"state": "closed", "outcome": "raised", "exception": "RuntimeError"}}
    beat = folder.get("beat", "none")
    if beat == "none" or folder.get("fs", "local") == "network":
        return {"state": "active", "liveness": "not_checked"}
    floor = RULES["silent_floor_seconds"]
    if beat == "stale":
        return {"state": "lost" if folder["stale_for"] >= floor else "reconnecting"}
    return {"state": "silent" if folder.get("work_still_for", 0) >= floor else "active"}


END_STATES = of("end_state")


def _records(path, run_id, steps):
    path.write_text("".join(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "step": s}) + "\n"
                            for s in steps))


@pytest.mark.parametrize("marker", ["closed", "raised", "written_after_close"])
def test_today_s_python_reads_the_end_marker_as_the_cases_say(marker, tmp_path):
    """A pin: `sink.read_end_marker` already gives what the end-state cases read from a marker."""
    path = tmp_path / "fr-marker.rank0.jsonl"
    _records(path, "fr-marker", range(3))
    error = RuntimeError("boom") if marker == "raised" else None
    assert sink.write_end_marker(path, run_id="fr-marker", rank=0, attempt=1, exception=error)
    if marker == "written_after_close":
        with path.open("a") as file:
            file.write(json.dumps({"schema_version": 1, "run_id": "fr-marker", "rank": 0, "step": 3}) + "\n")
    read = sink.read_end_marker(path)
    if marker == "written_after_close":
        assert read["state"] == "written_after_close"
        assert folder_state({"marker": marker, "beat": "fresh"})["state"] == "active"
        return
    case = next(c for c in END_STATES if c["folder"] == {"marker": marker})
    want = case["expect"]["ended"]
    assert read["state"] == "closed" and read["outcome"] == want["outcome"]
    assert read.get("exception") == want.get("exception")


def _stop_notice(path, *, reason="sink_error", step=7, records_bytes=None):
    stem = path.name[: -len(sink.RECORDS_SUFFIX)]
    notice = path.with_name(NAMES["stop_notice"].format(stem=stem))
    notice.write_text(json.dumps({"marker": NAMES["stop_marker"], "version": 1, "run_id": "fr-stop", "rank": 0,
                                  "attempt": 1, "reason": reason, "step": step,
                                  "records_bytes": path.stat().st_size if records_bytes is None else records_bytes}))
    return notice


def test_a_python_reader_reads_the_stop_notice(tmp_path):
    path = tmp_path / "fr-stop.rank0.jsonl"
    _records(path, "fr-stop", range(8))
    _stop_notice(path)
    read = sink.read_end_marker(path)
    assert read["state"] == "capture_stopped", f"a stop notice beside the file reads {read['state']!r}"
    assert (read.get("reason"), read.get("step")) == ("sink_error", 7)


def test_the_stale_window_is_today_s_heartbeat_window():
    """The beat file's window is the one `watchdog.rs` already gives a heartbeat."""
    text = (ROOT / "server" / "src" / "watchdog.rs").read_text()
    assert "const HEARTBEAT_STALE_INTERVALS: f64 = 3.0;" in text
    assert "const HEARTBEAT_MIN_STALE: f64 = 30.0;" in text
    assert "pub const DEFAULT_SILENT_FLOOR: Duration = Duration::from_secs(300);" in text
    assert flight.HEARTBEAT_SECONDS == 15.0


class FailingJsonl(sink.JsonlSink):
    """Writes its first `good` blocks, then raises, as a disk that fills up."""

    def __init__(self, path, good):
        super().__init__(path)
        self.good = good

    def write(self, records):
        if self.good <= 0:
            raise OSError("disk gone")
        self.good -= 1
        super().write(records)


def _steps(model, opt, n=1):
    for _ in range(n):
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()


def _stopped_and_closed(tmp_path, run_id):
    """A file-only session whose sink fails at its second write, stepped until capture stops, then closed."""
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / f"{run_id}.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id=run_id, every=1, sink=FailingJsonl(path, good=1))
        deadline = time.monotonic() + DEADLINE
        while not session._stopped and time.monotonic() < deadline:
            _steps(model, opt)
            time.sleep(0.01)  # the writer's turn
        stopped = session._stopped
        session.close()
    assert stopped, "capture did not stop"
    return path


def test_a_stopped_session_writes_no_end_marker(tmp_path):
    """A pin (R6, kept by section 5.1 a): a stopped session leaves no end marker, so no reader takes it for closed."""
    path = _stopped_and_closed(tmp_path, "fr-pin-stop")
    assert not sink.end_marker_path(path).exists()


def test_a_stopped_session_leaves_a_stop_notice_at_close(tmp_path):
    path = _stopped_and_closed(tmp_path, "fr-stop-notice")
    stem = path.name[: -len(sink.RECORDS_SUFFIX)]
    notice = path.with_name(NAMES["stop_notice"].format(stem=stem))
    assert notice.exists(), f"no {notice.name} beside the records file after a stopped session's close"
    document = json.loads(notice.read_text())
    assert document["marker"] == NAMES["stop_marker"] and document["version"] == 1
    assert document["reason"] == "sink_error" and document["records_bytes"] == path.stat().st_size
    assert document["step"] is None or isinstance(document["step"], int)


def test_a_session_writes_its_beat_file(tmp_path):
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "fr-beat.rank0.jsonl"
    beat = path.with_name(NAMES["beat_file"].format(stem="fr-beat.rank0"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id="fr-beat", every=1, sink=sink.JsonlSink(path))
        try:
            _steps(model, opt, 2)
            deadline = time.monotonic() + 5.0
            while not beat.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert beat.exists(), f"no {beat.name} beside the records file within 5 s of the session's start"
            document = json.loads(beat.read_text())
        finally:
            session.close()
    assert document["marker"] == NAMES["beat_marker"] and document["version"] == 1
    assert (document["run_id"], document["rank"], document["attempt"]) == ("fr-beat", 0, session.attempt)
    assert document["phase"] == "train" and isinstance(document["work"], int) and document["beat"] >= 1
    assert document["interval_seconds"] == 15.0


def test_a_script_that_ends_without_close_leaves_an_end_marker(tmp_path):
    path = tmp_path / "fr-exit.rank0.jsonl"
    script = (
        "import torch, tensorquill\n"
        "model = torch.nn.Linear(4, 4)\n"
        "opt = torch.optim.SGD(model.parameters(), lr=0.1)\n"
        f"tensorquill.init(model, run_id='fr-exit', every=1, sink=tensorquill.JsonlSink({str(path)!r}))\n"
        "for _ in range(2):\n"
        "    opt.zero_grad(); model(torch.ones(2, 4)).sum().backward(); opt.step()\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "sdk" / "src"), *filter(None, [env.get("PYTHONPATH")])])
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert path.exists() and path.stat().st_size > 0
    marker = sink.read_end_marker(path)
    assert marker["state"] == "closed", f"a script that ended without close() left {marker['state']!r}"
    assert marker["outcome"] == "closed"


# --- Section 10: the restart's first answer and the live folder's lag ---------------------------------------------


def test_the_restart_s_first_answer_and_the_live_lag():
    """F5 and F6 as the owner answered Q16: no threshold on the catch-up, and a line stored within the flush
    interval plus one poll. The flush interval is today's default `--flush-seconds`, read from main.rs."""
    (case,) = of("lag_figure")
    assert case["catch_up_threshold_seconds"] is None
    assert case["stored_within_seconds"] == case["flush_seconds"] + case["poll_seconds"]
    main = (ROOT / "server" / "src" / "main.rs").read_text()
    assert f"default_value_t = {case['flush_seconds']}.0, value_parser = seconds)]\n    flush_seconds: f64" in main


# --- Targets through the server: `--records` (lanes FR-1 and FR-2) --------------------------------------------------


def _binary():
    chosen = os.environ.get("TENSORQUILL_SERVER_BIN")
    if not chosen or not Path(chosen).is_file():
        pytest.skip("needs the tensorquill-server binary (TENSORQUILL_SERVER_BIN, or one built under server/target)")
    return chosen


def _has_records_flag(binary):
    shown = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=30)
    assert "--records" in shown.stdout, "tensorquill-server has no --records"


def _listing(folder):
    return sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in folder.iterdir())


class _Server:
    """`tensorquill-server --records` in a child process, stopped by `stop()` (SIGTERM, then SIGKILL)."""

    def __init__(self, binary, records, store):
        # Nothing here reads what the server prints: a pipe would be left open to the collector (a ResourceWarning)
        # and, once full, would stop the server at its next line.
        self.process = subprocess.Popen(
            [binary, "--records", str(records), "--store", str(store), "--flush-seconds", "0.2",
             "--watchdog-seconds", "0.5"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def kill(self):
        self.process.kill()
        self.process.wait(timeout=30)

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.kill()


def _stored(store, run_id):
    import pyarrow.parquet as pq

    rows = []
    for part in sorted((store / "runs" / run_id).rglob("part-*.parquet")):
        rows.extend(pq.read_table(part).to_pylist())
    for part in sorted((store / "runs" / run_id).rglob("scalars-*.parquet")):
        rows.extend(pq.read_table(part).to_pylist())
    return rows


def _wait(condition, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.2)
    return condition()


# The columns the folder route writes beside a row since the upload proof (Dec 5, 2026): the SHA-256 of the record's
# line without its newline, and the line's place in its file (as `test_lane_gz_server.PLACE_COLUMNS`).
PROOF_COLUMNS = ("record_sha256", "source_start", "source_end", "source_line", "source_lines")


def _as_values(row):
    """A stored row with its JSON text columns read as values, keeping key order (section 2.4 a)."""
    out = dict(row)
    for column in ("extra_json", "data_json", "checkpoint_json", "system_json", "probe_json"):
        if out.get(column) is not None:
            out[column] = json.loads(out[column], object_pairs_hook=lambda pairs: [list(p) for p in pairs])
    return out


def test_the_server_reads_a_folder_with_records():
    _has_records_flag(_binary())


@closes_its_files
def test_the_server_stores_each_conversion_case_from_a_folder(tmp_path):
    pytest.importorskip("pyarrow")
    binary = _binary()
    _has_records_flag(binary)
    records, store = tmp_path / "records", tmp_path / "store"
    records.mkdir()
    for case in CONVERSION:
        (records / f"{case['run_id']}.rank0.jsonl").write_bytes(line_bytes(case) + b"\n")
    server = _Server(binary, records, store)
    try:
        sent = [c for c in CONVERSION if c["row"] is not None and c["row"]["schema_version"] == 2]
        assert _wait(lambda: all(_stored(store, c["run_id"]) for c in sent)), "not every row was stored"
        for case in sent:
            (row,) = _stored(store, case["run_id"])
            # The upload proof's five columns (Dec 5, 2026), which the cases were written before: the record's hash,
            # held below, and its place in its file, which no case states.
            proof = {column: row.pop(column) for column in PROOF_COLUMNS}
            assert proof["record_sha256"] == hashlib.sha256(line_bytes(case)).digest(), case["name"]  # FixedSizeBinary(32)
            assert same_row(_as_values(MAKE.encode_row(row)), _as_values(case["row"])), case["name"]
    finally:
        server.stop()


@closes_its_files
def test_the_folder_of_records_is_never_written_into(tmp_path):
    pytest.importorskip("pyarrow")
    binary = _binary()
    _has_records_flag(binary)
    records, store = tmp_path / "records", tmp_path / "store"
    records.mkdir()
    _records(records / "fr-untouched.rank0.jsonl", "fr-untouched", range(20))
    before = _listing(records)
    server = _Server(binary, records, store)
    try:
        assert _wait(lambda: len(_stored(store, "fr-untouched")) == 20), "the folder's steps were not stored"
    finally:
        server.stop()
    assert _listing(records) == before


@closes_its_files
def test_a_server_restarted_during_a_run_stores_each_step_once(tmp_path):
    """The step's exit check (section 10, F4), and F5's time printed, not judged."""
    pytest.importorskip("pyarrow")
    binary = _binary()
    _has_records_flag(binary)
    records, store = tmp_path / "records", tmp_path / "store"
    records.mkdir()
    path = records / "fr-restart.rank0.jsonl"
    _records(path, "fr-restart", range(30))
    server = _Server(binary, records, store)
    try:
        assert _wait(lambda: len(_stored(store, "fr-restart")) >= 10), "nothing was stored before the stop"
        server.kill()
        with path.open("a") as file:
            file.writelines(json.dumps({"schema_version": 1, "run_id": "fr-restart", "rank": 0, "step": s}) + "\n"
                            for s in range(30, 50))
        started = time.monotonic()
        server = _Server(binary, records, store)
        assert _wait(lambda: len({r["step"] for r in _stored(store, "fr-restart")}) == 50), "steps were lost"
        print(f"restart to all 50 steps stored: {time.monotonic() - started:.2f} s")
        steps = [r["step"] for r in _stored(store, "fr-restart")]
        assert sorted(steps) == list(range(50)), "a step was stored twice or lost"
    finally:
        server.stop()
