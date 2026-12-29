"""`get_series(attempt=...)`: the series one attempt of a rank wrote, every row of it as written, before the rollbacks
are resolved, and nothing of another attempt; a call without `attempt` answers as before.

The rank's file holds two attempts. The first to start writes steps 12,470 to 12,490 with a loss of 1.0, a router's
counts [9, 1], a probe of the head every fifth step with a norm of 1.0, and logs an evaluation of 0.11 at 12,485. The
second resumes from step 12,480 on a host whose clock is behind, so its attempt number is the lower; it writes steps
12,480 to 12,495 with a loss of 2.0, counts [5, 5] and a probe norm of 2.0, writes step 12,485 a second time with a
loss of 2.5, and logs its own evaluation of 0.22 at 12,485. Every expected value below is worked out from those rows.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

from tensorquill import compact, mcp_server
from tensorquill import evidence as ev

from _real_server_readers import _Server, needs_binary, needs_pyarrow

FIRST, LATER = 1767000000500, 1767000000100  # the later attempt started on a clock that is behind
ROUTER, HEAD = "moe.0", "lm_head"


def _row(attempt: int, step: int, loss: float, *, counts: list[int] | None = None, norm: float | None = None) -> dict:
    row = {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": step, "ts": 1000.0 + step,
           "layers": {"blocks.0": {"mean": loss, "abs_max": loss * 10}}, "scalars": {"loss": loss},
           "moe": {ROUTER: counts or [5, 5]}}
    if norm is not None:
        row["probe"] = {"head": {"module": HEAD, "norm": norm}}
    return row


def _scalar(attempt: int, step: int, value: float, seq: int = 1, name: str = "eval_loss") -> dict:
    return {"schema_version": 2, "record": "scalars", "run_id": "r", "rank": 0, "attempt": attempt, "step": step,
            "seq": seq, "ts": 0.0, "scalars": {name: value}}


def _first(twice: bool = False) -> list[dict]:
    """With `twice`, the evaluation at 12,485 is logged a second time (seq 2, 0.12), its line written first."""
    return [_row(FIRST, s, 1.0, counts=[9, 1], norm=1.0 if s % 5 == 0 else None) for s in range(12470, 12491)] + (
        [_scalar(FIRST, 12485, 0.12, seq=2)] if twice else []) + [_scalar(FIRST, 12485, 0.11)]


def _later(again: bool = True) -> list[dict]:
    out = []
    for s in range(12480, 12496):
        out.append(_row(LATER, s, 2.0, norm=2.0 if s % 5 == 0 else None))
        if again and s == 12485:
            out.append(_row(LATER, s, 2.5))  # the same step written again in the same attempt
    return out + [_scalar(LATER, 12485, 0.22)]


def _write(path: Path, records: list[dict], packed: bool = False) -> Path:
    text = "".join(json.dumps(r) + "\n" for r in records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.encode())) if packed else path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture(params=["plain", "packed"])
def capture(request, tmp_path) -> Path:
    packed = request.param == "packed"
    return _write(tmp_path / ("r.rank0.jsonl.gz" if packed else "r.rank0.jsonl"), _first() + _later(), packed)


def _series(source, **arguments) -> dict:
    return mcp_server.get_series(source, arguments)


def _refused(source, **arguments) -> str:
    with pytest.raises(mcp_server.ToolError) as raised:
        mcp_server.get_series(source, arguments)
    return str(raised.value)


DEFAULT_KEYS = ["name", "kind", "records", "rank", "recorded", "range", "stride", "points", "steps", "values",
                "over_range"]
SPANS = [
    {"attempt": FIRST, "first_step": 12470, "last_step": 12490, "status": "superseded_from_step",
     "superseded_from_step": 12480, "superseded_rows": 11},
    {"attempt": LATER, "first_step": 12480, "last_step": 12495, "status": "active"},
]


def test_a_call_without_attempt_answers_the_run_as_it_stands_as_before(capture):
    answer = _series(mcp_server.Source(capture), name="loss", start=12478, end=12487)
    assert list(answer) == DEFAULT_KEYS
    assert answer["steps"] == [12478, 12479, 12480, 12481, 12482, 12483, 12484, 12485, 12485, 12486, 12487]
    assert answer["values"]["value"] == [1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.5, 2.0, 2.0]
    assert answer["recorded"] == {"first_step": 12470, "last_step": 12495, "steps": 27}
    evaluation = _series(mcp_server.Source(capture), name="eval_loss")
    assert (evaluation["steps"], evaluation["values"]["value"]) == ([12485], [0.22])


def test_each_attempt_at_12480_is_its_own_even_when_its_clock_reads_earlier(capture):
    """Both attempts wrote step 12,480: the first's 1.0 (rolled back) and the second's 2.0 stay apart. The order is the
    file's: the first written is listed first although its number is the higher."""
    source = mcp_server.Source(capture)
    first = _series(source, name="loss", start=12480, end=12480, attempt=FIRST)
    later = _series(source, name="loss", start=12480, end=12480, attempt=LATER)
    assert (first["steps"], first["values"]["value"], first["attempt"]) == ([12480], [1.0], FIRST)
    assert (later["steps"], later["values"]["value"], later["attempt"]) == ([12480], [2.0], LATER)
    assert first["attempt_order"] == later["attempt_order"] == "first_seen"
    assert first["attempts"] == later["attempts"] == SPANS
    assert first["attempt_note"] == (
        f"This series is attempt {FIRST}'s own rows as written, every one read here, in step order; no row of another"
        " attempt is in it. A later attempt resumed from step 12480: 1 of the 1 points of this series in the range lies"
        " from step 12480 on and is history that training rolled back, which a reply without `attempt` does not give.")
    assert later["attempt_note"] == (
        f"This series is attempt {LATER}'s own rows as written, every one read here, in step order; no row of another"
        " attempt is in it.")


def test_the_attempt_an_incident_names_through_get_incident_gives_that_attempts_own_rows(capture):
    """Step 12,485 written twice in the later attempt is an incident that names its own attempt: the number
    get_incident gives under `incident.attempt` is the one get_series takes, and the answer is that attempt's rows
    alone, the step written twice included, with nothing of the first attempt's rows before 12,480."""
    source = mcp_server.Source(capture)
    incident = mcp_server.get_incident(source, {"id": "repeated_steps@12485"})["incident"]
    assert (incident["kind"], incident["attempt"]) == ("repeated_steps", LATER)
    answer = _series(source, name="loss", start=12478, end=12487, attempt=incident["attempt"])
    assert answer["attempt"] == LATER
    assert answer["steps"] == [12480, 12481, 12482, 12483, 12484, 12485, 12485, 12486, 12487]
    assert answer["values"]["value"] == [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.5, 2.0, 2.0]

def test_the_rolled_back_rows_are_kept_before_the_rollback_is_resolved(capture):
    """The first attempt's rows from 12,480 to 12,490 are history a resolved read leaves out; selected, all 21 come
    back as written."""
    first = _series(mcp_server.Source(capture), name="loss", attempt=FIRST)
    assert first["steps"] == list(range(12470, 12491)) and first["values"]["value"] == [1.0] * 21
    assert first["recorded"] == {"first_step": 12470, "last_step": 12490, "steps": 21}


def test_no_attempt_mixing_in_a_logged_scalar(capture):
    source = mcp_server.Source(capture)
    for attempt, logged, loss in ((FIRST, 0.11, 1.0), (LATER, 0.22, 2.0)):
        evaluation = _series(source, name="eval_loss", attempt=attempt)
        assert (evaluation["steps"], evaluation["values"]["value"]) == ([12485], [logged])
        assert _series(source, name="loss", start=12480, end=12480, attempt=attempt)["values"]["value"] == [loss]


def test_no_attempt_mixing_in_a_router(capture):
    source = mcp_server.Source(capture)
    first = _series(source, name=ROUTER, kind="router", attempt=FIRST, start=12480, end=12490)
    assert first["steps"] == list(range(12480, 12491)) and first["values"]["largest_share"] == [0.9] * 11
    assert "overloaded" not in first["values"] and "first_flagged_step" not in first
    assert first["attempt_note"].endswith("A router's overloaded and dead flags are the detectors', judged on the run as"
                                          " it stands, and are not given for one attempt.")
    later = _series(source, name=ROUTER, kind="router", attempt=LATER, start=12480, end=12480)
    assert later["values"]["largest_share"] == [0.5]


def test_no_attempt_mixing_in_a_probe(capture):
    source = mcp_server.Source(capture)
    first = _series(source, name=HEAD, kind="head", attempt=FIRST)
    assert (first["steps"], first["values"]["norm"]) == ([12470, 12475, 12480, 12485, 12490], [1.0] * 5)
    later = _series(source, name=HEAD, kind="head", attempt=LATER)
    assert (later["steps"], later["values"]["norm"]) == ([12480, 12485, 12490, 12495], [2.0] * 4)
    # Step 12,485 has two training rows in this attempt, and the probe on the first alone: one point, none repeated.
    assert "occurrences" not in later and "`occurrences`" not in later["attempt_note"]


def test_a_step_written_twice_in_one_attempt_keeps_both_rows_in_the_order_written(capture):
    later = _series(mcp_server.Source(capture), name="loss", start=12484, end=12486, attempt=LATER)
    assert later["steps"] == [12484, 12485, 12485, 12486]
    assert later["values"]["value"] == [2.0, 2.0, 2.5, 2.0]
    assert later["occurrences"] == [{"step": 12485, "points": 2}]
    assert (" Where this attempt has more than one point of this series at a step (`occurrences`), they are its rows in"
            " the order written, a logged value's in the order logged.") in later["attempt_note"]
    assert "occurrences" not in _series(mcp_server.Source(capture), name="loss", attempt=FIRST)


def test_attempt_99_is_refused_with_the_attempts_there_and_nothing_in_its_place(capture):
    assert _refused(mcp_server.Source(capture), name="loss", attempt=99) == (
        f"rank 0 has no attempt 99 in {capture}. Its attempts, in the order they were written in, are {FIRST}"
        f" (superseded from step 12480), {LATER} (active). No other attempt is read in its place.")


def test_an_attempt_that_holds_no_value_of_the_series_is_said_so_not_answered_empty(tmp_path):
    rows = [_row(FIRST, s, 1.0) for s in range(0, 5)] + [
        {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": LATER, "step": s, "ts": 2000.0 + s,
         "scalars": {"loss": 3.0}} for s in range(3, 6)]
    source = mcp_server.Source(_write(tmp_path / "r.rank0.jsonl", rows))
    assert _refused(source, name="blocks.0", kind="layer", attempt=LATER) == (
        f"attempt {LATER} of rank 0 holds no value of the layer 'blocks.0': its training rows run from step 3 to step 5."
        " No other attempt is read in its place; leave out `attempt` for the run as it stands.")
    assert _series(source, name="blocks.0", kind="layer", attempt=FIRST)["points"] == 5


def test_an_attempt_that_wrote_no_training_row_is_said_so_in_its_own_words(tmp_path):
    rows = [_row(FIRST, s, 1.0) for s in range(0, 5)] + [_scalar(LATER, 4, 0.5)]
    source = mcp_server.Source(_write(tmp_path / "r.rank0.jsonl", rows))
    text = _refused(source, name="loss", attempt=LATER)
    assert text == (f"attempt {LATER} of rank 0 holds no value of the scalar 'loss': it wrote no training row. No other"
                    " attempt is read in its place; leave out `attempt` for the run as it stands.")
    assert "None" not in text
    assert _series(source, name="eval_loss", attempt=LATER)["values"]["value"] == [0.5]


def test_a_missing_rank_is_refused_in_the_words_it_had(capture):
    source = mcp_server.Source(capture)
    assert _refused(source, name="loss", rank=1, attempt=FIRST) == _refused(source, name="loss", rank=1) == (
        f"rank 1 is not in the capture {capture}: it holds rank 0.")


def test_a_compact_evidence_document_without_records_refuses_an_attempt_and_gives_no_samples(tmp_path):
    capture = _write(tmp_path / "keep" / "r.rank0.jsonl", _first() + _later())
    (tmp_path / "small").mkdir()
    small = compact.write_compact(ev.build_evidence(capture), tmp_path / "small" / "r.rank0.evidence.json", window=2)
    full = ev.write_evidence(ev.build_evidence(capture), tmp_path / "alone" / "r.rank0.evidence.json")
    assert _series(mcp_server.Source(full), name=ROUTER)["kind"] == "router"  # its samples, as before
    for document in (small, full):
        assert _refused(mcp_server.Source(document), name=ROUTER, attempt=FIRST) == (
            f"`attempt` reads one attempt's step records, and the evidence file {document} has none beside it: its"
            " samples are of the run as it stands, so none is given in their place. Start the server on the .jsonl"
            " capture or the run folder, or with --records, to read an attempt.")


def test_an_evidence_file_with_its_records_beside_it_reads_each_attempt_from_them(tmp_path):
    capture = _write(tmp_path / "r.rank0.jsonl", _first() + _later())
    beside = ev.write_evidence(ev.build_evidence(capture), tmp_path / "r.rank0.evidence.json")
    source = mcp_server.Source(beside)
    assert _series(source, name="loss", attempt=FIRST)["values"]["value"] == [1.0] * 21
    router = _series(source, name=ROUTER, kind="router", attempt=FIRST, start=12480, end=12480)
    assert router["values"]["largest_share"] == [0.9] and "evidence_file" not in router


def _store(root: Path, records: list[dict], order: list[int] | None) -> Path:
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from tensorquill.flight import records_to_batch

    run = root / "runs" / "r"
    for attempt in (FIRST, LATER):
        training = [r for r in records if r["attempt"] == attempt and r["schema_version"] == 1]
        folder = run / "rank=0" / f"attempt={attempt}"
        folder.mkdir(parents=True)
        pq.write_table(pa.Table.from_batches([records_to_batch(training)]),
                       folder / f"part-{training[0]['step']:08d}-{training[-1]['step']:08d}.parquet")
    if order is not None:
        (run / "rank=0" / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": a} for a in order]}))
    return run


STORE_WORDS = (" The store keeps an attempt's training row only when its step is above the last it kept for that"
               " attempt, so a training step written again is not stored and cannot be read here; a logged value is"
               " kept by its sequence number.")
NUMERIC_WORDS = (" The store has no readable record of the order its attempts arrived in, so they are ordered by number,"
                 " a start time on the training host's clock, which need not be the order they ran in.")


def test_a_store_without_pyarrow_refuses_an_attempt_in_the_words_it_had(tmp_path, monkeypatch):
    run = _store(tmp_path, _first() + _later(again=False), [FIRST, LATER])
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    assert _refused(mcp_server.Source(run), name="loss", attempt=FIRST) == _refused(mcp_server.Source(run), name="loss")
    assert _refused(mcp_server.Source(run), name="loss", attempt=FIRST).startswith("reading a store's step records needs pyarrow")


def test_a_store_reads_each_attempt_in_its_stored_order_and_says_when_that_is_by_number(tmp_path):
    rows = _first() + _later(again=False)
    first = _series(mcp_server.Source(_store(tmp_path / "a", rows, [FIRST, LATER])), name="loss", attempt=FIRST,
                    start=12480, end=12480)
    assert (first["values"]["value"], first["attempt_order"], first["attempts"]) == ([1.0], "first_seen", SPANS)
    assert first["attempt_note"].endswith(STORE_WORDS)
    by_number = _series(mcp_server.Source(_store(tmp_path / "b", rows, None)), name="loss", attempt=LATER,
                        start=12480, end=12480)
    # By number the later attempt reads as the older, replaced from the other's first step.
    assert by_number["values"]["value"] == [2.0] and by_number["attempt_order"] == "numeric"
    assert by_number["attempts"] == [
        {"attempt": LATER, "first_step": 12480, "last_step": 12495, "status": "superseded_from_step",
         "superseded_from_step": 12470, "superseded_rows": 16},
        {"attempt": FIRST, "first_step": 12470, "last_step": 12490, "status": "active"}]
    assert by_number["attempt_note"].endswith(STORE_WORDS + NUMERIC_WORDS)


@needs_pyarrow
@needs_binary
def test_a_store_the_server_wrote_keeps_its_order_of_arrival_and_not_a_step_written_again(tmp_path):
    """Sent to a real server, the attempt with the higher number first: the store records the order of arrival, and
    of the second attempt's two rows at 12,485 it keeps the first, since the second is not above a step it kept (the
    sender says so: `close()` is False for that conflict, with every byte acknowledged)."""
    from tensorquill import flight

    path = _write(tmp_path / "r.rank0.jsonl", _first() + [_scalar(FIRST, 12485, 0.12, seq=2)] + _later())
    server = _Server(tmp_path / "store")
    try:
        sender = flight.FlightSender(path, server.endpoint, "r", 0, batch_steps=1, await_attempt=False)
        assert sender.close(timeout=30.0) is False and sender.acked_offset == path.stat().st_size
    finally:
        server.close()
    run = tmp_path / "store" / "runs" / "r"
    assert [entry["attempt"] for entry in json.loads((run / "rank=0" / "attempts.json").read_text())["attempts"]] == [
        FIRST, LATER]
    source = mcp_server.Source(run)
    first = _series(source, name="loss", attempt=FIRST, start=12480, end=12480)
    assert (first["values"]["value"], first["attempt_order"], first["attempts"]) == ([1.0], "first_seen", SPANS)
    later = _series(source, name="loss", attempt=LATER, start=12484, end=12486)
    assert (later["steps"], later["values"]["value"]) == ([12484, 12485, 12486], [2.0, 2.0, 2.0])
    assert "occurrences" not in later and later["attempt_note"].endswith(STORE_WORDS)
    assert _series(source, name="loss", start=12480, end=12480)["values"]["value"] == [2.0]
    logged = _series(source, name="eval_loss", attempt=FIRST)
    assert (logged["steps"], logged["values"]["value"]) == ([12485, 12485], [0.11, 0.12])
    assert logged["occurrences"] == [{"step": 12485, "points": 2}] and logged["attempt_note"].endswith(STORE_WORDS)
    (run / "rank=0" / "attempts.json").unlink()
    numeric = _series(mcp_server.Source(run), name="loss", attempt=FIRST, start=12480, end=12480)
    assert numeric["values"]["value"] == [1.0] and numeric["attempt_order"] == "numeric"
    assert [span["attempt"] for span in numeric["attempts"]] == [LATER, FIRST]
    assert numeric["attempt_note"].endswith(NUMERIC_WORDS)


def test_attempt_is_a_whole_number_of_the_schema_and_not_taken_with_whole(capture):
    source = mcp_server.Source(capture)
    assert _refused(source, name="loss", attempt="first") == "`attempt` must be a whole number, not 'first'."
    assert _refused(source, name="loss", attempt=-1) == "`attempt` must be 0 or more, not -1."
    assert _refused(source, name="loss", attempt=FIRST, whole=True) == (
        "`attempt` is not taken with `whole`: whole values are combined from every rank's records as the run stands."
        " Leave out one of them.")
    tool = next(t for t in mcp_server.TOOLS if t["name"] == "get_series")
    assert tool["inputSchema"]["properties"]["attempt"]["type"] == "integer"
    assert tool["inputSchema"]["properties"]["attempt"]["minimum"] == 0


def test_default_and_explicit_replies_after_the_file_grows_by_a_rollback_and_a_step_written_again(tmp_path):
    """Each read follows the file's stamp: the history kept with the records is made again, never served stale."""
    path = _write(tmp_path / "r.rank0.jsonl", _first())
    source = mcp_server.Source(path)
    alone = _series(source, name="loss", attempt=FIRST)
    assert alone["attempts"] == [{"attempt": FIRST, "first_step": 12470, "last_step": 12490, "status": "active"}]
    assert _series(source, name="loss", start=12480, end=12480)["values"]["value"] == [1.0]
    _write(path, _first() + _later(again=False))
    assert _series(source, name="loss", attempt=FIRST)["attempts"] == SPANS
    assert _series(source, name="loss", start=12480, end=12480)["values"]["value"] == [2.0]
    assert _series(source, name="loss", attempt=FIRST, start=12480, end=12480)["values"]["value"] == [1.0]
    assert "occurrences" not in _series(source, name="loss", attempt=LATER)
    _write(path, _first() + _later(again=False) + [_row(LATER, 12485, 2.5)])
    again = _series(source, name="loss", attempt=LATER, start=12485, end=12485)
    assert (again["values"]["value"], again["occurrences"]) == ([2.0, 2.5], [{"step": 12485, "points": 2}])
    assert _series(source, name="loss", start=12485, end=12485)["values"]["value"] == [2.0, 2.5]


def _entry(source):
    """The source's kept entry of rank 0's records: its stamp and what it holds."""
    [(key, held)] = [(key, held) for key, held in source._kept.items() if key[0] == "records"]
    return held


def test_default_calls_keep_no_history_until_a_call_names_an_attempt(tmp_path):
    for source in (mcp_server.Source(_write(tmp_path / "r.rank0.jsonl", _first() + _later())),
                   mcp_server.Source(_store(tmp_path / "s", _first() + _later(again=False), [FIRST, LATER]))):
        _series(source, name="loss")
        _series(source, name=HEAD, kind="head")
        assert _entry(source)[1][4] is None  # what the entry held before: no history
        _series(source, name="loss", attempt=FIRST)
        history = _entry(source)[1][4]
        assert [span["attempt"] for span in history["spans"]] == [FIRST, LATER]
        _series(source, name="loss")
        assert _entry(source)[1][4] is history  # kept with its entry from then on


def test_a_reply_with_attempt_is_of_one_state_of_the_file_when_it_grew_before_or_after(tmp_path):
    path = _write(tmp_path / "r.rank0.jsonl", _first())
    source = mcp_server.Source(path)
    assert _series(source, name="loss", start=12480, end=12480)["values"]["value"] == [1.0]
    _write(path, _first() + _later(again=False))  # grew between the default call and the first call with attempt
    first = _series(source, name="loss", attempt=FIRST, start=12480, end=12480)
    assert (first["values"]["value"], first["attempts"]) == ([1.0], SPANS)
    stamp, held = _entry(source)
    assert held[4]["spans"] == SPANS and [r["attempt"] for r in held[0] if r["step"] == 12480] == [LATER]
    _write(path, _first() + _later(again=False) + [_row(LATER, 12485, 2.5)])  # grew after it
    again = _series(source, name="loss", attempt=LATER, start=12485, end=12485)
    assert again["values"]["value"] == [2.0, 2.5] and _entry(source)[0] != stamp
    assert [r["scalars"]["loss"] for r in _entry(source)[1][0] if r["step"] == 12485] == [2.0, 2.5]


def test_the_rolled_back_points_said_are_the_series_points_also_of_an_attempt_that_logged_alone(tmp_path):
    """Attempt 100 trains steps 0 to 9; attempt 150 writes no training row and logs eval 0.5 at step 2 and 0.8 at
    step 8; attempt 300 resumes from step 6. Then, apart: attempt 100 trains 0 to 9 and logs eval 0.8 at step 8,
    attempt 200 resumes from step 6."""
    def train(attempt, steps):
        return [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": s, "scalars": {"loss": 1.0}}
                for s in steps]

    alone = mcp_server.Source(_write(tmp_path / "a.rank0.jsonl", train(100, range(10)) + [
        _scalar(150, 2, 0.5, seq=1, name="eval"), _scalar(150, 8, 0.8, seq=2, name="eval")] + train(300, range(6, 10))))
    logged = _series(alone, name="eval", attempt=150)
    assert (logged["steps"], logged["values"]["value"]) == ([2, 8], [0.5, 0.8])
    assert (" A later attempt resumed from step 6: 1 of the 2 points of this series in the range lies from step 6 on and"
            " is history that training rolled back, which a reply without `attempt` does not give.") in logged["attempt_note"]
    assert _series(alone, name="eval")["steps"] == [2]
    common = mcp_server.Source(_write(tmp_path / "b.rank0.jsonl", train(100, range(10)) + [
        _scalar(100, 8, 0.8, name="eval")] + train(200, range(6, 10))))
    assert "resumed from step 6: 1 of the 1 points" in _series(common, name="eval", attempt=100)["attempt_note"]
    assert "resumed from step 6: 4 of the 10 points" in _series(common, name="loss", attempt=100)["attempt_note"]
    assert _series(common, name="loss", attempt=100)["attempts"][0]["superseded_rows"] == 4  # training rows, as before


def test_a_value_logged_twice_at_a_step_in_one_attempt_is_two_points_in_the_order_logged(tmp_path):
    source = mcp_server.Source(_write(tmp_path / "r.rank0.jsonl", _first(twice=True) + _later()))
    first = _series(source, name="eval_loss", attempt=FIRST)
    assert (first["steps"], first["values"]["value"]) == ([12485, 12485], [0.11, 0.12])
    assert first["occurrences"] == [{"step": 12485, "points": 2}]
    assert _series(source, name="eval_loss")["values"]["value"] == [0.22]  # without attempt, as before
    alone = mcp_server.Source(_write(tmp_path / "f.rank0.jsonl", _first(twice=True)))
    assert _series(alone, name="eval_loss")["values"]["value"] == [0.12]  # the last logged, as before


def test_where_the_attempts_left_out_lie_is_said(tmp_path):
    numbers = [1_000 + i for i in range(20)]
    rows = [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": a, "step": s, "scalars": {"loss": 1.0}}
            for i, a in enumerate(numbers) for s in range(i, i + 2)]
    source = mcp_server.Source(_write(tmp_path / "r.rank0.jsonl", rows))
    text = _refused(source, name="loss", attempt=99)
    assert "1007 (superseded from step 8), then 4 not listed, 1012 (superseded from step 13)" in text
    assert text.endswith("1019 (active). No other attempt is read in its place.")
    middle = _series(source, name="loss", attempt=1009)
    assert [span["attempt"] for span in middle["attempts"]] == [*numbers[:7], 1009, *numbers[12:]]
    assert middle["attempts_omitted"] == 4
    assert "`attempts` lists 16 of the rank's 20 attempts; the others lie 2 between attempts 1006 and 1009 and 2 between" \
           " attempts 1009 and 1012." in middle["attempt_note"]


def test_a_store_order_and_its_label_come_from_one_read(tmp_path, monkeypatch):
    """The order arrives while the reader is reading parts. Its rows and label use that same order."""
    from tensorquill import evidence_records

    run = _store(tmp_path, _first() + _later(again=False), [FIRST, LATER])
    path = run / "rank=0/attempts.json"
    original = path.read_bytes()
    path.unlink()
    read = evidence_records._checked_part
    published = []

    def publish(part):
        records = read(part)
        if not published:
            path.write_bytes(original)
            published.append(part)
        return records

    monkeypatch.setattr(evidence_records, "_checked_part", publish)
    answer = _series(mcp_server.Source(run), name="loss", attempt=FIRST, start=12480, end=12480)
    assert published
    assert answer["attempt_order"] == "first_seen" and answer["attempts"] == SPANS


def test_the_scalar_only_attempt_can_be_read_without_claiming_active_training(tmp_path):
    source = mcp_server.Source(_write(tmp_path / "r.rank0.jsonl", [_row(FIRST, 3, 0.5), _scalar(LATER, 9, 2.0)]))
    result = _series(source, name="eval_loss", attempt=LATER)
    assert result["steps"] == [9] and result["values"]["value"] == [2.0]
    assert result["attempts"] == [
        {"attempt": FIRST, "first_step": 3, "last_step": 3, "status": "active"},
        {"attempt": LATER, "first_step": None, "last_step": None, "status": "scalar_only"}]
    assert "rolled back" not in result["attempt_note"]
    assert f"{LATER} (scalar-only)" in _refused(source, name="eval_loss", attempt=99)


@pytest.mark.parametrize("order", [[LATER, FIRST], [FIRST, LATER]], ids=["same_steps", "rollback"])
def test_a_reused_store_source_tracks_attempt_order_damage_and_repair(tmp_path, order):
    run = _store(tmp_path, _first() + _later(again=False), order)
    source = mcp_server.Source(run)
    path = run / "rank=0" / "attempts.json"
    original = path.read_text()
    legacy = json.dumps({"attempts": [{"attempt": a, "by": "store"} for a in order]})
    for text, how in ((original, "first_seen"), ("{", "numeric"), (legacy, "numeric_then_first_seen"),
                      (original, "first_seen")):
        path.write_text(text)
        selected = _series(source, name="loss", start=12480, end=12480, attempt=FIRST)
        assert selected["attempt_order"] == how
        assert selected["values"]["value"] == [1.0]
        attempts = sorted(order) if how == "numeric" else order
        assert [span["attempt"] for span in selected["attempts"]] == attempts
        current = _series(source, name="loss", start=12480, end=12480)
        assert current["values"]["value"] == [1.0 if attempts[-1] == FIRST else 2.0]


def test_a_store_series_rejects_a_directory_in_place_of_a_stamped_part(tmp_path):
    run = _store(tmp_path, _first() + _later(again=False), [FIRST, LATER])
    path, = (run / "rank=0" / f"attempt={FIRST}").glob("part-*.parquet")
    source = mcp_server.Source(run)
    assert _series(source, name="loss", attempt=FIRST)["values"]["value"][0] == 1.0
    old = path.with_suffix(".old")
    path.rename(old)
    path.mkdir()
    assert "part is not readable Parquet" in _refused(source, name="loss", attempt=FIRST)
    path.rmdir()
    old.rename(path)
    assert _series(source, name="loss", attempt=FIRST)["values"]["value"][0] == 1.0


@pytest.mark.parametrize("bad", [{"by": "later"}, {"by": None}, {}, {"by": "rows", "attempt": 2**63}])
def test_a_damaged_order_is_disclosed_on_the_resolved_series_and_repaired_without_new_parts(tmp_path, bad):
    run = _store(tmp_path, _first() + _later(again=False), [FIRST, LATER])
    source = mcp_server.Source(run)
    path = run / "rank=0/attempts.json"
    entries = [{"by": "claim", "attempt": FIRST}, {"by": "rows", "attempt": LATER}]
    for values, expected in ((entries, 2.), ([entries[0], {"attempt": LATER, **bad}], 1.), (entries, 2.)):
        path.write_text(json.dumps({"schema_version": 1, "attempts": values}))
        reply = _series(source, name="loss", start=12480, end=12480)
        assert reply["values"]["value"] == [expected]
        if expected == 1.:
            assert reply["attempt_order"] == "numeric" and "ordered by number" in reply["attempt_note"]
        else:
            assert "attempt_note" not in reply
        direct = _series(source, name="loss", start=12480, end=12480, attempt=LATER)
        assert direct["values"]["value"] == [2.] and direct["attempt_order"] == ("numeric" if expected == 1. else "first_seen")
