"""The store's reader of one rank without `--watch`, which judges the stored parts itself, says what the server's status
holds of the rank as `--rank all` and `--watch` do: the lines and rows not stored, and a session that an exception
closed. And the one-rank watcher writes again when only such a count changes."""

import json

import pytest

from tensorquill import evidence as ev

from _store_server import Server, cli, end_marker, line, needs_server, rank_of, until
from test_lane_ad1_readers import _part, _report, _run, _status, _watch_one, _write_report, _write_status


@needs_server
def test_the_text_of_one_rank_judged_from_its_parts_says_what_the_status_holds(tmp_path):
    records, store = tmp_path / "records", tmp_path / "store"
    records.mkdir()
    text = "".join(line("torn", step) if step % 2 else '{"torn": \n' for step in range(20))
    (records / "torn.rank0.jsonl").write_text(text)
    end_marker(records, "torn", len(text), outcome="raised", exception="RuntimeError")
    with Server(store, tmp_path / "state", records=records) as server:
        assert until(lambda: rank_of(store, "torn")["ended"]["outcome"] == "raised"
                     and rank_of(store, "torn")["lines_skipped"] == 10), server.said()
        code, said, wrong = cli(store, "torn", tmp_path / "one.json")
    assert code == 0, wrong
    assert [row for row in said.splitlines() if row.startswith("Not stored: 10 lines.")], said
    assert "Run end: the session was closed by an exception (RuntimeError)." in said.splitlines(), said
    assert json.loads((tmp_path / "one.json").read_text())["run_state"]["state"] == "healthy"


@pytest.mark.parametrize("entry", [
    {"lines_skipped": 3}, {"lines_left_out": 3}, {"scalars_not_newer": 3},
    {"ended": {"state": "closed", "outcome": "raised", "exception": "KeyError"}},
], ids=lambda entry: next(iter(entry)))
def test_the_watcher_of_one_rank_writes_again_when_only_that_changes(tmp_path, entry):
    run = _run(tmp_path)
    _part(run, 0, 1, 0, 9)
    _write_report(run, _report(0, 1, 9))
    status = _status([{"rank": 0, "attempt": 1, "last_step": 9}])
    _write_status(run, status)
    changed = {**status, "ranks": [{**status["ranks"][0], **entry}]}
    seen = _watch_one(run, tmp_path / "one.json", lambda: None, lambda: _write_status(run, changed), lambda: None)
    said = seen[-1][1]["watchdog"]
    assert set(ev._rank_dropped_rows_said(changed, 0)) <= set(said), sorted(said)


def test_a_session_that_closed_in_the_ordinary_way_is_no_news_to_the_watcher_of_one_rank(tmp_path):
    run = _run(tmp_path)
    _part(run, 0, 1, 0, 9)
    _write_report(run, _report(0, 1, 9))
    status = _status([{"rank": 0, "attempt": 1, "last_step": 9}])
    _write_status(run, status)
    closed = {**status, "ranks": [{**status["ranks"][0], "ended": {"state": "closed", "outcome": "finished"}}]}
    seen = _watch_one(run, tmp_path / "one.json", lambda: None, lambda: _write_status(run, closed), lambda: None)
    assert len(seen) == 1, [evidence["watchdog"] for _, evidence in seen]
