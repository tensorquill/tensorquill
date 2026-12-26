"""What the text of the store's readers says of a session that an exception closed, as the server's status holds it (`ended` in a
rank's entry): `--rank all` and one rank's `--watch`. The stores are written by hand in the shape the server writes, with empty
parts; the raw file's reader says the same of a records file's end marker."""

import json
import sys

import pytest

from tensorquill import evidence as ev

from test_lane_ad1_readers import _part, _report, _run, _status, _write_report, _write_status


def _raised(exception):
    return {"ended": {"state": "closed", "outcome": "raised", **({"exception": exception} if exception else {})}}


def _store(tmp_path, *entries):
    run = _run(tmp_path)
    for rank in range(len(entries)):
        _part(run, rank, 1, 0, 9)
        _write_report(run, _report(rank, 1, 9))
    _write_status(run, _status([{"rank": rank, "attempt": 1, "last_step": 9, "state": "finished", **entry}
                                for rank, entry in enumerate(entries)], summary="finished"))
    return run


CLOSED = {"ended": {"state": "closed", "outcome": "closed"}}


@pytest.mark.parametrize("entries, wanted", [
    ([_raised("RuntimeError")] * 2, ["Run end: the sessions of ranks 0-1 were closed by an exception (RuntimeError)."]),
    ([CLOSED, _raised("ValueError"), {}], ["Run end: the session of rank 1 was closed by an exception (ValueError)."]),
    ([_raised("ValueError"), _raised(None), _raised("KeyError"), _raised("KeyError")],
     ["Run end: the sessions of ranks 0-3 were closed by an exception (KeyError, ValueError, unknown)."]),
    ([CLOSED, {"ended": {"state": "without_notice", "seen": "clean_close_without_end"}}], []),
    ([CLOSED, {"ended": "raised"}], []),
])
def test_the_text_of_every_rank_names_the_exceptions_that_closed_sessions(tmp_path, capsys, monkeypatch, entries, wanted):
    """An end that is no exception gives no line and changes no verdict. An `ended` that is not of the type the server writes
    (the last row's text) gives no line either: it is not read, and the run says that its status was not checked."""
    out = tmp_path / "all.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(_store(tmp_path, *entries)), "--rank", "all", "-o", str(out)])
    ev.main()
    said = capsys.readouterr().out
    assert [line for line in said.splitlines() if line.startswith("Run end")] == wanted, said
    if all(isinstance(entry.get("ended", {}), dict) for entry in entries):
        assert "Run state: healthy" in said, "such an end changes no verdict"
    else:
        assert "Not checked (status)" in said and "(ranks[].ended)" in said, said
        assert "Run state: degraded (not checked: status)" in said, said
    assert ("closed_by_exception" in json.loads(out.read_text())["watchdog"]) == bool(wanted)


@pytest.mark.parametrize("entries, wanted", [
    ([_raised("RuntimeError"), CLOSED], ["Run end: the session was closed by an exception (RuntimeError)."]),
    ([CLOSED, _raised("RuntimeError")], []),
])
def test_the_text_of_one_rank_s_report_names_its_own_exception(tmp_path, entries, wanted):
    seen = []
    ev.watch(_store(tmp_path, *entries) / "rank=0", tmp_path / "one.json", interval=0.0, polls=1,
             on_update=lambda evidence, _path: seen.append(ev.incident_summary(evidence)))
    assert [line for line in seen[0].splitlines() if line.startswith("Run end")] == wanted, seen[0]
