"""A status written before a rank's newer attempt is older than that attempt's report, not newer.

`_not_current_by_status` compared the attempt a status shows for a rank with the attempt its report
judged for being different, never for which of the two is the later. After a job is started again,
a report of the new attempt stood beside a status written before it, and the rank read as
`earlier_attempt`: "attempt 203 was judged, and the server's status shows attempt 102". The all-ranks
view then left the rank out, its incidents too, until the next status (`--watchdog-seconds`, 10 by
default). Reproduced with the real server on Dec 23, 2026 (the last test here).

Which attempt is the later is what the server stored (`attempts.json`, contract 1), never the
numbers: the fixtures number their attempts both ways. A store with no such file, or one that does
not list both attempts, says nothing of the order, and the rank stays unknown as before.

What the rule keeps: a status that shows a later attempt than the one judged still makes the report
an earlier attempt's, the run state still calls a rank whose status and report name different attempts
unknown (the status says nothing of the judged attempt, so the run is never healthy by it), and a rank
of the previous job keeps its incidents without clearing the new job.

All but the last test write their stores by hand and need no server binary.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from tensorquill import compare as cmp
from tensorquill import evidence as ev

RUN = "lagging-status"
NAN = {"kind": "non_finite", "step": 1, "layers": ["blk"], "grads": []}


def _report(rank: int, attempt: int, last: int, incidents: list[dict] | None = None) -> dict:
    return {
        "schema_version": 1, "source": "tensorquill-server", "run_id": RUN, "rank": rank, "attempt": attempt,
        "last_step": last, "steps": last + 1, "incidents": incidents or [], "checked": list(ev.SERVER_KINDS),
        "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN},
    }


def _status(ranks: list[dict], summary: str = "active", **extra) -> dict:
    return {
        "schema_version": 1, "run_id": RUN, "summary": summary, "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": len(ranks), "missing_ranks": [], "incidents": [],
        "ranks": [{"phase": "train", "state": "active", "severity": None, "stream": "open", **r} for r in ranks],
        "pauses": {}, "recommended_silent_seconds": None, **extra,
    }


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "store" / "runs" / RUN
    run.mkdir(parents=True)
    return run


def _part(run: Path, rank: int, attempt: int, first: int, last: int) -> None:
    folder = run / f"rank={rank}" / f"attempt={attempt}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"part-{first:08d}-{last:08d}.parquet").write_bytes(b"")


def _order(run: Path, rank: int, attempts: list[int]) -> None:
    """The rank's `attempts.json` as the server writes it (server/src/storage/attempts.rs, `to_json`)."""
    (run / f"rank={rank}" / "attempts.json").write_text(json.dumps({
        "schema_version": 1, "run_id": RUN, "rank": rank,
        "attempts": [{"attempt": a, "by": "claim", "first_seen_ms": 1_700_000_000_000 + n} for n, a in enumerate(attempts)],
    }))


def _write_report(run: Path, report: dict) -> None:
    (run / f"rank={report['rank']}" / "incidents.json").write_text(json.dumps(report))


def _write_status(run: Path, status: dict) -> None:
    (run / "watchdog.json").write_text(json.dumps(status))


def _started_again(run: Path, first: int, second: int, incidents: list[dict] | None = None, *, order: bool = True) -> None:
    """Rank 0 stored step 0 as attempt `first`, was started again as `second` and stored step 1, and its report is
    of `second`. The status is the one written before `second` began: it still shows `first`."""
    _part(run, 0, first, 0, 0)
    _part(run, 0, second, 1, 1)
    if order:
        _order(run, 0, [first, second])
    _write_report(run, _report(0, second, 1, incidents))
    _write_status(run, _status([{"rank": 0, "attempt": first, "last_step": 0}]))


def _codes(evidence: dict) -> list[str]:
    return [reason["code"] for reason in evidence["run_state"]["reasons"]]


def _unknown(evidence: dict) -> list[int]:
    return [rank for reason in evidence["run_state"]["reasons"] if reason["code"] == "ranks_unknown"
            for rank in reason["ranks"]]


# --- The rule ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("first, second", [(102, 203), (900, 2)])
def test_a_status_at_an_attempt_stored_before_the_judged_one_is_the_older_of_the_two(first, second):
    lagging = {"ranks": [{"rank": 0, "attempt": first, "last_step": 0}]}
    # fail-before: {0: "attempt 203 was judged, and the server's status shows attempt 102"}
    assert ev._not_current_by_status(lagging, {0: second}, {0: [first, second]}) == {}
    # The status shows the later of the two: the report is an earlier attempt's, whatever the numbers.
    newer = {"ranks": [{"rank": 0, "attempt": second, "last_step": 1}]}
    assert f"shows attempt {second}" in ev._not_current_by_status(newer, {0: first}, {0: [first, second]})[0]
    marked = {"ranks": [{"rank": 0, "attempt": second, "last_step": None, "attempt_without_steps": True}]}
    assert f"started again as attempt {second}" in ev._not_current_by_status(marked, {0: first}, {0: [first, second]})[0]
    # A mark left from when the older attempt had stored nothing is as old as that attempt.
    marked = {"ranks": [{"rank": 0, "attempt": first, "last_step": None, "attempt_without_steps": True}]}
    assert ev._not_current_by_status(marked, {0: second}, {0: [first, second]}) == {}


@pytest.mark.parametrize("first, second", [(102, 203), (900, 2)])
def test_no_order_is_assumed_where_the_store_gives_none(first, second):
    lagging = {"ranks": [{"rank": 0, "attempt": first, "last_step": 0}]}
    for orders in (None, {}, {0: None}, {0: []}, {0: [first]}, {0: [second]}, {1: [first, second]}):
        found = ev._not_current_by_status(lagging, {0: second}, orders)
        assert f"shows attempt {first}" in found[0], orders
    # As it was called before there was an order to give.
    assert f"shows attempt {first}" in ev._not_current_by_status(lagging, {0: second})[0]
    # A judgment whose attempt is not known is not placed either.
    marked = {"ranks": [{"rank": 0, "attempt": first, "last_step": None, "attempt_without_steps": True}]}
    assert "started again" in ev._not_current_by_status(marked, {0: None}, {0: [first, second]})[0]


def test_the_look_of_a_rank_carries_the_order_its_store_holds(tmp_path):
    run = _run(tmp_path)
    _started_again(run, 900, 2)
    look = ev.read_server_report(run / "rank=0")
    assert (look["state"], look["stored"], look["stored_order"]) == ("current", (2, 1), [900, 2])
    (run / "rank=0" / "attempts.json").unlink()
    assert ev.read_server_report(run / "rank=0")["stored_order"] is None


# --- The all-ranks view --------------------------------------------------------------------------------

@pytest.mark.parametrize("first, second", [(102, 203), (900, 2)])
def test_the_all_ranks_view_keeps_the_incidents_of_a_report_newer_than_the_status(tmp_path, first, second):
    run = _run(tmp_path)
    _started_again(run, first, second, [NAN])
    view = ev.all_ranks_evidence(run)
    # fail-before: ranks_by_state {"earlier_attempt": [0]}, no judged rank and no incident group
    assert view["ranks_by_state"] == {"current": [0]}
    assert (view["judged_ranks"], view["ranks_with_incidents"], view["unknown_ranks"]) == ([0], [0], [])
    assert [(g["kind"], g["step"], g["ranks"]) for g in view["incident_groups"]] == [("non_finite", 1, [0])]
    assert view["ranks"][0]["detection"]["judged"] is True and "last_report" not in view["ranks"][0]
    # The status says nothing of the attempt that was judged: the rank is still one the run state cannot clear.
    assert view["run_state"]["state"] == "unhealthy" and _unknown(view) == [0]


@pytest.mark.parametrize("summary", ["active", "finished"])
def test_a_clean_report_beside_an_older_status_is_never_healthy(tmp_path, summary):
    run = _run(tmp_path)
    _started_again(run, 102, 203)
    status = _status([{"rank": 0, "attempt": 102, "last_step": 0, "state": summary}], summary)
    _write_status(run, status)
    view = ev.all_ranks_evidence(run)
    assert (view["judged_ranks"], view["ranks_with_incidents"]) == ([0], [])
    assert view["run_state"]["state"] == "unknown" and _unknown(view) == [0]
    # And `run_state` itself, which is given no order: different attempts leave the rank unknown.
    found = ev.run_state(incidents=[], steps_judged=True, status=status, judged_ranks=[0], judged_attempts={0: 203})
    assert found["state"] == "unknown" and found["reasons"][0]["ranks"] == [0]


@pytest.mark.parametrize("first, second", [(102, 203), (900, 2)])
def test_a_status_that_shows_the_later_attempt_still_sets_the_older_report_aside(tmp_path, first, second):
    """The control: `second` claimed the rank (it is in `attempts.json`) and has stored nothing, so the report of
    `first` is current with the store, and the status already shows `second`."""
    run = _run(tmp_path)
    _part(run, 0, first, 0, 1)
    _order(run, 0, [first, second])
    _write_report(run, _report(0, first, 1, [NAN]))
    for entry in ({"attempt": second, "last_step": None, "attempt_without_steps": True},
                  {"attempt": second, "last_step": None}):
        _write_status(run, _status([{"rank": 0, **entry}]))
        view = ev.all_ranks_evidence(run)
        assert view["ranks_by_state"] == {ev.EARLIER_ATTEMPT: [0]}, entry
        assert (view["judged_ranks"], view["ranks_with_incidents"], view["incident_groups"]) == ([], [], [])
        # What the earlier attempt's report found is still shown, as its last report.
        assert [i["kind"] for i in view["ranks"][0]["last_report"]["incidents"]] == ["non_finite"]
        assert view["run_state"]["state"] == "unknown"


@pytest.mark.parametrize("first, second", [(102, 203), (2, 900)])
def test_a_store_with_no_order_of_its_own_leaves_the_rank_unknown(tmp_path, first, second):
    """No `attempts.json`: the newest stored attempt is the highest number, and nothing says the status's attempt
    came before it."""
    run = _run(tmp_path)
    _started_again(run, first, second, [NAN], order=False)
    view = ev.all_ranks_evidence(run)
    assert view["ranks_by_state"] == {ev.EARLIER_ATTEMPT: [0]} and view["judged_ranks"] == []
    assert view["run_state"]["state"] == "unknown"
    # An order that does not list the status's attempt places nothing either.
    _order(run, 0, [second])
    assert ev.all_ranks_evidence(run)["ranks_by_state"] == {ev.EARLIER_ATTEMPT: [0]}


def test_a_rank_of_the_previous_job_keeps_its_incidents_and_clears_nothing(tmp_path):
    """Rank 0 was started again (its report is newer than the status); rank 1 has not returned, and the status keeps
    it from the job before (`restart[].previous_job`)."""
    old = {"kind": "non_finite", "step": 4, "layers": ["head"], "grads": []}
    for clean in (False, True):
        run = _run(tmp_path / ("clean" if clean else "found"))
        _started_again(run, 102, 203)
        _part(run, 1, 101, 0, 9)
        _order(run, 1, [101])
        _write_report(run, _report(1, 101, 9, [] if clean else [old]))
        _write_status(run, _status(
            [{"rank": 0, "attempt": 102, "last_step": 0},
             {"rank": 1, "attempt": 101, "last_step": 9, "state": "finished", "stream": "closed"}],
            restart=[{"rank": 1, "previous_job": True}]))
        view = ev.all_ranks_evidence(run)
        assert view["ranks_by_state"] == {"current": [0, 1]}
        assert view["ranks_with_incidents"] == ([] if clean else [1])
        assert [(g["kind"], g["ranks"]) for g in view["incident_groups"]] == ([] if clean else [("non_finite", [1])])
        # Neither rank's report says the new job is covered.
        assert view["run_state"]["state"] == ("unknown" if clean else "unhealthy") and _unknown(view) == [0, 1]


# --- The watchers, the command line and `compare` ---------------------------------------------------------

class _Steps:
    """A `trigger` for the watchers that does one thing before each look: `steps[n]()` before look n."""

    def __init__(self, *steps) -> None:
        self.steps, self.looks, self.seen = list(steps), 0, []

    def tick(self) -> None:
        if self.looks < len(self.steps):
            self.steps[self.looks]()
        self.looks += 1

    def look(self, evidence, written, rank=None) -> None:
        self.seen.append((self.looks, json.loads(json.dumps(evidence))))


def _first_attempt(run: Path) -> None:
    _part(run, 0, 102, 0, 0)
    _order(run, 0, [102])
    _write_report(run, _report(0, 102, 0))
    _write_status(run, _status([{"rank": 0, "attempt": 102, "last_step": 0}]))


def _second_attempt(run: Path) -> None:
    """Attempt 203's first part, the order and its report arrive; the status is not rewritten yet."""
    _part(run, 0, 203, 1, 1)
    _order(run, 0, [102, 203])
    _write_report(run, _report(0, 203, 1, [NAN]))


def test_the_watcher_of_all_ranks_keeps_the_rank_through_the_status_that_lags(tmp_path):
    run = _run(tmp_path)
    trigger = _Steps(lambda: _first_attempt(run), lambda: _second_attempt(run))
    ev.watch(run, tmp_path / "all.json", interval=0.0, polls=2, rank="all", trigger=trigger)
    first, second = trigger.seen[0][1], trigger.seen[-1][1]
    assert first["judged_ranks"] == [0] and first["run_state"]["state"] == "healthy"
    # fail-before: ranks_by_state {"earlier_attempt": [0]} and no incident group
    assert second["ranks_by_state"] == {"current": [0]} and second["ranks_with_incidents"] == [0]
    assert second["run_state"]["state"] == "unhealthy"
    assert json.loads((tmp_path / "all.json").read_text())["ranks_with_incidents"] == [0]


def test_the_watcher_of_one_rank_lists_the_incident_and_is_never_healthy_by_the_older_status(tmp_path):
    run = _run(tmp_path)
    _first_attempt(run)  # the rank's folder is there when the watcher starts
    trigger = _Steps(lambda: None, lambda: _second_attempt(run))
    ev.watch(run / "rank=0", tmp_path / "one.json", interval=0.0, polls=2, trigger=trigger)
    last = trigger.seen[-1][1]
    assert last["detection"]["state"] == "current" and last["detection"]["report_attempt"] == 203
    assert [i["kind"] for i in last["incidents"]] == ["non_finite"] and last["run_state"]["state"] == "unhealthy"
    # A clean report of the new attempt: the older status does not make the run healthy.
    clean = _run(tmp_path / "clean")
    _first_attempt(clean)
    trigger = _Steps(lambda: None, lambda: (_second_attempt(clean), _write_report(clean, _report(0, 203, 1))))
    ev.watch(clean / "rank=0", tmp_path / "clean.json", interval=0.0, polls=2, trigger=trigger)
    last = trigger.seen[-1][1]
    assert last["run_state"]["state"] == "unknown" and "ranks_unknown" in _codes(last)


def test_the_command_line_writes_the_view_with_the_incident(tmp_path, monkeypatch, capsys):
    run = _run(tmp_path)
    _started_again(run, 900, 2, [NAN])
    out = tmp_path / "all.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(run), "--rank", "all", "-o", str(out)])
    ev.main()
    text = capsys.readouterr().out
    view = json.loads(out.read_text())
    # fail-before: no judged rank, and "Run state: unknown"
    assert (view["judged_ranks"], view["ranks_with_incidents"]) == ([0], [0])
    assert "Run state: unhealthy" in text and "non_finite" in text


@pytest.mark.parametrize("read_parts", [True, False])
def test_compare_reads_the_rank_whose_report_is_newer_than_the_status(tmp_path, read_parts):
    run = _run(tmp_path)
    _started_again(run, 900, 2, [NAN])
    opened = cmp.open_run(RUN, tmp_path / "store", rank=0, read_parts=read_parts)
    # fail-before: unknown_ranks [0], "earlier_attempt: attempt 2 was judged, and the server's status shows attempt 900"
    assert "unknown_ranks" not in opened["read_from"]
    assert [i["kind"] for i in opened["evidence"]["incidents"]] == ["non_finite"]
    assert opened["evidence"]["run_state"]["state"] == "unhealthy"


def test_compare_keeps_the_rank_beside_one_whose_parts_are_judged_here(tmp_path):
    """Rank 1's report is behind its store, so with the parts read every rank goes through `combine_rank_evidence`;
    its parts are empty files here and cannot be read, which leaves it unknown and rank 0 as the status leaves it."""
    run = _run(tmp_path)
    _started_again(run, 900, 2, [NAN])
    _part(run, 1, 1, 0, 9)
    _part(run, 1, 1, 10, 19)
    _order(run, 1, [1])
    _write_report(run, _report(1, 1, 9))
    _write_status(run, _status([{"rank": 0, "attempt": 900, "last_step": 0}, {"rank": 1, "attempt": 1, "last_step": 19}]))
    opened = cmp.open_run(RUN, tmp_path / "store", read_parts=True)
    read = opened["read_from"]
    # fail-before: judged_ranks [] and unknown_ranks [0, 1]
    assert (read["judged_ranks"], read["unknown_ranks"]) == ([0], [1])
    assert opened["evidence"]["run_state"]["state"] == "unhealthy"


def test_the_combined_view_takes_each_ranks_stored_order():
    def per_rank(attempt: int) -> dict:
        return {"rank": 0, "incidents": [dict(NAN)], "last_step": 1,
                "detection": {"source": "server", "state": "current", "report_attempt": attempt}}

    status = _status([{"rank": 0, "attempt": 900, "last_step": 0}])
    # fail-before (no such argument; without it, as before): judged [] and unknown [0]
    kept = ev.combine_rank_evidence({0: per_rank(2)}, status=status, status_expected=True, stored_orders={0: [900, 2]})
    assert (kept["judged_ranks"], kept["unknown_ranks"], kept["ranks_with_incidents"]) == ([0], [], [0])
    assert kept["run_state"]["state"] == "unhealthy"
    for orders in (None, {0: None}, {0: [2, 900]}):
        left = ev.combine_rank_evidence({0: per_rank(2)}, status=status, status_expected=True, stored_orders=orders)
        assert (left["judged_ranks"], left["unknown_ranks"]) == ([], [0]), orders


# --- The words of the run state ------------------------------------------------------------------------------

NEWER = ("1 rank with a report newer than the server's status (0): what the report found is listed, and the status"
         " says nothing of the attempt it judged")
NO_REPORT = "1 rank without a current report ({}): nothing is said about incidents on them"


def _unknown_reason(evidence: dict) -> dict:
    return next(reason for reason in evidence["run_state"]["reasons"] if reason["code"] == "ranks_unknown")


@pytest.mark.parametrize("first, second", [(102, 203), (900, 2)])
@pytest.mark.parametrize("incidents", [[NAN], []])
def test_the_run_state_says_what_is_shown_of_a_rank_whose_report_is_newer_than_the_status(tmp_path, first, second, incidents):
    """The rank's report is shown and its incidents counted, and the reason for it being unknown read "1 rank without a
    current report (0): nothing is said about incidents on them" (Dec 23, 2026). The code, the state and the ranks are
    as they were."""
    run = _run(tmp_path)
    _started_again(run, first, second, incidents)
    view = ev.all_ranks_evidence(run)
    reason = _unknown_reason(view)
    # fail-before: "1 rank without a current report (0): nothing is said about incidents on them"
    assert reason == {"state": "unknown", "code": "ranks_unknown", "ranks": [0], "detail": NEWER}
    assert view["run_state"]["state"] == ("unhealthy" if incidents else "unknown")
    assert (view["judged_ranks"], view["unknown_ranks"], view["ranks_with_incidents"]) == ([0], [], [0] if incidents else [])
    line = ev.run_state_line(view)
    assert "nothing is said about incidents" not in line
    assert line == ("Run state: unhealthy (1 incident listed: non_finite)" if incidents else f"Run state: unknown ({NEWER})")


def test_the_words_are_as_before_where_the_store_gives_no_order_or_the_status_is_the_later(tmp_path):
    run = _run(tmp_path / "no-order")
    _started_again(run, 102, 203, [NAN], order=False)
    assert _unknown_reason(ev.all_ranks_evidence(run))["detail"] == NO_REPORT.format(0)
    run = _run(tmp_path / "later")
    _part(run, 0, 102, 0, 1)
    _order(run, 0, [102, 203])
    _write_report(run, _report(0, 102, 1, [NAN]))
    _write_status(run, _status([{"rank": 0, "attempt": 203, "last_step": None, "attempt_without_steps": True}]))
    assert _unknown_reason(ev.all_ranks_evidence(run))["detail"] == NO_REPORT.format(0)


def test_run_state_takes_the_order_for_its_words_alone():
    status = _status([{"rank": 0, "attempt": 102, "last_step": 0}])
    given = dict(incidents=[], steps_judged=True, status=status, judged_ranks=[0], judged_attempts={0: 203})
    for orders in (None, {}, {0: None}, {0: [203, 102]}, {0: [102]}, {1: [102, 203]}):
        found = ev.run_state(**given, stored_orders=orders)
        assert found["state"] == "unknown" and found["reasons"][0]["detail"] == NO_REPORT.format(0), orders
    found = ev.run_state(**given, stored_orders={0: [102, 203]})
    assert found == {"state": "unknown", "reasons": [{"state": "unknown", "code": "ranks_unknown", "ranks": [0], "detail": NEWER}]}
    # A stop the older status names is said as before.
    stopped = _status([{"rank": 0, "attempt": 102, "last_step": 0, "state": "capture_stopped",
                        "capture_stopped": {"reason": "sink_error", "step": 0}}])
    found = ev.run_state(**{**given, "status": stopped}, stored_orders={0: [102, 203]})
    assert found["reasons"][0]["detail"] == NO_REPORT.format(0) and found["reasons"][1]["code"] == "capture_stopped"


def test_a_rank_of_the_previous_job_is_said_apart_from_the_one_whose_report_is_newer(tmp_path):
    """Rank 1, kept from the job before, is unknown as it was; rank 0's report is the newer of its two files."""
    run = _run(tmp_path)
    _started_again(run, 102, 203)
    _part(run, 1, 101, 0, 9)
    _order(run, 1, [101])
    _write_report(run, _report(1, 101, 9, [NAN]))
    _write_status(run, _status(
        [{"rank": 0, "attempt": 102, "last_step": 0},
         {"rank": 1, "attempt": 101, "last_step": 9, "state": "finished", "stream": "closed"}],
        restart=[{"rank": 1, "previous_job": True}]))
    view = ev.all_ranks_evidence(run)
    reason = _unknown_reason(view)
    # fail-before: "2 ranks without a current report (0-1): nothing is said about incidents on them"
    assert reason["detail"] == f"{NO_REPORT.format(1)}; {NEWER}"
    assert (reason["state"], reason["ranks"], view["ranks_with_incidents"]) == ("unknown", [0, 1], [1])


def test_the_view_of_one_rank_and_compare_say_the_same(tmp_path):
    run = _run(tmp_path)
    _first_attempt(run)
    trigger = _Steps(lambda: None, lambda: _second_attempt(run))
    ev.watch(run / "rank=0", tmp_path / "one.json", interval=0.0, polls=2, trigger=trigger)
    # fail-before: "1 rank without a current report (0): nothing is said about incidents on them", beside the incident
    assert _unknown_reason(trigger.seen[-1][1])["detail"] == NEWER
    opened = cmp.open_run(RUN, tmp_path / "store", rank=0, read_parts=False)
    assert _unknown_reason(opened["evidence"])["detail"] == NEWER
    opened = cmp.open_run(RUN, tmp_path / "store", read_parts=True)
    assert _unknown_reason(opened["evidence"])["detail"] == NEWER


# --- The real server ---------------------------------------------------------------------------------------

def test_a_job_started_again_beside_the_status_written_before_it(tmp_path):
    """Rank 0 sends step 0 as attempt 900 and ends; the status of that moment is kept. It is started again as
    attempt 2 (a smaller number) and sends a step with a NaN gradient norm, which the judge reports. The run folder
    is then read with the kept status in place of the newer one: what a reader meets for up to
    `--watchdog-seconds` after a restart."""
    pytest.importorskip("pyarrow.flight")
    import shutil

    import test_lane_w2_attempt_order as w2

    if w2.BINARY is None:
        pytest.skip("tensorquill-server is not built")
    run_id, store = "started-again-status", tmp_path / "store"
    folder = store / "runs" / run_id

    def wait(path: Path, ready) -> dict:
        deadline = time.monotonic() + 30
        while True:
            found = w2.read_json(path)
            try:
                if found is not None and ready(found):
                    return found
            except (KeyError, IndexError, TypeError):
                pass
            assert time.monotonic() < deadline, f"{path.name} never read as waited for: {found}"
            time.sleep(0.05)

    server = w2.Server(store, judge=True)
    try:
        first = w2.Stream(server.endpoint, 900, run_id)
        first.send([w2.rec(900, 0, run_id)])
        wait(folder / "rank=0" / "incidents.json", lambda r: (r["attempt"], r["last_step"]) == (900, 0))
        wait(folder / "watchdog.json", lambda s: [(r["attempt"], r["last_step"]) for r in s["ranks"]] == [(900, 0)])
        before = (folder / "watchdog.json").read_bytes()
        first.close()
        second = w2.Stream(server.endpoint, 2, run_id)
        second.send([dict(w2.rec(2, 1, run_id), grad_norm="nan")])
        report = wait(folder / "rank=0" / "incidents.json", lambda r: r["attempt"] == 2 and r["incidents"])
        second.close()
        order = [entry["attempt"] for entry in w2.read_json(folder / "rank=0" / "attempts.json")["attempts"]]
        assert order == [900, 2] and [i["kind"] for i in report["incidents"]] == ["non_finite"]
    finally:
        server.stop()
    # Copied once nothing writes the folder (a status being replaced is a file that is gone a moment later).
    snapshot = Path(shutil.copytree(folder, tmp_path / "snapshot" / "runs" / run_id))
    (snapshot / "watchdog.json").write_bytes(before)
    view = ev.all_ranks_evidence(snapshot)
    # fail-before: "attempt 2 was judged, and the server's status shows attempt 900", no rank with incidents
    assert view["ranks"][0]["detection"]["state"] == "current", view["ranks"][0]["detection"]
    assert (view["judged_ranks"], view["ranks_with_incidents"]) == ([0], [0])
    assert [g["kind"] for g in view["incident_groups"]] == ["non_finite"]
    assert view["run_state"]["state"] == "unhealthy"
