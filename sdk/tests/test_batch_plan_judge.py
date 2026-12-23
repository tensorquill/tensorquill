"""The batch plan in the judge beside a real server: a rank's report is made again when the rank ends after its last part
was judged, also by a judge started in between, and a run without a plan is read as before."""
import json

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_batch as eb
from tensorquill import judge as jd
from tensorquill.sink import write_end_marker

from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
from test_batch_plan_ranks import note, rank_rows

KIND = eb.KIND
server = pytest.mark.skipif(not (HAS_BINARY and HAS_PYARROW), reason="needs the server binary and pyarrow")


@pytest.fixture(autouse=True)
def _no_token(monkeypatch):
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)


def write(folder, rows, end=False):
    """A rank's records file, with the end marker of a clean close when `end`."""
    folder.mkdir(exist_ok=True)
    path = folder / f"r.rank{rows[0]['rank']}.jsonl"
    path.write_text("".join(json.dumps({"schema_version": 1, **row}) + "\n" for row in rows), encoding="utf-8")
    if end:
        finish(path, rows)
    return path


def finish(path, rows):
    assert write_end_marker(path, run_id="r", rank=rows[0]["rank"], attempt=rows[0]["attempt"], last_step=rows[-1]["step"])


def report(store, rank=0):
    try:
        return json.loads((store / f"runs/r/rank={rank}/incidents.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def state(store, category="total_updates", rank=0):
    return report(store, rank).get("batch_plan", {}).get("categories", {}).get(category, {}).get("state")


def across(store):
    status = ev.read_watchdog(store / "runs/r/watchdog.json") or {}
    return ((status.get("replica") or {}).get("batch_plan") or {}).get("categories", {}).get("units", {}).get("state")


SHORT = {"microbatches": 1, "rows": 8, "updates": 5}
JOB = {"microbatches": 1, "rows": 16, "scope": "job"}


@server
def test_a_rank_that_ends_after_its_last_part_was_judged_is_reported_again(tmp_path):
    rows = rank_rows(0, *[[note()]] * 3, plan=SHORT, world=1)
    path = write(tmp_path / "records", rows)
    served = Served(tmp_path, tmp_path / "records", tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "r", {0: 2}), "the rank judged")
        assert state(served.store) == "pending" and not report(served.store)["incidents"]
        check = report(served.store)["kind_checks"][KIND]
        assert check["pending"] == ["total_updates"] and check["enough_history"] is False
        finish(path, rows)
        served.wait_for(lambda: state(served.store) == "mismatch", "the report with the end")
        [found] = report(served.store)["incidents"]
        assert (found["category"], found["planned"], found["observed"]) == ("total_updates", 5, 3)
        view = ev.all_ranks_evidence(served.store / "runs/r")
        assert view["kind_checks"][KIND]["categories"]["total_updates"] == "mismatch"
        served.wait_for(lambda: (ev.read_watchdog(served.store / "runs/r/watchdog.json") or {}).get("run_state", {}).get("state")
                        == "unhealthy", "the status to say it")
    finally:
        assert served.stop() == 0, served.said()


@server
def test_a_judge_restarted_before_the_end_does_not_leave_the_rank_pending(tmp_path):
    rows = rank_rows(0, *[[note()]] * 3, plan=SHORT, world=1)
    path = write(tmp_path / "records", rows)
    first = Served(tmp_path, tmp_path / "records", tmp_path / "store")
    try:
        first.wait_for(lambda: judged(first.store, "r", {0: 2}), "the rank judged")
    finally:
        assert first.stop() == 0, first.said()
    assert state(first.store) == "pending"
    second = Served(tmp_path, tmp_path / "records", tmp_path / "store")
    try:
        finish(path, rows)
        second.wait_for(lambda: state(second.store) == "mismatch", "the report with the end, by the new judge")
    finally:
        assert second.stop() == 0, second.said()


@server
def test_two_ranks_of_a_job_are_compared_and_a_peer_that_ends_short_is_missing(tmp_path):
    rows = {0: rank_rows(0, *[[note()]] * 3), 1: rank_rows(1, *[[note()]] * 2)}
    paths = {rank: write(tmp_path / "records", own) for rank, own in rows.items()}
    served = Served(tmp_path, tmp_path / "records", tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "r", {0: 2, 1: 1}) and across(served.store), "both ranks judged")
        assert across(served.store) == "pending"
        view = ev.all_ranks_evidence(served.store / "runs/r")
        assert view["kind_checks"][KIND]["pending"] == ["units"] and view["batch_plan"]["launches"][0]["updates_compared"] == 2
        finish(paths[1], rows[1])
        served.wait_for(lambda: across(served.store) == "unavailable", "the object made again once a rank ended")
        view = ev.all_ranks_evidence(served.store / "runs/r")
        assert eb.RANKS_MISSING in [item["check"] for item in view["not_checked"]]
        status = ev.read_watchdog(served.store / "runs/r/watchdog.json")
        assert eb.RANKS_MISSING in str(status["run_state"]["reasons"])
    finally:
        assert served.stop() == 0, served.said()


@server
def test_a_job_s_wrong_sum_is_one_incident_in_the_status_and_the_view(tmp_path):
    rows = {0: rank_rows(0, *[[note()]] * 3), 1: rank_rows(1, [note()], [note(9)], [note()])}
    for own in rows.values():
        write(tmp_path / "records", own, end=True)
    served = Served(tmp_path, tmp_path / "records", tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "r", {0: 2, 1: 2}) and across(served.store) == "mismatch", "the sum compared")
        view = ev.all_ranks_evidence(served.store / "runs/r")
        [found] = [i for i in view["run_incidents"] if i["kind"] == KIND]
        assert found["step"] == 1 and found["observed"] == 17 and not view["incident_groups"]
        status = ev.read_watchdog(served.store / "runs/r/watchdog.json")
        assert status["run_state"]["state"] == view["run_state"]["state"] == "unhealthy"
    finally:
        assert served.stop() == 0, served.said()


# --- the judge's looks, without a server -----------------------------------------------------------


class Store:
    """One rank's store written by hand, a judge over it whose reports land where the server keeps them, and how often
    a status was read."""

    def __init__(self, folder, monkeypatch):
        self.folder, self.monkeypatch, self.sent, self.reads = folder, monkeypatch, [], []
        original = jd._ev_status.read_watchdog
        monkeypatch.setattr(jd._ev_status, "read_watchdog", lambda path: (self.reads.append(path), original(path))[1])
        self.judge = self.started()

    def started(self):
        judge = jd.Judge(self.folder, "127.0.0.1:1", "unused", log=lambda line: None)
        self.monkeypatch.setattr(judge, "put", self.put)
        return judge

    def put(self, path, body):
        made = json.loads(body)
        self.sent.append(made)
        run = self.folder / "/".join(path.split("/")[3:5])
        if path.endswith("/report"):
            (run / f"rank={path.split('/')[6]}/incidents.json").write_bytes(body)
        else:
            status = json.loads((run / "watchdog.json").read_text(encoding="utf-8"))
            (run / "watchdog.json").write_text(json.dumps({**status, "replica": made["replica"]}), encoding="utf-8")
        return 204, "", ""

    def part(self, rows):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from tensorquill.flight import _row, flight_schema

        folder = self.folder / f"runs/r/rank={rows[0]['rank']}/attempt={rows[0]['attempt']}"
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist([_row({"schema_version": 1, **row}) for row in rows], schema=flight_schema()),
                       folder / f"part-{rows[0]['step']:08d}-{rows[-1]['step']:08d}.parquet")

    def says(self, rows, ended=False, **entry):
        path = self.folder / "runs/r/watchdog.json"
        held = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        path.write_text(json.dumps({**held, "schema_version": 1, "source": "tensorquill-server", "summary": "active", "ranks": [
            {"rank": 0, "state": "finished" if ended else "active", "attempt": rows[-1]["attempt"], "last_step": rows[-1]["step"],
             **({"ended": {"state": "closed", "outcome": "closed"}} if ended else {}), **entry}]}), encoding="utf-8")

    def total(self):
        return report(self.folder)["batch_plan"]["categories"]["total_updates"]


@pytest.fixture
def held(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    return Store(tmp_path, monkeypatch)


ROWS = rank_rows(0, *[[note()]] * 4, plan=SHORT, world=1)


def test_the_look_that_sees_the_end_reports_it_before_the_run_is_let_go(held):
    held.part(ROWS)
    held.says(ROWS)
    held.judge.look()
    assert held.total()["state"] == "pending" and "r" in held.judge.runs
    held.says(ROWS, ended=True)
    held.judge.look()
    assert held.total()["state"] == "mismatch"
    held.judge.look()
    assert "r" not in held.judge.runs
    sent = len(held.sent)
    held.judge.look()
    assert len(held.sent) == sent


def test_an_end_ahead_of_the_parts_waits_one_look_for_them(held):
    held.part(ROWS[:2])
    held.says(ROWS, ended=True)
    held.judge.look()
    assert held.total()["state"] == "pending" and "r" in held.judge.runs
    held.part(ROWS[2:])
    held.judge.look()
    assert held.total() == {"state": "mismatch", "compared": 4} and report(held.folder)["last_step"] == 3


def test_an_end_whose_part_never_comes_leaves_the_total_unavailable(held):
    held.part(ROWS[:2])
    held.says(ROWS[:2])
    held.judge.look()
    assert "r" in held.judge.runs
    held.says(ROWS, ended=True)
    for _ in range(3):
        held.judge.look()
    assert held.total()["not_checked"] == [eb.INCOMPLETE]
    sent = len(held.sent)
    held.judge.look()
    assert len(held.sent) == sent


@pytest.mark.parametrize("when", ["before the judge starts", "after its first look"])
def test_a_restarted_judge_reports_a_rank_it_would_leave_alone(held, when):
    held.part(ROWS)
    held.says(ROWS)
    held.judge.look()
    assert held.total()["state"] == "pending"
    new = held.started()
    if when == "after its first look":
        sent = len(held.sent)
        new.look()
        assert new.ranks[("r", 0)].skipped is not None and len(held.sent) == sent
    held.says(ROWS, ended=True)
    new.look()
    assert held.total()["state"] == "mismatch"


def test_a_resumed_rank_is_not_judged_with_the_end_of_its_last_attempt(held):
    plan = {**SHORT, "updates": 8}
    first = rank_rows(0, *[[note()]] * 4, plan=plan, world=1)
    held.part(first)
    held.says(first)
    held.judge.look()
    held.says(first, ended=True)
    held.judge.look()
    assert held.total()["state"] == "mismatch"
    second = rank_rows(0, *[[note()]] * 2, plan=plan, world=1, attempt=99, start=4)
    held.part(second)
    held.says(second)
    held.judge.look()
    assert report(held.folder)["last_step"] == 5 and held.total()["state"] == "pending"
    whole = rank_rows(0, *[[note()]] * 2, plan=plan, world=1, attempt=99, start=6)
    held.part(whole)
    held.says(whole, ended=True)
    held.judge.look()
    assert held.total()["state"] == "matched"
    new = held.started()
    new.look()
    assert new.ranks[("r", 0)].skipped_at == (99, 7), "a confirmed match does not need replay"


def test_a_stopped_capture_is_never_a_clean_end(held):
    held.part(ROWS)
    held.says(ROWS, state="capture_stopped", capture_stopped={"reason": "queue_full", "last_step": 3})
    held.judge.look()
    held.judge.look()
    assert held.total()["not_checked"] == [eb.INCOMPLETE]


def test_a_run_without_a_plan_is_read_and_reported_as_before(held):
    bare = [{key: value for key, value in row.items() if not key.startswith("batch_")} for row in ROWS]
    held.part(bare)
    held.says(bare)
    held.judge.look()
    assert "batch_plan" not in report(held.folder) and not held.judge.batch_waits
    new = held.started()
    new.look()
    del held.reads[:]
    new.look()
    assert held.reads == []
    held.judge.look()
    assert len(held.reads) == 1


def test_a_look_goes_through_no_rank_of_the_runs_without_a_plan(tmp_path):
    class Ranks(dict):
        walked = 0

        def items(self):
            Ranks.walked += 1
            return super().items()

    judge = jd.Judge(tmp_path, "127.0.0.1:1", "unused", log=lambda line: None)
    judge.looks, judge.ranks = 1, Ranks()
    for run in range(4):
        (tmp_path / f"runs/bare-{run}/rank=0").mkdir(parents=True)
        state = judge.ranks[(f"bare-{run}", 0)] = jd._Rank()
        state.skipped = set()
    judge.look()
    assert Ranks.walked == 0


@server
def test_a_mismatch_does_not_stop_the_judge_settling_a_later_tail(tmp_path):
    rows = rank_rows(0, [note(n=3)], [note(n=1)], plan={"microbatches": 2, "tail": "flush"}, world=1)
    path = write(tmp_path / "records", rows)
    served = Served(tmp_path, tmp_path / "records", tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "r", {0: 1}), "the rank judged")
        assert state(served.store, "grouping") == "mismatch"
        finish(path, rows)
        served.wait_for(lambda: any(g["check"] == eb.PASS_UNKNOWN for g in report(served.store)["not_checked"]),
                        "the unresolved tail after the earlier mismatch")
    finally:
        assert served.stop() == 0, served.said()


@server
def test_a_loader_end_after_flush_settles_the_job_without_another_step(tmp_path):
    records = tmp_path / "records"
    for rank in (0, 1):
        rows = rank_rows(rank, [note(4)])
        path = write(records, rows)
        assert write_end_marker(path, run_id="r", rank=rank, attempt=rows[0]["attempt"], last_step=0, batch_pass_end=0)
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "r", {0: 0, 1: 0}) and across(served.store) == "matched",
                        "the loader ends reach the job comparison")
    finally:
        assert served.stop() == 0, served.said()


@server
def test_the_end_can_disprove_an_apparent_match_at_the_last_stored_step(tmp_path):
    rows = rank_rows(0, [note()], plan={"updates": 1}, world=1)
    path = write(tmp_path / "records", rows)
    served = Served(tmp_path, tmp_path / "records", tmp_path / "store")
    try:
        served.wait_for(lambda: state(served.store) == "matched", "the stored step matches the plan")
        assert write_end_marker(path, run_id="r", rank=0, attempt=rows[0]["attempt"], last_step=2)
        served.wait_for(lambda: state(served.store) == "unavailable", "the end names a step missing from the store")
        assert report(served.store)["batch_plan"]["categories"]["total_updates"]["not_checked"] == [eb.INCOMPLETE]
    finally:
        assert served.stop() == 0, served.said()
