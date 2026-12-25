"""The judge's share of the whole values: each rank's records fed to its `RankCross`, and the run's cross-rank object
carrying `replica.whole_norms` (the block `evidence_whole.newest_whole` makes), within the intake's cap. Built
records; needs neither pyarrow nor the server binary. The row through a live server is in
`test_whole_norms_server.py`. And a judge started on the reports and the object that a judge of another revision
(`judge_revision`) left of the same rows.

Deliberate breaks, each made on the code of Dec 16, 2026 and taken out again, run on the five `test_whole_norms*.py`
files and `test_capture_stopped_every_reader.py` (macOS, CPU, PyTorch 2.15.0, Python 3.12):

- the judge's window of each rank not resolved across attempts in `newest_whole`, 1 fails: the test here of a restart
  under the same launch that has not reached the old last step.
"""

from __future__ import annotations

import copy
import json

import pytest

import tensorquill
from tensorquill import evidence as ev
from tensorquill import evidence_whole
from tensorquill import judge as jd

from _judge_harness import JUDGE_REVISION, WITHOUT_BATCHES
from test_batch_plan_ranks import note, rank_rows
from test_incident_batches import BAD, hit, row

LAUNCH = "d" * 32


def _records(rank: int, last: int, value: float, local: int) -> list[dict]:
    return [{"schema_version": 1, "run_id": "r", "rank": rank, "attempt": 10 + rank, "step": step,
             "grad_norms": {"w": value}, "grad_norm": value,
             **({"slices": {"v": 1, "launch": LAUNCH, "params": {"w": {"local": local, "whole": 12, "ranks": [0, 1]}}}}
                if step == 0 else {})} for step in range(last + 1)]


def _crosses(last1: int = 9) -> dict[int, jd.RankCross]:
    crosses = {}
    for rank, last, value, local in ((0, 9, 3.0, 8), (1, last1, 4.0, 4)):
        crosses[rank] = jd.RankCross(rank)
        records = _records(rank, last, value, local)
        crosses[rank].feed(records[:5], "part-a")
        crosses[rank].feed(records[5:], "part-b")
    return crosses


def test_the_cross_rank_object_carries_the_newest_whole_values_under_replica():
    made = jd.cross_rank_object(_crosses(last1=6), 1e-6)
    block = made["replica"]["whole_norms"]
    assert set(made) == {"duplicate_batches", "ranks_compared", "replica"}
    assert block["groups"][0]["step"] == 6 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 5.0
    assert [(e["why"], e["ranks"], e["through_step"]) for e in block["not_checked"]] == [("not_yet", [1], 6)]


def test_a_rank_judged_again_from_its_parts_gives_the_same_block():
    crosses = _crosses()
    rebuilt = {rank: jd.RankCross.whole(rank, [("part-a", _records(rank, 9, (3.0, 4.0)[rank], (8, 4)[rank]))])
               for rank in (0, 1)}
    assert jd.cross_rank_object(rebuilt, 1e-6)["replica"]["whole_norms"] == jd.cross_rank_object(crosses, 1e-6)[
        "replica"]["whole_norms"]


def test_records_with_no_label_give_no_block():
    crosses = {}
    for rank in (0, 1):
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed([{k: v for k, v in r.items() if k != "slices"} for r in _records(rank, 3, 1.0, 6)], "p")
    assert "whole_norms" not in jd.cross_rank_object(crosses, 1e-6)["replica"]


def test_over_the_intakes_cap_the_whole_values_go_first_and_say_so(monkeypatch):
    crosses = _crosses()
    for rank, cross in crosses.items():
        many = _records(rank, 9, 1.0, 6)
        for record in many:
            record["grad_norms"] = {f"p{i}": 1.0 for i in range(300)}
        many[0]["slices"]["params"] = {f"p{i}": {"local": 6, "whole": 12, "ranks": [0, 1]} for i in range(300)}
        cross.feed(many, "part-c")
    made = jd.cross_rank_object(crosses, 1e-6)
    size = len(jd._object_body(made))
    without = len(jd._object_body({**made, "replica": {**made["replica"], "whole_norms": evidence_whole.not_sent(
        made["replica"]["whole_norms"])}}))
    monkeypatch.setattr(jd, "INTAKE_CAP", (size + without) // 2)
    kept, body, fits = jd._within_cap(made)
    assert fits and json.loads(body) == kept
    assert kept["replica"]["whole_norms"]["groups"] == [] and kept["replica"]["whole_norms"]["not_checked"][0]["why"] == "not_sent"
    assert kept["replica"]["steps"] == made["replica"]["steps"]


def test_the_object_made_without_the_comparison_keeps_the_whole_values():
    judge = jd.Judge("/nonexistent", "127.0.0.1:1", "t", log=lambda line: None)
    made = jd.cross_rank_object(_crosses(), 1e-6)
    kept = json.loads(judge._not_made("r", made, "made too large by the test"))
    assert kept["replica"]["whole_norms"] == made["replica"]["whole_norms"]


def test_the_mark_of_the_object_names_the_whole_values_version():
    assert jd.Judge("/nonexistent", "127.0.0.1:1", "t", log=lambda line: None).made_with()["whole_norms"] == 1


def test_after_a_resume_below_the_last_step_the_judges_block_is_the_readers_newest_step():
    """Both ranks restart under a new launch at step 4 after writing through step 7: the steps 4 to 7 of the first
    start are rolled back. The judge's block and the reader's series agree on the newest step and its values, and
    neither shows a rolled-back step."""
    records = {}
    for rank, value in ((0, 3.0), (1, 4.0)):
        first = _records(rank, 7, value, (8, 4)[rank])
        second = _records(rank, 9, 2 * value, (8, 4)[rank])[4:]
        for row in second:  # noqa: F402 this function does not use the imported row
            row["attempt"] = 50 + rank
        second[0]["slices"] = {**first[0]["slices"], "launch": "f" * 32}
        records[rank] = first + second
    crosses = {}
    for rank in (0, 1):
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed(records[rank][:6], "part-a")
        crosses[rank].feed(records[rank][6:], "part-b")
    block = jd.cross_rank_object(crosses, 1e-6)["replica"]["whole_norms"]
    series = evidence_whole.whole_series(records)
    newest = series["steps"][-1]
    (group,) = block["groups"]
    assert block["launch"] == newest["launch"] == "f" * 32
    assert group["step"] == newest["step"] == 9
    assert group["params"]["w"]["grad_norm"] == newest["groups"][0]["params"]["w"]["grad_norm"]
    assert group["params"]["w"]["grad_norm"]["whole"] == 10.0
    assert [e["step"] for e in series["steps"]] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert [e["launch"] for e in series["steps"]].count("d" * 32) == 4


def test_a_restart_under_the_same_launch_that_has_not_reached_the_old_last_step_shows_no_rolled_back_step():
    """A second session in the same processes (the same launch) restarts at step 4 after the first wrote through
    step 7 and has reached step 5: steps 6 and 7 were rolled back, so the newest step is 5, in the block as in the
    series."""
    records = {}
    for rank, value in ((0, 3.0), (1, 4.0)):
        first = _records(rank, 7, value, (8, 4)[rank])
        second = _records(rank, 5, 2 * value, (8, 4)[rank])[4:]
        for row in second:  # noqa: F402 this function does not use the imported row
            row["attempt"] = 50 + rank
        second[0]["slices"] = dict(first[0]["slices"])
        records[rank] = first + second
    crosses = {}
    for rank in (0, 1):
        crosses[rank] = jd.RankCross(rank)
        crosses[rank].feed(records[rank], "part-a")
    block = jd.cross_rank_object(crosses, 1e-6)["replica"]["whole_norms"]
    series = evidence_whole.whole_series(records)
    assert series["steps"][-1]["step"] == 5
    assert block["groups"][0]["step"] == 5 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 10.0


# --- what a judge of another revision left ------------------------------------------------------


REPORTS = ("ranks/0/report", "ranks/1/report")
OBJECT = "cross-rank"


class Store:
    """A store written by hand, and no server: each part has the name the server gives one and holds its records as
    JSON lines, and what a judge hands over lands in the file the server keeps it in. A document is named by the end
    of its path at the intake."""

    def __init__(self, folder, monkeypatch, rows):
        self.folder, self.monkeypatch, self.run, self.parts = folder, monkeypatch, folder / "runs" / "r", []
        attempts = {}
        for row in rows:  # noqa: F402 this function does not use the imported row
            attempts.setdefault((row["rank"], row["attempt"]), []).append(row)
        for (rank, attempt), own in sorted(attempts.items()):
            part = self.run / f"rank={rank}/attempt={attempt}/part-{own[0]['step']:08}-{own[-1]['step']:08}.parquet"
            part.parent.mkdir(parents=True)
            part.write_text("".join(json.dumps(row) + "\n" for row in own), encoding="utf-8")
            self.parts.append((rank, part.name))
        self.write(OBJECT, {"schema_version": 1, "ranks": []})
        monkeypatch.setattr(jd, "_read_records", lambda part: [
            json.loads(line) for line in part.read_text(encoding="utf-8").splitlines()])

    def file(self, name):
        return self.run / ("watchdog.json" if name == OBJECT else f"rank={name.split('/')[1]}/incidents.json")

    def read(self, name):
        return json.loads(self.file(name).read_text(encoding="utf-8"))

    def write(self, name, document):
        self.file(name).write_text(json.dumps(document), encoding="utf-8")

    def restart(self, looks=2, refuse=lambda name, body: None):
        """What a judge started now hands over in its first looks, and the parts it reads for it. `refuse` gives the
        intake's answer to a document it does not take."""
        sent, reads, self.said = [], [], []

        def put(path, body):
            name = path.removeprefix("/v1/judge/runs/r/")
            if refused := refuse(name, body):
                return refused
            sent.append(name)
            self.write(name, {**(self.read(name) if name == OBJECT else {}), **json.loads(body)})
            return 204, "", ""

        self.monkeypatch.setattr(jd, "PART_READS", reads)
        self.judge = jd.Judge(self.folder, "127.0.0.1:1", "unused", log=self.said.append)
        self.judge.put = put
        for _ in range(looks):
            self.judge.look()
        return sent, sorted((read["rank"], read["part"]) for read in reads)


def _resumed(rank: int) -> list[dict]:
    """Ten updates in two attempts where nine were planned, and two checks of a weight that two ranks hold in slices:
    5.0 whole at step 5 and 10.0 at step 9."""
    rows: list[dict] = []
    for launch, attempt, start in (("one", 10 + rank, 0), ("two", 20 + rank, 5)):
        rows += rank_rows(rank, *[[note()]] * 5, plan={"microbatches": 1, "rows": 8, "updates": 9}, launch=launch,
                          attempt=attempt, start=start)
        rows[start]["slices"] = {"v": 1, "launch": launch, "params": {
            "w": {"local": (8, 4)[rank], "whole": 12, "ranks": [0, 1]}}}
    rows[5]["weight_norms"], rows[9]["weight_norms"] = {"w": 3.0 + rank}, {"w": 6.0 + 2 * rank}
    return [{"schema_version": 1, **row} for row in rows]


def without_guidance(report: dict) -> dict:
    """A rank's report as a judge sends it without the guidance of its incidents."""
    return {**report, "incidents": [{k: v for k, v in i.items() if k != "guidance"} for i in report["incidents"]]}


def _older(name: str, document: dict) -> dict:
    """The document as another judge left it: rank 1's report with another revision's mark and the others with none, the
    update past the plan not counted, and the weights those of the check before the newest."""
    old = copy.deepcopy(document)
    if name == OBJECT:
        old["replica"]["made_with"].pop("judge_revision", None)
        old["replica"]["whole_norms"]["groups"][0]["weights"] = {"step": 5, "params": {
            "w": {"whole": 5.0, "by_rank": {"0": 3.0, "1": 4.0}, "slice": True}}}
        return old
    old.pop("judge_revision", None)
    if name == REPORTS[1]:
        old["judge_revision"] = 0
    old["incidents"] = []
    old["batch_plan"]["categories"]["total_updates"] = {"state": "matched", "compared": 9}
    return old


@pytest.mark.parametrize("stale", [(*REPORTS, OBJECT), (OBJECT,), REPORTS[1:]], ids=["all", "object", "one report"])
def test_what_a_judge_of_another_revision_left_is_made_again_once_from_the_same_rows(tmp_path, monkeypatch, stale):
    """No row came since, every reader takes the reports as current and the object covers them, so only the marks tell.
    The object alone is stale after a start that was stopped once it had made the reports again."""
    store = Store(tmp_path, monkeypatch, [*_resumed(0), *_resumed(1)])
    assert store.restart() == ([*REPORTS, OBJECT], store.parts)
    right = {name: store.read(name) for name in (*REPORTS, OBJECT)}
    for name in REPORTS:
        assert [(i["planned"], i["observed"]) for i in right[name]["incidents"]
                if i.get("category") == "total_updates"] == [(9, 10)]
    weights = right[OBJECT]["replica"]["whole_norms"]["groups"][0]["weights"]
    assert (weights["step"], weights["params"]["w"]["whole"]) == (9, 10.0)

    for name in stale:
        store.write(name, _older(name, right[name]))
    assert [ev.read_server_report(store.file(name).parent)["state"] for name in REPORTS] == ["current", "current"]
    assert store.read(OBJECT)["replica"]["covers"] == {"0": [20, 9], "1": [21, 9]}

    # Each part is read once, also where one report alone is stale: the object is made from every rank's rows.
    assert store.restart() == (list(dict.fromkeys([*stale, OBJECT])), store.parts)
    assert {name: store.read(name) for name in right} == right
    assert store.restart() == ([], [])
    assert [right[name].get("judge_revision") for name in REPORTS] == [JUDGE_REVISION] * 2
    assert right[OBJECT]["replica"]["made_with"].get("judge_revision") == JUDGE_REVISION


def test_an_older_judges_match_over_two_attempts_becomes_what_build_evidence_says_of_the_rows(tmp_path, monkeypatch):
    """Two attempts made one update each where one was planned, and both say that none was complete before them. A judge
    that counted one update stored a match; the next start stores what `build_evidence` finds in the same rows."""
    plan = {"updates": 1}
    rows = [{"schema_version": 1, **row} for row in (
        *rank_rows(0, [note()], plan=plan, world=1),
        *rank_rows(0, [note()], plan=plan, world=1, launch="two", attempt=20, start=1, completed=0))]
    store = Store(tmp_path, monkeypatch, rows)
    store.restart()
    old = store.read(REPORTS[0])
    old.pop("judge_revision", None)
    old["incidents"] = []
    old["batch_plan"]["categories"]["total_updates"] = {"state": "matched", "compared": 1}
    old["batch_plan"]["updates"].update(attempted=1, recorded=1)
    store.write(REPORTS[0], old)

    store.restart()
    report = ev.read_server_report(store.file(REPORTS[0]).parent)["report"]
    evidence = tensorquill.build_evidence(rows)
    assert [report["incidents"], report["batch_plan"]] == json.loads(json.dumps(
        [evidence["incidents"], evidence["batch_plan"]]))


@pytest.mark.parametrize("gone, lower", [("judge_revision", True), ("judge_revision", False), ("batch", False)],
                         ids=["lower cap", "full cap", "no batch"])
def test_a_report_that_a_lower_cap_leaves_without_its_batch_is_made_again_once(tmp_path, monkeypatch, gone, lower):
    """An intake that just took the older report refuses the marked one until its batch is dropped, and the next start
    takes that report as it is. With room for it the batch stays, and a batch missing from a report that no cap trimmed
    is recovered from the rows."""
    record = dict(row(10, **BAD), run_id="r")
    del record["data"]
    store = Store(tmp_path, monkeypatch, [record])
    store.restart()
    right = store.read(REPORTS[0])
    old = copy.deepcopy(right)
    del (hit(old) if gone == "batch" else old)[gone]
    store.write(REPORTS[0], old)
    cap = len(jd.report_body(without_guidance(old) if lower else right))

    def refuse(name, body):
        return (413, "", "") if name != OBJECT and len(body) > cap else None

    assert store.restart(refuse=refuse) == ([REPORTS[0], OBJECT], store.parts)
    made = store.read(REPORTS[0])
    assert hit(made) == {key: value for key, value in hit(right).items() if key not in ("batch", "guidance") or not lower}
    assert made["judge_revision"] == (WITHOUT_BATCHES if lower else JUDGE_REVISION)
    assert lower or made == right
    assert ev.read_server_report(store.file(REPORTS[0]).parent)["state"] == "current"
    assert store.restart(refuse=refuse) == ([], [])


@pytest.mark.parametrize("raced", [False, True], ids=["unreadable", "raced"])
def test_a_report_before_the_one_held_starts_the_rank_over_only_where_no_part_is_waited_at(tmp_path, monkeypatch, raced):
    """An older judge's report covers three parts. With the second unreadable, the report of the first alone is refused:
    the one held stays, and only the second is tried again until it can be read. Where the third was not listed yet,
    the refusal is a race and the rank is judged again from its first part."""
    store = Store(tmp_path, monkeypatch, [dict(row(step, attempt=step + 1), run_id="r") for step in range(3)])
    store.restart()
    right = store.read(REPORTS[0])
    old = {key: value for key, value in right.items() if key != "judge_revision"}
    store.write(REPORTS[0], old)
    first, middle, last = sorted(store.run.glob("rank=0/attempt=*/part-*"))
    lost = last if raced else middle
    text = lost.read_text(encoding="utf-8")
    if raced:
        lost.unlink()
    else:
        lost.write_text("{", encoding="utf-8")
    tried, read = [], jd._read_records

    def reading(part):
        tried.append(part)
        return read(part)

    def refuse(name, body):
        if name != OBJECT:
            given, held = json.loads(body), store.read(name)
            if (given["attempt"], given["last_step"]) < (held["attempt"], held["last_step"]):
                return 409, "report_before_held", "the report stops before the one held"

    monkeypatch.setattr(jd, "_read_records", reading)
    store.restart(looks=1 if raced else 6, refuse=refuse)
    assert tried == ([first, middle] if raced else [first, *[middle] * 6])
    assert len([line for line in store.said if "cannot be read" in line]) == (0 if raced else 1)
    assert store.read(REPORTS[0]) == old

    lost.write_text(text, encoding="utf-8")
    tried.clear()
    store.judge.look()
    assert tried == ([first, middle, last] if raced else [middle, last])
    assert store.read(REPORTS[0]) == right
    assert store.restart(refuse=refuse) == ([], [])


@pytest.mark.parametrize("marker", [True, float(jd._JUDGE_REVISION), jd._WITHOUT_BATCHES, 0, jd._JUDGE_REVISION - 2],
                         ids=["boolean", "float", "trimmed but complete", "old", "the revision before"])
def test_only_the_current_integer_revision_covers_a_complete_report(tmp_path, monkeypatch, marker):
    store = Store(tmp_path, monkeypatch, [dict(row(10, **BAD), run_id="r")])
    store.restart()
    right = store.read(REPORTS[0])
    assert "batch" in hit(right)
    store.write(REPORTS[0], {**right, "judge_revision": marker})
    assert store.restart() == ([REPORTS[0], OBJECT], store.parts)
    assert store.read(REPORTS[0]) == right
    assert store.restart() == ([], [])


def test_a_cross_rank_revision_is_an_integer_even_when_a_float_is_close(tmp_path, monkeypatch):
    store = Store(tmp_path, monkeypatch, [*_resumed(0), *_resumed(1)])
    store.restart()
    old = store.read(OBJECT)
    old["replica"]["made_with"]["judge_revision"] = float(jd._JUDGE_REVISION)
    store.write(OBJECT, old)
    assert store.restart() == ([OBJECT], store.parts)
    assert type(store.read(OBJECT)["replica"]["made_with"]["judge_revision"]) is int
    assert store.restart() == ([], [])
