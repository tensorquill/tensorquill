"""The batch plan across ranks: the same answer from the judge's object, fed a part at a time in any order or the whole
rank at once, and from the reader of local files; and nothing concluded about an update that lacks a rank."""
import json
import os
import random
import subprocess
import sys

import pytest

import tensorquill as tq
from tensorquill import _batch_plan as bp
from tensorquill import evidence_batch as eb
from tensorquill import evidence_batch_ranks as ebr
from tensorquill import evidence_rank, judge
from tensorquill.evidence_all_ranks import combine_rank_evidence

KIND = eb.KIND
JOB = {"microbatches": 1, "rows": 16, "scope": "job"}
A, B = "loader:1", "loader:2"


def note(rows=8, key=A, n=1, end=False, examples=None):
    return {"pass": key, "n": n, "rows": rows, "examples": examples, "indices": None, **({"end": True} if end else {})}


def rank_rows(rank, *updates, plan=JOB, world=2, launch="one", launch_at=0, attempt=None, start=0, completed=None):
    """One attempt of one rank: an update is its groups, or `(groups, passes that ended since)`."""
    kept = bp.checked_plan(plan)
    made = []
    for at, update in enumerate(updates):
        groups, ended = update if isinstance(update, tuple) else (update, [])
        units = {"plan": bp.digest(kept), "groups": groups, **({"ended": ended} if ended else {}),
                 **({"launch": launch} if at == launch_at and launch else {})}
        made.append({"step": start + at, "rank": rank, "attempt": 10 + rank if attempt is None else attempt, "run_id": "r",
                     "ts": 100.0 + at, "microbatches": sum(g["n"] for g in groups), "batch_units": units,
                     **({"batch_plan": {"v": 1, "digest": bp.digest(kept), "plan": kept, "world_size": world,
                                        "completed": start if completed is None else completed}} if at == 0 else {})})
    return made


def closed(rows):
    return {"state": "closed", "outcome": "closed", "attempt": rows[-1]["attempt"], "last_step": rows[-1]["step"]}


def of_rank(rows):
    held = {}
    for row in rows:
        held.setdefault(row["rank"], []).append(row)
    return held


def view(rows, ended=(), ranks=()):
    """The reader over every rank's local records, the ranks in `ended` with the end marker of a clean close."""
    held = {**{rank: [] for rank in ranks}, **of_rank(rows)}
    evidence = {}
    for rank, own in held.items():
        end = closed(own) if rank in ended else None
        rule = evidence_rank.RankJudge(rank=rank)
        rule.feed_all(lambda own=own: [own])
        evidence[rank] = {**rule._evidence(end), **({"run_end": end} if end else {})}
    return combine_rank_evidence(evidence, replica_records=rows)


def judged(rows, ended=(), *, whole=False, order=None):
    """The judge's object: each rank's records a part at a time in `order` (row numbers), or read whole."""
    if whole:
        crosses = {rank: judge.RankCross.whole(rank, [(str(i), [row]) for i, row in enumerate(own)])
                   for rank, own in of_rank(rows).items()}
        replica = judge.RunReplica(.1)
        replica.look_at({}, ended)
        return judge._object(crosses, replica, .1)["replica"].get("batch_plan")
    crosses, replica = {}, judge.RunReplica(.1)
    made = None
    for i in order or range(len(rows)):
        rank = rows[i]["rank"]
        crosses.setdefault(rank, judge.RankCross(rank)).feed([rows[i]], str(i))
        made = judge._object(crosses, replica, .1)
    replica.look_at({}, ended)
    made = judge._object(crosses, replica, .1)
    assert judge._object(crosses, replica, .1) == made
    return made["replica"].get("batch_plan")


def everywhere(rows, ended=()):
    """The result, the same from every path that makes it."""
    result = judged(rows, ended, whole=True)
    local = view(rows, ended)
    folded = {key: local["batch_plan"][key] for key in ("scope", "launches", "categories")}
    assert folded == {key: result[key] for key in folded}
    mine = [i for i in local["run_incidents"] if i["kind"] == KIND]
    assert [{k: v for k, v in i.items() if k not in ("sentence", "proven")} for i in result["incidents"]] == mine
    assert result["not_checked"] == [g for g in local.get("not_checked", ()) if g["kinds"] == [KIND]]
    if len({r["attempt"] for r in rows}) == len(of_rank(rows)):
        numbers = of_rank([{**r, "i": i} for i, r in enumerate(rows)])
        for seed in range(6):
            left = {rank: [r["i"] for r in own] for rank, own in numbers.items()}
            order = []
            while any(left.values()):
                order.append(left[random.Random(f"{seed}{len(order)}").choice([k for k, v in left.items() if v])].pop(0))
            assert judged(rows, ended, order=order) == result, order
    return result


def states(result):
    return {name: entry["state"] for name, entry in result["categories"].items()}


def gaps(result):
    return [(g["category"], g["check"], g.get("ranks")) for g in result["not_checked"]]


def hit(result):
    [found] = result["incidents"]
    return found


# --- a job's plan ----------------------------------------------------------------------------------


def test_the_ranks_updates_add_up_to_the_job_s_plan():
    rows = [*rank_rows(0, [note(9)], [note(8)]), *rank_rows(1, [note(7)], [note(8)], launch_at=1)]
    found = everywhere(rows)
    assert states(found) == {"units": "matched", "plan_inconsistent": "matched"} and found["check"]["value"] == "checked"
    [launch] = found["launches"]
    assert launch["sums"] == {"microbatches": 4, "rows": 32, "examples": None} and launch["steps"] == [0, 1]
    check = view(rows, (0, 1))["kind_checks"][KIND]
    assert (check["value"], check["enough_history"], check["categories"]["units"]) == ("checked", True, "matched")
    assert "pending" not in check


@pytest.mark.parametrize("second,observed", [(9, 17), (7, 15)], ids=["over", "under"])
def test_a_sum_that_differs_is_one_incident_of_the_run(second, observed):
    rows = [*rank_rows(0, [note(8)], [note(8)], [note(8)]), *rank_rows(1, [note(8)], [note(second)], [note(8)])]
    found = hit(everywhere(rows))
    assert (found["category"], found["step"], found["planned"], found["observed"]) == ("units", 1, 16, observed)
    assert found["by_rank"] == {"0": 8, "1": second} and found["ranks"] == [0, 1] and found["affected_updates"] == 1
    whole = view(rows, (0, 1))
    assert whole["run_state"]["state"] == "unhealthy" and not whole["incident_groups"]
    assert whole["kind_checks"][KIND]["categories"]["units"] == "mismatch"


def test_uneven_tails_are_legitimate_where_a_pass_ended_and_unresolved_until_then():
    first, tail = [note(8)], [note(2)]
    both = [*rank_rows(0, first, [note(8, end=True)]), *rank_rows(1, first, tail)]
    assert states(everywhere(both))["units"] == "matched"
    late = [*rank_rows(0, first, [note(8)], ([note(8, B)], [A])), *rank_rows(1, first, tail, [note(8, B)])]
    assert states(everywhere(late))["units"] == "matched"
    open_ = [*rank_rows(0, first, [note(8)]), *rank_rows(1, first, tail)]
    assert states(everywhere(open_))["units"] == "pending"
    assert gaps(everywhere(open_, (0,))) == []
    assert gaps(everywhere(open_, (0, 1))) == [("units", eb.PASS_UNKNOWN, None)]


def test_an_update_without_known_rows_is_not_summed():
    rows = [*rank_rows(0, [note(8)]), *rank_rows(1, [note(None)])]
    assert gaps(everywhere(rows)) == [("units", eb.UNITS_UNKNOWN, None)]


def test_a_dropped_group_is_not_part_of_the_job_s_update():
    plan = {**JOB, "microbatches": 1, "tail": "drop"}
    rows = [*rank_rows(0, [note(3), note(8, B)], plan=plan), *rank_rows(1, [note(8)], plan=plan)]
    assert states(everywhere(rows))["units"] == "matched"


# --- ranks that are not all there ------------------------------------------------------------------


def test_a_late_peer_is_waited_for_and_then_compared():
    ahead, behind = rank_rows(0, *[[note(8)]] * 3), rank_rows(1, *[[note(8)]] * 3)
    partial = everywhere([*ahead, *behind[:1]])
    assert states(partial)["units"] == "pending" and partial["launches"][0]["updates_compared"] == 1
    assert partial["check"]["value"] == "checked" and not partial["not_checked"]
    whole = view([*ahead, *behind[:1]])["kind_checks"][KIND]
    assert whole["value"] == "checked" and whole["enough_history"] is False and whole["pending"] == ["units"]
    assert states(everywhere([*ahead, *behind]))["units"] == "matched"


def test_a_rank_that_never_came_is_missing_once_nothing_more_can_come():
    alone = rank_rows(0, [note(8)], [note(8)])
    assert states(everywhere(alone)) == {"units": "pending", "plan_inconsistent": "pending"}
    found = everywhere(alone, (0,))
    assert gaps(found) == [("units", eb.RANKS_MISSING, [1]), ("plan_inconsistent", eb.RANKS_MISSING, [1])]
    whole = view(alone, (0,))
    assert whole["kind_checks"][KIND]["value"] == "unavailable"
    assert eb.RANKS_MISSING in [c for r in whole["run_state"]["reasons"] for c in r.get("checks", ())], whole["run_state"]


def test_a_peer_that_ended_or_passed_the_step_cannot_give_it_any_more():
    ahead = rank_rows(0, *[[note(8)]] * 3)
    assert gaps(everywhere([*ahead, *rank_rows(1, [note(8)])], (1,))) == [("units", eb.RANKS_MISSING, [1])]
    holed = [r for r in rank_rows(1, *[[note(8)]] * 3) if r["step"] != 1]
    found = everywhere([*ahead, *holed])
    assert gaps(found) == [("units", eb.RANKS_MISSING, [1])] and found["not_checked"][0]["step"] == 1


def test_an_unknown_rank_s_records_are_not_counted():
    rows = [*rank_rows(0, [note(8)]), *rank_rows(1, [note(8)])]
    evidence = {rank: tq.build_evidence(own) for rank, own in of_rank(rows).items()}
    whole = combine_rank_evidence({0: evidence[0]}, replica_records=rows, unknown_ranks={1: "stopped"})
    assert whole["batch_plan"]["categories"]["units"]["state"] == "pending"
    assert whole["kind_checks"][KIND]["enough_history"] is False


def test_an_unknown_launch_is_waited_for_and_then_missing():
    rows = [*rank_rows(0, [note(8)]), *rank_rows(1, [note(8)], launch=None)]
    assert states(everywhere(rows))["units"] == "pending"
    assert ("units", eb.RANKS_MISSING, [1]) in gaps(everywhere(rows, (0, 1)))


# --- launches, attempts and world sizes ------------------------------------------------------------


def test_launches_and_attempts_are_never_added_together():
    rows = [*rank_rows(0, [note(8)], launch="one"), *rank_rows(1, [note(8)], launch="two")]
    found = everywhere(rows, (0, 1))
    assert [entry["updates_compared"] for entry in found["launches"]] == [0, 0]
    assert states(found)["units"] == "unavailable" and not found["incidents"]


def test_a_world_that_shrank_across_attempts_is_compared_in_each_launch():
    """Three ranks train steps 0 to 3, and two resume from step 2 with twice the rows each. Rank 2 never comes back: its
    steps 2 and 3 were rolled back by the others and are not missing anything."""
    plan = {"microbatches": 1, "rows": 12, "scope": "job"}
    rows = [row for rank in range(3) for row in rank_rows(rank, *[[note(4)]] * 4, plan=plan, world=3, launch="one")]
    rows += [row for rank in range(2) for row in rank_rows(rank, *[[note(6)]] * 3, plan=plan, world=2, launch="two",
                                                          attempt=20 + rank, start=2)]
    found = everywhere(rows, (0, 1, 2))
    assert states(found) == {"units": "matched", "plan_inconsistent": "matched"}, found["not_checked"]
    assert [(e["world_size"], e["updates_compared"], e["steps"]) for e in found["launches"]] == [(3, 2, [0, 1]), (2, 3, [2, 4])]


def test_ranks_that_name_different_world_sizes_or_scopes_conclude_nothing():
    sizes = everywhere([*rank_rows(0, [note(8)]), *rank_rows(1, [note(9)], world=3)])
    assert not sizes["incidents"] and states(sizes)["units"] == "unavailable"
    scopes = everywhere([*rank_rows(0, [note(8)]), *rank_rows(1, [note(9)], plan={**JOB, "scope": "rank"})])
    assert states(scopes) == {"units": "unavailable", "plan_inconsistent": "mismatch"} and scopes["scope"] == "mixed"
    assert hit(scopes)["keys"] == ["scope"]


# --- plans -----------------------------------------------------------------------------------------


def test_ranks_with_different_plans_are_one_incident_that_names_them():
    plans = [{"microbatches": 1, "rows": 8}, {"microbatches": 1, "rows": 9}, {"microbatches": 1, "rows": 8}]
    rows = [row for rank, plan in enumerate(plans) for row in rank_rows(rank, [note(plan["rows"])], plan=plan, world=3)]
    found = hit(everywhere(rows))
    assert found["category"] == "plan_inconsistent" and found["keys"] == ["rows"]
    assert [entry["ranks"] for entry in found["plans"]] == [[0, 2], [1]]


def test_a_rank_s_own_plan_gives_sums_and_no_second_incident():
    plan = {"microbatches": 1, "rows": 8}
    rows = [*rank_rows(0, [note(8)], [note(8)], plan=plan), *rank_rows(1, [note(8)], [note(9)], plan=plan)]
    found = everywhere(rows)
    assert not found["incidents"] and states(found) == {"units": "not_declared", "plan_inconsistent": "matched"}
    [launch] = found["launches"]
    assert launch["sums"]["rows"] == 33 and launch["planned_per_update"] == {"rows": 16}
    [group] = view(rows)["incident_groups"]
    assert group["ranks"] == [1]


def test_a_run_without_a_plan_or_of_one_rank_has_no_block():
    bare = [{"step": 0, "rank": rank, "attempt": 1, "run_id": "r", "ts": 1.0, "loss": 1.0} for rank in (0, 1)]
    assert "batch_plan" not in view(bare) and judged(bare) is None
    alone = rank_rows(0, [note(8)], plan={"microbatches": 1, "rows": 8}, world=1)
    assert judged(alone) is None and "batch_plan" not in view(alone)


def test_a_stored_result_that_does_not_fit_is_not_taken():
    rows = [*rank_rows(0, [note(8)]), *rank_rows(1, [note(9)])]
    crosses = {rank: judge.RankCross(rank) for rank in (0, 1)}
    for rank, own in of_rank(rows).items():
        crosses[rank].feed(own)
    made = judge.cross_rank_object(crosses, .1)["replica"]
    good = made["batch_plan"]
    assert ebr.stored(good)["incidents"][0].get("sentence") is None
    for wrong in ({"v": 2}, {"categories": {}}, {"check": {"value": "unavailable"}}, {"incidents": []}, {"launches": None},
                  {"not_checked": [{"check": "other", "category": "units"}]}):
        assert ebr.stored({**good, **wrong}) is None, wrong
    reports = {rank: dict(tq.build_evidence(own), detection={
        "state": "current", "report_attempt": own[-1]["attempt"], "report_last_step": own[-1]["step"]})
        for rank, own in of_rank(rows).items()}
    replica = {**made, "covers": {"0": [10, 0], "1": [11, 0]}, "made_with": {"batch_plan": 1}}
    whole = combine_rank_evidence(reports, status={"replica": replica})
    assert whole["kind_checks"][KIND]["categories"]["units"] == "mismatch" and "batch_plan" not in whole["replica"]
    for stale in ({"made_with": {}}, {"covers": {"0": [10, 0]}}, {"remake_pending": True}, {"waiting": {"1": "part"}}):
        old = combine_rank_evidence(reports, status={"replica": {**replica, **stale}})
        assert "batch_plan" not in old and old["kind_checks"][KIND]["pending"] == ["units"], stale


# --- two processes ---------------------------------------------------------------------------------


def _worker(folder, tail_rows):
    """One of two Gloo ranks in DistributedDataParallel: five microbatches of 4 rows, two an update, the last of them
    `tail_rows` long, over a loader read to its end."""
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, TensorDataset

    dist.init_process_group("gloo")
    rank = dist.get_rank()
    model = torch.nn.Linear(2, 1)
    session = tq.init(model, run_id="gloo", sink=tq.JsonlSink(f"{folder}/gloo.rank{rank}.jsonl"), auto_step=False, quiet=True,
                      batch_plan={"microbatches": 2, "rows": 16, "tail": "flush", "scope": "job"})
    wrapped = torch.nn.parallel.DistributedDataParallel(model)
    own = range(20 * rank, 20 * rank + 16 + tail_rows)
    loader = session.watch_loader(DataLoader(TensorDataset(torch.randn(40, 2)), batch_size=4, sampler=own))
    held = 0
    for (batch,) in loader:
        wrapped(batch).sum().backward()
        held += 1
        if held == 2:
            session.step()
            held = 0
    if held:
        session.step()
    dist.barrier()
    session.close()
    dist.destroy_process_group()


def test_two_gloo_ranks_with_uneven_tails(tmp_path):
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ranks = [subprocess.Popen(
        [sys.executable, __file__, str(tmp_path), str(tail)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**os.environ, "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1",
             "MASTER_PORT": str(port)}) for rank, tail in enumerate((4, 2))]
    said = [process.communicate(timeout=120)[0] for process in ranks]
    assert [process.returncode for process in ranks] == [0, 0], "\n".join(said)
    files = {rank: tmp_path / f"gloo.rank{rank}.jsonl" for rank in (0, 1)}
    rows = [json.loads(line) for path in files.values() for line in path.read_text().splitlines()]
    rows = [row for row in rows if "step" in row and row.get("seq") is None]
    whole = combine_rank_evidence({rank: tq.build_evidence(path) for rank, path in files.items()}, replica_records=rows)
    assert states(whole["batch_plan"]) == {"units": "matched", "plan_inconsistent": "matched"}, whole["batch_plan"]
    [launch] = whole["batch_plan"]["launches"]
    assert launch["sums"]["rows"] == 38 and launch["updates_compared"] == 3
    assert states(judged(rows, (0, 1), whole=True)) == states(whole["batch_plan"])
    check = whole["kind_checks"][KIND]
    assert check["value"] == "checked" and check["enough_history"] is True


@pytest.mark.parametrize("rows", [8, 4])
def test_ranks_that_read_the_same_batch_are_never_added_up(rows):
    """Two tensor parallel groups of two ranks: 16 rows are planned, and the four ranks' counts add up to 32, or to 16
    where every group trained on half of what it should."""
    held = {rank: rank_rows(rank, [note(rows)], [note(rows, end=True)], world=4) for rank in range(4)}
    for rank, own in held.items():
        for row in own:
            row["data"] = {"batch_hash": f"v2:{row['step']}-{rank // 2}"}
    rows_of_all = [row for own in held.values() for row in own]
    whole = view(rows_of_all, range(4))
    listed = [g for g in whole["not_checked"] if KIND in g.get("kinds", ())]
    for found in (judged(rows_of_all, range(4)), judged(rows_of_all, range(4), whole=True),
                  {**whole["batch_plan"], "not_checked": listed}):
        assert found["categories"]["units"]["state"] == "unavailable" and not found.get("incidents")
        (gap,) = [g for g in found["not_checked"] if g["category"] == "units"]
        assert (gap["check"], gap["ranks"], gap["records"]) == ("batch_units_unknown", [0, 1, 2, 3], 2)
        assert "read the same batch" in gap["reason"] and found["launches"][-1]["sums"]["rows"] is None
    assert not [i for i in whole["run_incidents"] if i["kind"] == KIND]


if __name__ == "__main__":
    _worker(sys.argv[1], int(sys.argv[2]))
