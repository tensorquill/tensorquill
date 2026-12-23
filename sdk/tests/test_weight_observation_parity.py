"""Weight checks that could not be made, from a plain training loop to the readers of its records.

A refused weight ends its own stall streak, is not one that moved and gives the next check nothing to measure a jump
from, whether or not the reasons it was refused for can be read back. The newest weight check of a sharded model stays
the newest while later steps record gradients alone and when an older one, or a row of an attempt replaced since, comes
late. A refused one stays listed until a check every rank made. A weight on `meta` is not a refused one, and why a
weight was refused is no series when two runs are compared. The stall rows are recorded by a plain PyTorch loop through
the public calls; the rows of four weight checks, of two ranks and of two runs are built. Needs no framework, process
group, pyarrow or server binary.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill import evidence_weights, evidence_whole, mcp_server
from tensorquill import judge as jd
from tensorquill.divergence import divergence_summary, first_divergence

from test_columns_not_read import unreadable
from test_rank_judge import _hold_the_prefix_rule
from test_ranks_on_separate_nodes import _dated, _folder
from test_weight_norm_refusal import REASON, _fault
from test_whole_norms import LATER, held, two_ranks


def _train(blocked, refused, moved=(), bias=True, meta=False):
    """The records of a loop that reads every gradient and checks the weights on every second step, from step 1.
    The weights stay as they are, except that `moved` double at step 11; `refused` names, by step, those that cannot
    be reduced there. With `meta` the model has one more weight, `later`, which holds no values and gets no gradient."""
    model, sink = nn.Linear(2, 1, bias=bias), tq.MemorySink()
    if meta:
        model.later = nn.Parameter(torch.ones(2, device="meta"))
    weights = dict(model.named_parameters())
    with tq.init(model, sink=sink, auto_step=False, layers=(), grads=1, weights=2) as session:
        for step in range(18):
            if step == 11:
                with torch.no_grad():
                    for name in moved:
                        weights[name].mul_(2)
            model.zero_grad()
            model(torch.ones(1, 2)).sum().backward()
            blocked.update(weights[name].data_ptr() for name in refused.get(step, ()))
            session.step()
            blocked.clear()
    return sink.records


def _stalled(records):
    hit, = [hit for hit in tq.build_evidence(records)["incidents"] if hit["kind"] == "stalled_weights"]
    return hit


def _given(records, places, reasons):
    """`records` as they were written or, with their `reasons` lost, as a store gives them back that cannot read
    `extra_json`, where a refusal's reasons travel, on the rows at `places`. The norms have a column of their own."""
    return records if reasons == "kept" else unreadable(records, places, "extra_json")


def test_a_refused_only_weight_breaks_its_stall_streak(monkeypatch):
    records = _train(_fault(monkeypatch), {7: ["weight"]}, bias=False)
    same = ["weight"]
    assert [row.get("weights_unchanged") for row in records[1::2]] == [None] + [same] * 2 + [None] * 2 + [same] * 4
    refusals = {row["step"]: row["weights_not_read"] for row in records if "weights_not_read" in row}
    assert refusals == {7: {"weight": REASON}}
    # Rows written before the field say only that nothing was compared, and a streak holds across them as it did.
    older = [{key: value for key, value in row.items() if key != "weights_not_read"} for row in records]
    assert _stalled(older)["step"] == 11
    for value in (None, "weight", ["weight"], 7):  # not a map of name to reason: read as rows without the field
        assert _stalled([{**row, "weights_not_read": value} for row in older])["step"] == 11
    # Two unchanged pairs, the refusal, the recovery's baseline and one more pair are not three pairs in a row.
    assert tq.detect_stalled_weights(records[:12]) is None
    hit = _stalled(records)
    assert (hit["step"], hit["consecutive"], hit["onsets"][0]["trained_before"]) == (15, 3, 0)
    _hold_the_prefix_rule("a refused only weight", records, sizes=(1, 2, "all"))


def test_a_refusal_whose_reasons_are_lost_breaks_its_stall_streak(monkeypatch, tmp_path):
    from test_judge_report import _j5

    records = _train(_fault(monkeypatch), {7: ["weight"]}, bias=False)
    lost = _given(records, {7}, "lost")
    assert lost[7]["weight_norms"] == {} and not {"weights_not_read", "weights_unchanged"} & set(lost[7])
    # The missing norm says what the reason did: the stall is the one found with the reasons there.
    assert tq.detect_stalled_weights(lost[:12]) is None
    hit = _stalled(lost)
    assert (hit["step"], hit["consecutive"], hit["onsets"][0]["trained_before"]) == (15, 3, 0)
    # A judge given the rows as they come, one that reads them all again and its report read back say the same.
    _hold_the_prefix_rule("a refusal whose reasons are lost", lost, sizes=(1, 2, "all"))
    again = ev.RankJudge()
    assert again.feed_all(lambda: [lost[:8], lost[8:]]) == "ok" and again.evidence() == tq.build_evidence(lost)
    assert _j5(tmp_path, lost) == []
    # The column stays a check that was not made, and no weight check is counted in place of the refused one.
    judged = tq.build_evidence(lost[:12])
    gap, = [entry for entry in judged["not_checked"] if entry["check"] == "columns_not_read"]
    assert (gap["column"], gap["records"], gap["first_step"]) == ("extra_json", 1, 7)
    check = judged["kind_checks"]["stalled_weights"]
    assert (check["value"], check["check"], check["records"]) == ("unavailable", "columns_not_read", 3)
    assert judged["run_state"]["state"] == "degraded"


def test_only_a_weight_check_that_lost_its_reasons_is_read_as_refused(monkeypatch):
    """A streak holds across a row with neither the field nor the reader's mark, a mark of another column or one
    written by hand, and a step that checked no weight. A check that read every weight still counts."""
    blocked = _fault(monkeypatch)
    records = _train(blocked, {7: ["weight"]}, bias=False)
    older = [{key: value for key, value in row.items() if key != "weights_not_read"} for row in records]
    by_hand = [{**row, "columns_not_read": {"extra_json": "said by hand"}} for row in older]
    for rows in (older, by_hand, unreadable(older, {7}, "probe_json"), unreadable(older, {8}, "extra_json")):
        assert _stalled(rows)["step"] == 11
    whole = _train(blocked, {}, bias=False)
    assert _stalled(unreadable(whole, {5}, "extra_json"))["step"] == _stalled(whole)["step"] == 7


@pytest.mark.parametrize("reasons", ["kept", "lost"])
@pytest.mark.parametrize("refused, moved, onsets", [
    ({7: ["weight"]}, [], {"bias": (7, 0), "weight": (15, 0)}),
    ({7: ["weight"]}, ["weight"], {"bias": (7, 0), "weight": (17, 1)}),
    ({7: ["bias", "weight"]}, [], {"bias": (15, 0), "weight": (15, 0)}),
    ({7: ["bias", "weight"]}, ["weight"], {"bias": (15, 0), "weight": (17, 1)}),
    ({7: ["bias", "weight"], 9: ["weight"]}, [], {"bias": (15, 0), "weight": (17, 0)}),
    ({1: ["weight"]}, [], {"bias": (7, 0), "weight": (9, 0)}),
], ids=["partial", "partial then moved", "total", "total then moved", "total then partial", "first check"])
def test_a_refused_weight_is_not_one_that_moved(monkeypatch, refused, moved, onsets, reasons):
    """Each weight's onset and how many at that onset had been seen changing: neither the refused check nor the
    recovery's baseline shows a change, and a change after them still counts. The other weight keeps its own onset,
    and the refusal stays a check that was not made."""
    records = _given(_train(_fault(monkeypatch), refused, moved), refused, reasons)
    found = _stalled(records)["onsets"]
    assert {name: (onset["step"], onset["trained_before"]) for onset in found for name in onset["parameters"]} == onsets
    assert tq.build_evidence(records)["kind_checks"]["stalled_weights"]["value"] == "unavailable"
    _hold_the_prefix_rule("a refused weight", records, sizes=(1, "all"))


@pytest.mark.parametrize("names, reasons, onsets", [
    ([], "kept", {"bias": (7, 0), "weight": (7, 0)}),
    (["weight"], "kept", {"bias": (7, 0), "weight": (15, 0)}),
    (["weight"], "lost", {"bias": (7, 0), "weight": (15, 0)}),
    (["bias", "weight"], "kept", {"bias": (15, 0), "weight": (15, 0)}),
    (["bias", "weight"], "lost", {"bias": (15, 0), "weight": (15, 0)}),
], ids=["none", "partial", "partial lost", "total", "total lost"])
def test_a_weight_on_meta_is_not_a_refused_one(monkeypatch, names, reasons, onsets):
    """A weight on `meta` holds no values, so every check has NaN for it. It is never named as refused, and the others
    are judged as they are without it. Where they are all refused its NaN is the check's one norm and says nothing of
    them."""
    records = _train(_fault(monkeypatch), {7: names}, meta=True)
    for row in records[1::2]:
        refused = names if row["step"] == 7 else []
        assert row.get("weights_not_read", {}) == dict.fromkeys(refused, REASON)
        assert row["weight_norms"].keys() == {"bias", "weight", "later"} - set(refused)
        assert [name for name, norm in row["weight_norms"].items() if math.isnan(norm)] == ["later"]
        assert "later" not in row.get("weights_unchanged", [])
    rows = _given(records, {7}, reasons)
    found = _stalled(rows)["onsets"]
    assert {name: (onset["step"], onset["trained_before"]) for onset in found for name in onset["parameters"]} == onsets
    jumps = ev.weight_jumps(rows)
    assert (jumps["parameters"], [jump["ratio"] for jump in jumps["largest"]]) == (2, [1.0, 1.0])
    check = tq.build_evidence(rows)["kind_checks"]["stalled_weights"]
    assert check["value"] == ("unavailable" if names else "checked")
    _hold_the_prefix_rule("a weight on meta", rows, sizes=(1, "all"))


def _weighed(*norms, **third):
    """Weight checks at steps 1, 3, 5 and 7 that read `norms`, with the fields `third` on the row of step 3."""
    rows = [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "grad_norm": 1.0,
             "weight_norms": read} for step, read in zip((1, 3, 5, 7), norms)]
    rows[1].update(third)
    return rows


W_JUMP = {"name": "w", "ratio": 3.0, "step": 7, "previous_step": 5, "before": 8.0, "after": 24.0}
B_JUMP = {"name": "b", "ratio": 2.0, "step": 3, "previous_step": 1, "before": 1.0, "after": 2.0}


@pytest.mark.parametrize("reasons", ["kept", "lost"])
@pytest.mark.parametrize("norms, early, jumps", [
    ([{"w": 1.0}, {}, {"w": 8.0}, {"w": 24.0}], None, {"checks": 3, "parameters": 1, "largest": [W_JUMP]}),
    ([{"b": 1.0, "w": 1.0}, {"b": 2.0}, {"b": 2.0, "w": 8.0}, {"b": 2.0, "w": 24.0}],
     {"checks": 3, "parameters": 1, "largest": [B_JUMP]}, {"checks": 4, "parameters": 2, "largest": [W_JUMP, B_JUMP]}),
], ids=["total", "partial"])
def test_no_weight_jump_is_measured_across_a_refusal(tmp_path, norms, early, jumps, reasons):
    """`w` is refused at step 3: at step 5 it has nothing to be compared with, at step 7 it has. A check that read no
    norm is not counted, `b` keeps its jump, and the change since the first check is still measured from there."""
    from test_judge_report import _j5

    rows = _given(_weighed(*norms, weights_not_read={"w": REASON}), {1}, reasons)
    assert ev.weight_jumps(rows[:3]) == early
    assert ev.weight_jumps(rows) == tq.build_evidence(rows)["weight_jumps"] == jumps
    trends = ev.weight_norm_trends(rows)
    assert (trends["baseline_step"], trends["latest_step"]) == (1, 7)
    _hold_the_prefix_rule("a weight jump after a refusal", rows, sizes=(1, 2, "all"))
    assert _j5(tmp_path, rows) == []


@pytest.mark.parametrize("reasons", ["kept", "lost"])
def test_a_weight_that_changed_at_its_refused_check_has_no_jump(monkeypatch, reasons):
    """A plain loop doubles its only weight at step 11, where the check is refused: no two checks in a row read the
    weight on both sides of the change."""
    records = _given(_train(_fault(monkeypatch), {11: ["weight"]}, ["weight"], bias=False), {11}, reasons)
    block = ev.weight_jumps(records)
    assert (block["checks"], [jump["ratio"] for jump in block["largest"]]) == (8, [1.0])


@pytest.mark.parametrize("reasons", ["kept", "lost"])
def test_a_refusal_at_the_end_hides_no_weight_measurement(reasons):
    read = _weighed({"w": 1.0}, {"w": 2.0}, {"w": 8.0}, {"w": 24.0})
    refusal = {**read[3], "step": 9, "weight_norms": {}, "weights_not_read": {"w": REASON}}
    rows = _given([*read, refusal], {4}, reasons)
    assert ev.weight_jumps(rows) == ev.weight_jumps(read)
    assert ev.weight_norm_trends(rows) == ev.weight_norm_trends(read)
    assert ev.weight_norm_trends(read)["latest_step"] == 7


def test_weight_jumps_without_a_refusal_are_measured_as_before():
    """An empty map alone, as in rows written before the field, does not say that a weight was refused, nor does a
    field that is no map of name to reason, a mark of another column or one written by hand, or a step that checked no
    weight: the checks on both sides are compared."""
    norms = {"w": 1.0}, {}, {"w": 8.0}, {"w": 24.0}
    older = _weighed(*norms)
    no_check = [{key: value for key, value in row.items() if key != "weight_norms" or value} for row in older]
    others = [_weighed(*norms, weights_not_read=value) for value in (None, "w", ["w"], 7)]
    by_hand = _weighed(*norms, columns_not_read={"extra_json": "said by hand"})
    marked = unreadable(older, {1}, "probe_json"), unreadable(no_check, {1}, "extra_json")
    jump = {"name": "w", "ratio": 8.0, "step": 5, "previous_step": 1, "before": 1.0, "after": 8.0}
    for rows in (older, *others, by_hand, *marked):
        assert ev.weight_jumps(rows) == tq.build_evidence(rows)["weight_jumps"] == {
            "checks": 3, "parameters": 1, "largest": [jump]}


def test_the_refusal_entry_is_found_through_the_evidence_module():
    """`tensorquill.evidence` gives the names of the modules split from it, `grads_not_read_entry` among them."""
    assert ev.weights_not_read_entry is evidence_weights.weights_not_read_entry


@pytest.mark.parametrize("in_a, in_b, differs", [
    ([], [], None),
    ([3], [3], None),
    ([3], [], {"weights_not_read": {"a": {"w": REASON}, "b": None}}),
    ([], [3], {"weights_not_read": {"a": None, "b": {"w": REASON}}}),
], ids=["neither", "both", "first", "second"])
def test_a_refusal_is_provenance_when_two_runs_are_compared(in_a, in_b, differs):
    """Why a weight was not read says how a run was observed, as `layers_not_read` does. It is no series and no key left
    out of the comparison, the answer says where the runs differ in it, and the norms both runs have are compared."""
    def run(run_id, refused):
        rows = [{"schema_version": 1, "run_id": run_id, "rank": 0, "step": step, "grad_norm": 0.5,
                 "scalars": {"loss": 1.0 / (step + 1)}, "weight_norms": {"b": 1.0, "w": 2.0}} for step in range(40)]
        for step in refused:
            del rows[step]["weight_norms"]["w"]
            rows[step]["weights_not_read"] = {"w": REASON}
        return rows

    result = first_divergence(run("a", in_a), run("b", in_b))
    assert result["answer"] == "no_divergence" and result["left_out"]["not_compared"] == []
    assert set(result["series"]) == {"grad_norm", "scalars/loss", "weight_norms/b", "weight_norms/w"}
    assert result["series"]["weight_norms/w"]["status"] == "agrees"
    assert result.get("provenance_differs") == differs
    assert ("weights_not_read" in divergence_summary(result)) == (differs is not None)


def _refused(names, later=(), steps=7):
    """`steps` steps of two ranks that each hold a slice of `v` and of `w`: gradients at every step, weight checks at
    steps 1, 3 and `later`, and `names` refused by rank 1 at step 3. At step n the whole weights are v 5n and w 10n."""
    slices = {0: {"b": 1.0, "v": 3.0, "w": 6.0}, 1: {"b": 1.0, "v": 4.0, "w": 8.0}}
    weights = {step: {rank: {name: step * norm for name, norm in own.items()} for rank, own in slices.items()}
               for step in (1, 3, *later)}
    for name in names:
        del weights[3][1][name]
    grads = {rank: {"b": 2.0, "v": 3.0 + rank, "w": 3.0 + rank} for rank in (0, 1)}
    ranks = two_ranks(range(steps), grads, weights, extra={(1, 3): {"weights_not_read": dict.fromkeys(names, REASON)}})
    for rows in ranks.values():
        params = rows[0]["slices"]["params"]
        params["v"] = params["w"]
    return ranks


def _newest(ranks):
    """The newest whole norms of a judge that is given each row as it comes. At every look a judge started again and a
    reader of the records give the same."""
    live = {rank: jd.RankCross(rank) for rank in ranks}
    for end in range(1, max(map(len, ranks.values())) + 1):
        so_far = {rank: rows[:end] for rank, rows in ranks.items()}
        for rank, rows in ranks.items():
            live[rank].feed(rows[end - 1:end])
        again = {rank: jd.RankCross.whole(rank, [("part", rows)]) for rank, rows in so_far.items()}
        block, rebuilt = (jd.cross_rank_object(judged, 1e-6)["replica"]["whole_norms"] for judged in (live, again))
        assert block == rebuilt == ev.newest_whole(held(so_far))
    return block


def _gaps(block):
    found = sorted(block["not_checked"], key=lambda entry: (entry["step"], entry["why"], entry["ranks"]))
    return [(entry["why"], entry["step"], entry["ranks"], entry.get("parameters")) for entry in found]


GAP = ("weights_not_read", 3, [1], ["v", "w"])
# For each case, what `not_checked` names (why, step, ranks, parameters) and the weight check shown (step, whole norms).
LATEST = {
    "partial": ([("weights_not_read", 3, [1], ["w"])], (3, {"v": 15.0})),
    "total": ([GAP], None),
    "recovered": ([], (5, {"v": 25.0, "w": 50.0})),
    "rank behind": ([GAP, ("not_yet", 6, [1], None)], None),
    "other rank missing": ([("no_record", 3, [0], None), GAP], None),
    "rolled back": ([], (1, {"v": 5.0, "w": 10.0})),
    "unreadable": ([GAP], None),
}


@pytest.mark.parametrize("case", LATEST)
def test_latest_refused_weight_check_survives_gradient_only_steps(case):
    gaps, weights = LATEST[case]
    ranks = _refused("w" if case == "partial" else "bvw", later=[5] if case == "recovered" else [])
    if case == "rank behind":
        ranks[1] = ranks[1][:5]
    elif case == "other rank missing":
        del ranks[0][3]
    elif case == "rolled back":
        for rows in ranks.values():
            rows.append({**rows[2], "slices": rows[0]["slices"], "attempt": rows[0]["attempt"] + 100})
    elif case == "unreadable":
        ranks[1] = unreadable(ranks[1], {3}, "extra_json")
    block = _newest(ranks)
    assert _gaps(block) == gaps
    assert all(("extra_json" in entry["reason"]) == (case == "unreadable") for entry in block["not_checked"])
    group, = block["groups"]
    shown = group.get("weights")
    assert (shown and (shown["step"], {name: item["whole"] for name, item in shown["params"].items()})) == weights
    assert group["params"]["w"]["grad_norm"]["whole"] == 5.0


@pytest.mark.parametrize("case, gaps", [
    ("partial", [("weights_not_read", 3, [1], ["w"])]),
    ("total", [GAP]),
    ("rank far behind", [GAP, ("not_yet", 6, [1], None)]),
    ("checked again", []),
    ("new attempt", []),
    ("never refused", []),
])
def test_a_refusal_outlives_the_steps_the_judge_holds(monkeypatch, case, gaps):
    """Weights can be checked less often than the judge's window of steps is long, here two steps. Past it a refusal
    stays until the next check or attempt, one record a rank, and a check that was not refused leaves as it did. A
    record that has left the window is not said to be missing."""
    monkeypatch.setattr(evidence_whole, "STEPS_HELD", 2)
    ranks = _refused({"partial": "w", "never refused": ""}.get(case, "bvw"), later=[4] if case == "checked again" else [])
    if case == "rank far behind":
        ranks[1] = ranks[1][:4]
    elif case == "new attempt":
        for rows in ranks.values():
            rows.append({**rows[6], "step": 7, "slices": rows[0]["slices"], "attempt": rows[0]["attempt"] + 100})
    block = _newest(ranks)
    assert _gaps(block) == gaps
    assert "weights" not in block["groups"][0]
    assert all(len(kept.rows) == 2 and len(kept.refused) <= 1 for kept in held(ranks).values())


@pytest.mark.parametrize("end, gaps, weighed", [(7, [GAP], None), (9, [GAP], None), (10, [], 9)],
                         ids=["older check held", "older check let go", "checked again"])
def test_an_older_weight_check_that_comes_late_does_not_replace_a_refusal(monkeypatch, end, gaps, weighed):
    """The row of step 1 comes after that of step 6, once the judge, which holds two steps here, has let go of the check
    refused at step 3. The view is that of the same rows in order: the refusal alone, until a newer check."""
    monkeypatch.setattr(evidence_whole, "STEPS_HELD", 2)
    ranks = _refused("bvw", later=[9], steps=10)
    late = {rank: [rows[0], *rows[2:7], rows[1], *rows[7:]] for rank, rows in ranks.items()}
    block = _newest({rank: rows[:end] for rank, rows in late.items()})
    assert _gaps(block) == gaps
    assert block["groups"][0].get("weights", {}).get("step") == weighed
    assert block == _newest({rank: rows[:end] for rank, rows in ranks.items()})


# What came after the refusal at step 3, by case: the ranks that checked their weights at each step, whether the other
# rank has a record of that step, and what `not_checked` names until step 12, where both check again.
SINCE = {
    "no record": ({5: [1]}, False, [GAP]),
    "no weight check": ({5: [1]}, True, [GAP]),
    "each rank alone": ({5: [1], 7: [0]}, True, [GAP]),
    "rank 1 twice, then rank 0 twice": ({5: [1], 6: [1], 7: [0], 8: [0]}, True, [GAP]),
    "in turn": ({5: [0], 6: [1], 7: [0], 8: [1]}, True, [GAP]),
    "both": ({5: [0, 1]}, True, []),
    "both, then one": ({5: [0, 1], 7: [1]}, True, []),
    "both, then rank 1 twice": ({5: [0, 1], 7: [1], 8: [1]}, True, []),
    "both, then rank 0 twice": ({5: [0, 1], 7: [0], 8: [0]}, True, []),
    "both, then no record of rank 0 twice": ({5: [0, 1], 7: [1], 8: [1]}, False, []),
    "both, then no record of rank 1 twice": ({5: [0, 1], 7: [0], 8: [0]}, False, []),
}


def _since(checked, recorded=True):
    """The rows of `_refused` by rank and step, with a weight check of both ranks at step 12 and, at each earlier step
    `checked` names, of the ranks it gives. The other rank's row there has none or, unless `recorded`, is missing."""
    rows = {rank: {row["step"]: row for row in own}
            for rank, own in _dated(_refused("bvw", later=[*checked, 12], steps=13)).items()}
    for step, by in checked.items():
        for rank in {0, 1}.difference(by):
            if recorded:
                del rows[rank][step]["weight_norms"]
            else:
                del rows[rank][step]
    return rows


@pytest.mark.parametrize("came, weighed", [
    ([*range(10)], None),
    ([0, *range(2, 10), 1], None),
    ([0, *range(2, 10), 1, 10, 11], None),
    ([0, 1, 2, *range(4, 10), 3, 10, 11], None),
    ([*range(5), *range(6, 12), 5], None),
    ([0, *range(2, 10), 1, 10, 11, 12], 12),
], ids=["in order", "older check last", "older check let go", "refused check let go", "newer check last",
        "checked again"])
@pytest.mark.parametrize("case", SINCE)
def test_a_refusal_stays_until_a_check_both_ranks_made(monkeypatch, tmp_path, case, came, weighed):
    """Rank 1 refuses every weight at step 3. A check that one rank made alone since has no whole weight to show, so the
    refusal stays listed and the check of step 1, older than it, is not shown in its place. A check both made ends it,
    and those one rank makes alone after that do not bring it back. The judge here holds two steps and has let go of
    those checks: it names what one that holds every step names, whatever order the rows came in, and so do the readers
    of a records folder."""
    checked, recorded, gaps = SINCE[case]
    ranks = {rank: [own[step] for step in came if step in own] for rank, own in _since(checked, recorded).items()}
    expected = [] if 12 in came else gaps
    assert _gaps(_newest(ranks)) == expected  # every step held
    monkeypatch.setattr(evidence_whole, "STEPS_HELD", 2)
    block = _newest(ranks)
    assert (block["groups"][0].get("weights", {}).get("step"), _gaps(block)) == (weighed, expected)
    assert ev.all_ranks_evidence(_folder(tmp_path, ranks))["whole_norms"] == block
    assert mcp_server.get_all_ranks_status(mcp_server.Source(tmp_path), {})["whole_norms"] == block


@pytest.mark.parametrize("both, gaps", [([5], []), ([], [GAP])], ids=["both once", "never both"])
def test_checks_the_ranks_make_in_turn_neither_end_a_refusal_nor_bring_one_back(monkeypatch, both, gaps):
    """From step 5 rank 0 checks its weights at even steps and rank 1 at odd ones, for 20 times the steps the judge
    holds, and both at the steps in `both`. Each rank's steps lie between the other's, which is no check both made, and
    one both did make ends the refusal however many each makes alone after it."""
    window = evidence_whole.STEPS_HELD
    steps = 20 * window
    ranks = _refused("bvw", later=range(5, steps - 1), steps=steps)
    for rank, rows in ranks.items():
        for row in rows[5:]:
            if row["step"] % 2 != rank and row["step"] not in both:
                row.pop("weight_norms", None)
    for most in (steps, window):  # every step held, then as many as the judge holds
        monkeypatch.setattr(evidence_whole, "STEPS_HELD", most)
        assert _gaps(ev.newest_whole(held(ranks))) == gaps


def _resumed(first, last, by, checked=False):
    """Two ranks, each with two attempts under one launch: steps 0 to `last`, then steps `first` to 8, numbered `by`
    from the first. The second is that of `_refused`, where rank 1 refuses every weight at step 3. The first records
    gradients alone, but for a weight check at `last` if `checked`."""
    ranks = _refused("bvw", steps=9)
    for rank, rows in ranks.items():
        began = [{key: value for key, value in row.items() if not key.startswith("weight")} for row in rows[:last + 1]]
        if checked:
            began[last]["weight_norms"] = rows[1]["weight_norms"]
        again = [{**row, "attempt": row["attempt"] + by} for row in rows[first:]]
        again[0]["slices"] = rows[0]["slices"]
        ranks[rank] = began + again
    return ranks


@pytest.mark.parametrize("more", [0, 2], ids=["as it comes", "two steps on"])
@pytest.mark.parametrize("by", [50, -50], ids=["higher number", "lower number"])
@pytest.mark.parametrize("first, last, checked", [(2, 1, False), (0, 8, False), (0, 8, True)],
                         ids=["kept row", "rolled back row", "rolled back check"])
def test_a_late_row_of_a_replaced_attempt_leaves_a_refusal(monkeypatch, tmp_path, first, last, checked, by, more):
    """Rank 1's last row of its first attempt comes after step 6 of its second, once the judge, which holds two steps
    here, has let go of the check refused at step 3. The attempts are in the order they first came, whatever their
    numbers, so the view is that of the same rows in order, for the judge and the readers of a records folder."""
    monkeypatch.setattr(evidence_whole, "STEPS_HELD", 2)
    ranks = _dated(_resumed(first, last, by, checked))
    end = len(ranks[1]) - 2 + more
    *began, late = ranks[1][:last + 1]
    again = ranks[1][last + 1:]
    came = {0: ranks[0][:end], 1: [*began, *again[:-2], late, *again[-2:]][:end]}
    block = _newest(came)
    assert _gaps(block) == [GAP]
    assert block == _newest({rank: rows[:end] for rank, rows in ranks.items()})
    assert ev.all_ranks_evidence(_folder(tmp_path, came))["whole_norms"] == block
    assert mcp_server.get_all_ranks_status(mcp_server.Source(tmp_path), {})["whole_norms"] == block


@pytest.mark.parametrize("by", [50, -50], ids=["higher number", "lower number"])
@pytest.mark.parametrize("checked, gaps", [({5: [0], 7: [1], 8: [1]}, [GAP]), ({5: [0, 1], 7: [1], 8: [1]}, [])],
                         ids=["each rank alone", "both, then rank 1 twice"])
def test_a_check_both_ranks_made_in_a_replaced_attempt_ends_no_refusal(monkeypatch, tmp_path, checked, gaps, by):
    """Both ranks checked their weights at step 5 of an attempt that was started again at step 2, where rank 1 refuses
    step 3 once more, and rank 1's row of that check comes late, after step 9 of the second attempt. Only a check both
    made in the second ends its refusal, also where rank 0 made one alone at the step of the late row."""
    first, second = _since({5: [0, 1]}), _since(checked)
    ranks = {}
    for rank in (0, 1):
        again = [{**second[rank][step], "attempt": second[rank][step]["attempt"] + by} for step in range(2, 12)]
        again[0]["slices"] = first[rank][0]["slices"]
        ranks[rank] = [*(first[rank][step] for step in range(9)), *again]
    ranks[1].insert(-2, ranks[1].pop(5))
    assert _gaps(_newest(ranks)) == gaps  # every step held
    monkeypatch.setattr(evidence_whole, "STEPS_HELD", 2)
    block = _newest(ranks)
    assert _gaps(block) == gaps
    assert ev.all_ranks_evidence(_folder(tmp_path, ranks))["whole_norms"] == block
    assert mcp_server.get_all_ranks_status(mcp_server.Source(tmp_path), {})["whole_norms"] == block


@pytest.mark.parametrize("by", [50, -50], ids=["higher number", "lower number"])
@pytest.mark.parametrize("late", [False, True], ids=["in order", "after a late row"])
@pytest.mark.parametrize("window", [128, 2])
def test_a_new_attempt_ends_a_refusal_whatever_its_number(monkeypatch, tmp_path, late, by, window):
    """A third attempt starts at step 9 and has checked no weight yet: the refusal was of the one before it."""
    monkeypatch.setattr(evidence_whole, "STEPS_HELD", window)
    ranks = _dated(_resumed(2, 1, by))
    if late:
        ranks[1].append(ranks[1].pop(1))
    for rows in ranks.values():
        rows.append({**rows[-1], "step": 9, "slices": rows[0]["slices"], "attempt": rows[0]["attempt"] + 2 * by})
    block = _newest(ranks)
    assert _gaps(block) == []
    assert block["groups"][0]["step"] == 9
    assert ev.all_ranks_evidence(_folder(tmp_path, ranks))["whole_norms"] == block
    assert mcp_server.get_all_ranks_status(mcp_server.Source(tmp_path), {})["whole_norms"] == block


@pytest.mark.parametrize("by", [50, -50], ids=["higher number", "lower number"])
@pytest.mark.parametrize("window", [128, 2])
def test_the_newest_launch_keeps_its_refusal_whatever_its_attempt_number(monkeypatch, tmp_path, by, window):
    """The second launch refuses a weight at step 3. The first launch's successful check belongs to that launch."""
    monkeypatch.setattr(evidence_whole, "STEPS_HELD", window)
    ranks = _dated(_resumed(2, 1, by, checked=True))
    for rows in ranks.values():
        rows[2]["slices"] = {**rows[2]["slices"], "launch": LATER}
    block = _newest(ranks)
    assert block["launch"] == LATER
    assert _gaps(block) == [GAP]
    group, = block["groups"]
    assert group["step"] == 8 and "weights" not in group
    assert ev.whole_series(ranks)["steps"][-1]["launch"] == LATER
    assert ev.all_ranks_evidence(_folder(tmp_path, ranks))["whole_norms"] == block
    assert mcp_server.get_all_ranks_status(mcp_server.Source(tmp_path), {})["whole_norms"] == block


@pytest.mark.parametrize("behind, more", [(0, []), (1, [("not_yet", 5, [1], None)])], ids=["together", "a step behind"])
def test_a_check_both_ranks_refused_is_listed_for_both_whatever_steps_each_holds(monkeypatch, behind, more):
    """Both ranks refuse `w` at step 3. With rank 1 a step behind, the judge still holds its row of that step and has
    let go of rank 0's."""
    monkeypatch.setattr(evidence_whole, "STEPS_HELD", 2)
    ranks = _refused("w")
    del ranks[0][3]["weight_norms"]["w"]
    ranks[0][3]["weights_not_read"] = {"w": REASON}
    block = _newest({0: ranks[0][:6], 1: ranks[1][:6 - behind]})
    assert _gaps(block) == [("weights_not_read", 3, [rank], ["w"]) for rank in (0, 1)] + more


def test_a_refused_weight_check_reaches_the_readers_of_a_records_folder(tmp_path):
    ranks = _dated(_refused("bvw"))
    view = ev.all_ranks_evidence(_folder(tmp_path, ranks))
    block = view["whole_norms"]
    assert block == _newest(ranks) == mcp_server.get_all_ranks_status(mcp_server.Source(tmp_path), {})["whole_norms"]
    assert view["run_state"]["state"] == "degraded"
    assert "weights" not in block["groups"][0]
    assert "Whole norms not checked at step 3 (rank 1)" in ev.incident_summary(view)
