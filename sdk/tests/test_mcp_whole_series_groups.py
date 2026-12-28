"""MCP `get_series` with `whole`: each replica group is a series of its own, thinned by the sampler of a series around
its own extrema to at most `max_points` steps, with `by_rank` aligned to its steps, its own `over_range`, `thinning`
and lookup calls, and the whole reply fitted in four stages, in this order: the cap every group shares halved, the
entries of `not_checked` cut (never below 8, the rest counted), every group's `by_rank` left out, no step shown.

Every expected number is worked by hand from what the case plants: a whole value is the root of the sum of the
squares of one replica group's slices, so two slices of 9 make 9 * sqrt(2) = 12.7279 at six digits. The records are
built here and read from a folder every rank writes to, or given to `evidence_whole.whole_series` where a case needs
a stopped rank; one test has the server program store them and reads the store (skipped without the program or
pyarrow), and one asks the server over its standard input and output (skipped without the `mcp` package).

Deliberate breaks, each made on the code of Dec 25, 2026 and taken out again, run on this file with the program
(macOS, CPU, Python 3.12): every group's rows put in one group; each step's value pooled over the replicas; the last
group's `over_range` left out; a rank's values taken from the first rows in place of the rows shown; each group
measured alone in place of the whole reply. Each fails the two-replica case or the eight groups on the line, and the
property.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from tensorquill import evidence_whole, mcp_series, mcp_server

LAUNCH = "a" * 32
OTHER = "b" * 32
EPOCH = 1_797_000_000_000
SAME = settings(max_examples=60, deadline=None, derandomize=True, database=None, suppress_health_check=list(HealthCheck))
WORDS = ("each rank's own value is over this rank's slice of the parameter, not the whole parameter; the whole is the"
         " root of the sum of the squares of one replica group's slices, never summed over replicas")


def records(steps, groups, value=lambda group, rank, step: 1.0, missing=(), name="w", bad_label=(), other=(),
            unlabelled=()):
    """Each group a tuple of ranks sharding `name`, 4 elements a rank. `missing`: the (rank, step) never written;
    `bad_label`: the ranks whose label gives 5 elements, so the slices do not add up; `other`: the ranks whose label
    names another start; `unlabelled`: the ranks that write no label."""
    out = {}
    for g, members in enumerate(groups):
        for rank in members:
            rows = []
            for step in steps:
                if (rank, step) in missing:
                    continue
                norm = value(g, rank, step)
                row = {"schema_version": 1, "run_id": "r", "rank": rank, "attempt": EPOCH + rank, "step": step,
                       "grad_norms": {name: norm}, "grad_norm": norm}
                if not rows and rank not in unlabelled:
                    row["slices"] = {"v": 1, "launch": OTHER if rank in other else LAUNCH, "params": {name: {
                        "local": 5 if rank in bad_label else 4, "whole": 4 * len(members), "ranks": list(members)}}}
                rows.append(row)
            out[rank] = rows
    return out


def folder(path: Path, built) -> Path:
    """The records as each rank's `init` writes them in a folder they share: `r.rank<N>.jsonl`."""
    path.mkdir(parents=True, exist_ok=True)
    for rank, rows in built.items():
        (path / f"r.rank{rank}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def ask(source, arguments, route=None):
    """The answer of `get_series` asked directly (`route` None) or through `call_tool` at margin `route`, whose whole
    line with its newline and margin must hold to the cap and must not have been cut."""
    if route is None:
        return mcp_series.get_series(source, arguments)
    reply = mcp_server.call_tool(source, 1, {"name": "get_series", "arguments": arguments}, route)
    assert reply["result"]["isError"] is False, reply["result"]["content"][0]["text"]
    assert len(mcp_server._line(reply)) + 1 + route <= mcp_server.MAX_ANSWER_BYTES
    answer = json.loads(reply["result"]["content"][0]["text"])
    assert "truncated" not in answer
    return answer


class _Store:
    """A source read as a store's run folder, whose whole values a test gives `evidence_whole.whole_norms`."""

    def locate(self):
        return "store", "/a/run/folder", None


def given_found(monkeypatch, found):
    monkeypatch.setattr(evidence_whole, "whole_norms", lambda path: found)


# --- Two replicas with different extrema and missing steps ------------------------------------------------------

def two_replicas():
    spikes = {(0, 7): 9.0, (0, 3): 0.5, (1, 12): 8.0, (1, 15): 0.25}
    return records(range(20), [(0, 1), (2, 3)], lambda g, r, s: spikes.get((g, s), 1.0),
                   missing={(1, 5), (3, 9), (3, 10)})


@pytest.mark.parametrize("route", [None, 256, 512])
def test_two_replicas_are_each_thinned_on_their_own_with_their_extrema_and_aligned_ranks(tmp_path, route):
    """Group (0, 1) holds 19 steps (rank 1 missed step 5): positions 0 to 4 are steps 0 to 4, position i step i + 1
    above; its maximum at step 7 (slices 9, position 6), its minimum at step 3 (slices 0.5, position 3). With
    max_points 6 it keeps positions 6 and 3, the ends 0 and 18, of the grid round(18/3) = 6 (taken) and
    round(36/3) = 12, then the midpoint 9 of the leftmost largest gap (6, 12): steps 0, 3, 7, 10, 13, 19, about one in
    ceil(19/6) = 4. Group (2, 3) holds 18 (rank 3 missed 9 and 10): maximum at 12 (slices 8, position 10), minimum
    at 15 (0.25, position 13), the ends 0 and 17, the grid's round(17/3) = 6 and round(34/3) = 11: steps 0, 6, 12,
    13, 15, 19, one in ceil(18/6) = 3. The answer's stride is the larger, 4."""
    source = mcp_server.Source(folder(tmp_path / "run", two_replicas()))
    reply = ask(source, {"name": "w", "whole": True, "max_points": 6}, route)
    one, two = reply["groups"]
    assert list(reply) == ["name", "whole", "stride", "groups", "not_checked", "words"]
    assert reply["stride"] == 4 and reply["words"] == WORDS
    assert list(one) == ["ranks", "points", "steps", "values", "by_rank", "over_range", "thinning"]
    assert one["ranks"] == [0, 1] and one["points"] == 6 and one["steps"] == [0, 3, 7, 10, 13, 19]
    assert one["values"] == {"grad_norm": [1.41421, 0.707107, 12.7279, 1.41421, 1.41421, 1.41421],
                             "weight_norm": [None] * 6}
    assert one["by_rank"] == {"0": [1.0, 0.5, 9.0, 1.0, 1.0, 1.0], "1": [1.0, 0.5, 9.0, 1.0, 1.0, 1.0]}
    assert one["over_range"] == {
        "grad_norm": {"recorded": 19, "min": 0.707107, "min_step": 3, "max": 12.7279, "max_step": 7,
                      "median": 1.41421, "first": 1.41421, "last": 1.41421},
        "weight_norm": {"recorded": 0}}
    assert one["thinning"] == {
        "thinned": True, "stride": 4, "recorded_points": 19, "returned_points": 6, "max_points": 6,
        "pinned_extrema_steps": [3, 7], "extrema_omitted_from_points": [],
        "exact_lookup_calls": [{"tool": "get_series", "arguments": {"name": "w", "whole": True, "start": 0, "end": 19}}]}
    assert two["ranks"] == [2, 3] and two["points"] == 6 and two["steps"] == [0, 6, 12, 13, 15, 19]
    assert two["values"]["grad_norm"] == [1.41421, 1.41421, 11.3137, 1.41421, 0.353553, 1.41421]
    assert two["by_rank"] == {"2": [1.0, 1.0, 8.0, 1.0, 0.25, 1.0], "3": [1.0, 1.0, 8.0, 1.0, 0.25, 1.0]}
    assert two["over_range"]["grad_norm"] == {"recorded": 18, "min": 0.353553, "min_step": 15, "max": 11.3137,
                                              "max_step": 12, "median": 1.41421, "first": 1.41421, "last": 1.41421}
    assert two["thinning"]["stride"] == 3 and two["thinning"]["recorded_points"] == 18
    assert two["thinning"]["pinned_extrema_steps"] == [12, 15]
    assert [(n["why"], n["ranks"], n["step"], n["group"]) for n in reply["not_checked"]] == [
        ("no_record", [1], 5, [0, 1]), ("no_record", [3], 9, [2, 3]), ("no_record", [3], 10, [2, 3])]


def test_a_whole_series_within_max_points_shows_every_step_with_no_thinning(tmp_path):
    reply = ask(mcp_server.Source(folder(tmp_path / "run", two_replicas())), {"name": "w", "whole": True})
    one, two = reply["groups"]
    assert reply["stride"] == 1 and "thinning" not in one and "thinning" not in two
    assert one["points"] == 19 and one["steps"] == [s for s in range(20) if s != 5]
    assert two["points"] == 18 and two["steps"] == [s for s in range(20) if s not in (9, 10)]
    assert two["by_rank"]["3"] == [8.0 if s == 12 else 0.25 if s == 15 else 1.0 for s in two["steps"]]


def test_attempt_with_whole_is_refused_as_before(tmp_path):
    source = mcp_server.Source(folder(tmp_path / "run", two_replicas()))
    with pytest.raises(mcp_series.ToolError) as refused:
        mcp_series.get_series(source, {"name": "w", "whole": True, "attempt": EPOCH})
    assert str(refused.value) == ("`attempt` is not taken with `whole`: whole values are combined from every rank's"
                                  " records as the run stands. Leave out one of them.")


@pytest.mark.parametrize("route", [256, 512])
def test_a_name_no_rank_labels_as_a_slice_is_refused_as_before(tmp_path, route):
    """Two ranks of a plain data-parallel run label no slice: their records are kept out of every step, which is said
    with no step when a whole series is given, but no name has a whole value, so both are refused in the words they
    were refused in before."""
    source = mcp_server.Source(folder(tmp_path / "run", records(range(5), [(0, 1)], unlabelled={0, 1})))
    for name, words in (("w", "no rank of this run labels 'w' as a slice of a sharded parameter, so it has no whole"
                                   " values: ask without `whole` for its own values."),
                        ("grad_norm", "no rank of this run labels a slice, so there is no whole total: ask without"
                                      " `whole`.")):
        reply = mcp_server.call_tool(source, 1, {"name": "get_series", "arguments": {"name": name, "whole": True}},
                                     route)
        assert reply["result"]["isError"] is True and reply["result"]["content"][0]["text"] == words


def test_one_ranks_own_values_of_a_folder_of_records_files_come_from_its_own_file(tmp_path):
    """What the description says to do when `by_rank` is left out: a folder of records files has no rank to pick,
    and the rank's own records file gives its own values."""
    run = folder(tmp_path / "run", two_replicas())
    with pytest.raises(mcp_series.ToolError, match="rank=<n> folder"):
        mcp_series.get_series(mcp_server.Source(run), {"name": "w", "rank": 0})
    own = mcp_series.get_series(mcp_server.Source(run / "r.rank3.jsonl"), {"name": "w"})
    assert own["values"]["grad_norm"] == [8.0 if s == 12 else 0.25 if s == 15 else 1.0 for s in own["steps"]]
    assert own["steps"] == [s for s in range(20) if s not in (9, 10)]


# --- Lookup calls ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("nan", ["nan", float("nan")], ids=["as-the-sink-writes-it", "a-float"])
def test_every_lookup_call_of_a_whole_reply_read_as_given_shows_its_groups_extremum(tmp_path, nan):
    """Three groups over 300 steps, each with its own maximum and minimum (and the third a slice that is NaN at step
    40, as the sink writes it, "nan", or as a float a record written by hand can hold). With max_points 1 each group
    shows its first extremum and lists the others; every call, made as given, answers every group over its window,
    and the group the extremum is of shows that step."""
    marks = {(0, 250): 7.0, (0, 30): 0.5, (1, 120): 6.0, (1, 299): 0.25, (2, 40): nan, (2, 80): 5.0,
             (2, 81): 0.125}
    built = records(range(300), [(0, 1), (2, 3), (4, 5)], lambda g, r, s: marks.get((g, s), 1.0))
    source = mcp_server.Source(folder(tmp_path / "run", built))
    reply = ask(source, {"name": "w", "whole": True, "max_points": 1})
    expected = {(0, 1): [250, 30], (2, 3): [120, 299], (4, 5): [40, 80, 81]}
    for group in reply["groups"]:
        thinning = group["thinning"]
        extrema = expected[tuple(group["ranks"])]
        assert group["steps"] == [extrema[0]] and thinning["pinned_extrema_steps"] == [extrema[0]]
        assert thinning["extrema_omitted_from_points"] == extrema[1:]
        assert len(thinning["exact_lookup_calls"]) == len(extrema)
        for step in extrema:
            arguments = {"name": "w", "whole": True, "start": max(0, step - 20), "end": min(299, step + 20)}
            assert {"tool": "get_series", "arguments": arguments} in thinning["exact_lookup_calls"]
            near = ask(source, arguments)
            assert [g["ranks"] for g in near["groups"]] == [[0, 1], [2, 3], [4, 5]]
            (same,) = [g for g in near["groups"] if g["ranks"] == group["ranks"]]
            assert step in same["steps"]


def test_a_lookup_call_carries_the_kind_and_stat_the_call_asked(tmp_path):
    built = records(range(300), [(0, 1)], lambda g, r, s: 3.0 if s == 200 else 1.0)
    source = mcp_server.Source(folder(tmp_path / "run", built))
    reply = ask(source, {"name": "w", "whole": True, "kind": "parameter", "stat": "grad_norm", "max_points": 4})
    assert reply["groups"][0]["thinning"]["exact_lookup_calls"][0]["arguments"] == {
        "name": "w", "kind": "parameter", "stat": "grad_norm", "whole": True, "start": 180, "end": 220}


# --- Shards that give no whole value --------------------------------------------------------------------------

def test_a_missing_behind_stopped_other_launch_or_mismatched_shard_gives_no_value_and_keeps_its_reason(monkeypatch):
    """Six groups over steps 0 to 9, slices 3 and 4 (whole 5), one rank of each but the first shard short: rank 3
    missed step 4; rank 5 wrote through step 6 and has not ended (behind); rank 7 stopped before step 5; rank 9
    labels another start; rank 11's label gives 5 elements of 8. Only group (0, 1) and the steps each other group's
    ranks all wrote give a value, and each is 5, never a value of fewer ranks or of two groups."""
    groups = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
    built = records(range(10), groups, lambda g, r, s: 3.0 if r % 2 == 0 else 4.0,
                    missing={(3, 4), *((5, s) for s in (7, 8, 9)), *((7, s) for s in range(5, 10))},
                    other={9}, bad_label={11})
    given_found(monkeypatch, evidence_whole.whole_series(built, stops={7: 5}, ended={0, 1, 2, 3, 6, 7, 8, 9, 10, 11}))
    reply = mcp_series.get_series(_Store(), {"name": "w", "whole": True})
    shown = {tuple(g["ranks"]): g for g in reply["groups"]}
    assert set(shown) == {(0, 1), (2, 3), (4, 5), (6, 7)}
    assert shown[(0, 1)]["steps"] == list(range(10))
    assert shown[(2, 3)]["steps"] == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    assert shown[(4, 5)]["steps"] == list(range(7)) and shown[(6, 7)]["steps"] == list(range(5))
    for group in shown.values():
        assert set(group["values"]["grad_norm"]) == {5.0}
        assert group["by_rank"] == {str(group["ranks"][0]): [3.0] * group["points"],
                                    str(group["ranks"][1]): [4.0] * group["points"]}
    whys = {(n["why"], tuple(n["ranks"]), n.get("step")) for n in reply["not_checked"]}
    assert ("no_record", (3,), 4) in whys
    assert {("not_yet", (5,), s) for s in (7, 8, 9)} <= whys
    assert {("capture_stopped", (7,), s) for s in range(5, 10)} <= whys
    assert ("other_launch", (9,), 0) in whys and ("other_launch", (8,), 0) in whys
    assert ("elements_differ", (10, 11), 0) in whys


def test_a_made_parameter_point_does_not_inherit_its_groups_missing_total(tmp_path):
    built = records(range(2), [(0, 1), (2, 3)], lambda g, r, s: (3.0, 4.0)[r % 2])
    for rows in built.values():
        rows[0]["slices"]["not_combined"] = {"flat": "unavailable"}
    for rank, step in ((1, 1), (3, 0)):
        built[rank][step]["grad_norms"].clear()
    source = mcp_server.Source(folder(tmp_path / "run", built))
    parameter = ask(source, {"name": "w", "whole": True}, 512)
    assert [(g["ranks"], g["steps"], g["values"]["grad_norm"]) for g in parameter["groups"]] == [
        ([0, 1], [0], [5.0]), ([2, 3], [1], [5.0])]
    assert [(n["step"], n["group"], n["why"]) for n in parameter["not_checked"]] == [
        (0, [2, 3], "grads_not_read"), (0, [2, 3], "total_not_combined"),
        (1, [0, 1], "grads_not_read"), (1, [0, 1], "total_not_combined")]
    assert "not_checked_omitted" not in parameter
    total = ask(source, {"name": "grad_norm", "whole": True}, 256)
    assert total["groups"] == []
    assert [(n["step"], n["group"]) for n in total["not_checked"] if n["why"] == "total_not_combined"] == [
        (0, [0, 1]), (0, [2, 3]), (1, [0, 1]), (1, [2, 3])]


def test_two_finite_whole_norms_have_a_finite_median_even_when_their_sum_overflows(tmp_path):
    built = records(range(2), [(0, 1)], lambda g, r, s: ((6e307, 8e307), (9e307, 1.2e308))[s][r])
    source = mcp_server.Source(folder(tmp_path / "run", built))
    for name in ("w", "grad_norm"):
        reply = ask(source, {"name": name, "whole": True}, 512)
        group, = reply["groups"]
        assert group["values"]["grad_norm"] == [1e308, 1.5e308]
        over = group["over_range"]["grad_norm"]
        assert over["recorded"] == 2 and "not_finite" not in over
        assert over["median"] == 1.25e308


def test_a_rank_that_labelled_no_slice_is_listed_first_with_its_span(tmp_path):
    """Rank 3 wrote steps 0 to 5 with no slice label: its scope is not known, so group (2, 3) gives no value, and the
    entry that says so, with no step and its span, comes before the entries of each step. A range after its span
    leaves it out."""
    built = records(range(10), [(0, 1), (2, 3)], missing={(3, s) for s in range(6, 10)}, unlabelled={3})
    source = mcp_server.Source(folder(tmp_path / "run", built))
    reply = ask(source, {"name": "w", "whole": True, "start": 3})
    first = reply["not_checked"][0]
    assert (first["why"], first["ranks"], first["first_step"], first["last_step"]) == ("not_labelled", [3], 0, 5)
    assert "step" not in first and [n["step"] for n in reply["not_checked"][1:]] == list(range(3, 10))
    assert [g["ranks"] for g in reply["groups"]] == [[0, 1]]
    later = ask(source, {"name": "w", "whole": True, "start": 7})
    assert [n["step"] for n in later["not_checked"]] == [7, 8, 9]


# --- Eight groups of eight ranks ------------------------------------------------------------------------------

def eight_by_eight(name="w"):
    """Eight groups of eight ranks over 1400 steps, slices 1 but 50 + g in group g at step 100 + g; the last rank of
    each group missed 25 steps from 1000 (200 entries). Each group combines 1375 steps."""
    missing = {(8 * (k % 8) + 7, 1000 + k) for k in range(200)}
    return records(range(1400), [tuple(range(8 * g, 8 * g + 8)) for g in range(8)],
                   lambda g, r, s: 50.0 + g if s == 100 + g else 1.0, missing=missing, name=name)


def holds_every_group(reply, entries=200):
    assert [g["ranks"] for g in reply["groups"]] == [list(range(8 * g, 8 * g + 8)) for g in range(8)]
    for g, group in enumerate(reply["groups"]):
        top = group["over_range"]["grad_norm"]
        assert (top["recorded"], top["max_step"], top["max"]) == (1375, 100 + g,
                                                                  mcp_series._strict_number((50.0 + g) * math.sqrt(8)))
        assert group["points"] == len(group["steps"]) == len(group["values"]["grad_norm"])
        assert group["by_rank"] == {} if group.get("by_rank_omitted") else all(
            len(v) == group["points"] for v in group["by_rank"].values())
        assert group["points"] == 0 or 100 + g in group["steps"]
        assert group["thinning"]["exact_lookup_calls"]
    assert len(reply["not_checked"]) >= 8 and len(reply["not_checked"]) + reply["not_checked_omitted"] == entries


@pytest.mark.parametrize("route", [None, 256, 512])
def test_eight_groups_of_eight_ranks_read_from_their_files_fit_in_the_first_stage(tmp_path, route):
    """A parameter name of 400 letters. Asked directly, with no line to fit, each group shows 1000 of its 1375 steps;
    on the line the shared cap is halved from 1000 to 62. Every group shows its spike; the first 64 entries are
    listed, the other 136 counted."""
    name = "blocks." + "x" * 400 + ".weight"
    source = mcp_server.Source(folder(tmp_path / "run", eight_by_eight(name)))
    reply = ask(source, {"name": name, "whole": True, "max_points": 1000}, route)
    holds_every_group(reply)
    points = 1000 if route is None else 62
    assert [g["points"] for g in reply["groups"]] == [points] * 8 and reply["stride"] == math.ceil(1375 / points)
    assert len(reply["not_checked"]) == 64 and reply["not_checked_omitted"] == 136


@pytest.fixture(scope="module")
def long_names():
    """The eight groups' whole values for each name length, made once."""
    return {length: evidence_whole.whole_series(eight_by_eight("b" * length)) for length in (2200, 2450, 2600)}


@pytest.mark.parametrize("route", [256, 512])
@pytest.mark.parametrize("length,stage", [(2200, 2), (2450, 3), (2600, 4)])
def test_eight_groups_with_long_names_on_the_line_end_in_their_stage(tmp_path, monkeypatch, long_names, route, length,
                                                                     stage):
    """Each group's two calls repeat the name, so a longer one leaves less room: with 2,200 letters the entries are
    cut, with 2,450 the ranks' values go too, and with 2,600 even no step does not fit, so the fitting of every
    reply cuts the rest and says so."""
    given_found(monkeypatch, long_names[length])
    source = mcp_server.Source(folder(tmp_path / "run", two_replicas()))
    arguments = {"name": "b" * length, "whole": True, "max_points": 1000}
    if stage == 4:
        reply = mcp_server.call_tool(source, 1, {"name": "get_series", "arguments": arguments}, route)
        assert len(mcp_server._line(reply)) + 1 + route <= mcp_server.MAX_ANSWER_BYTES
        assert "truncated" in json.loads(reply["result"]["content"][0]["text"])
        last = mcp_series.get_series(source, arguments, lambda _: False)
        holds_every_group(last)
        assert all(g["points"] == 0 and g["by_rank_omitted"] for g in last["groups"])
        return
    reply = ask(source, arguments, route)
    holds_every_group(reply)
    assert [g["points"] for g in reply["groups"]] == [1] * 8
    assert 8 <= len(reply["not_checked"]) < 64
    assert all(bool(g.get("by_rank_omitted")) is (stage == 3) for g in reply["groups"])
    assert stage == 2 or len(reply["not_checked"]) == 8


@pytest.fixture(scope="module")
def eight():
    return evidence_whole.whole_series(eight_by_eight())


def stage_of(reply):
    if max(g["points"] for g in reply["groups"]) == 0:
        return 4
    if any(g.get("by_rank_omitted") for g in reply["groups"]):
        return 3
    return 2 if len(reply["not_checked"]) < 64 else 1


@pytest.mark.parametrize("fits,stage,points,listed", [
    (lambda reply: max(g["points"] for g in reply["groups"]) <= 5, 1, 4, 64),
    (lambda reply: len(reply["not_checked"]) <= 20, 2, 1, 20),
    (lambda reply: all(g["by_rank"] == {} for g in reply["groups"]), 3, 1, 8),
    (lambda reply: False, 4, 0, 8),
], ids=["halved", "entries_cut", "ranks_left_out", "no_step"])
def test_each_stage_is_reached_by_a_budget_of_its_own_and_leaves_its_reply(monkeypatch, eight, fits, stage, points,
                                                                           listed):
    """max_points 64: the cap goes 64, 32, 16, 8, 4 (four points a group, stage one); a budget of 20 entries is met
    only after the cap reached 1 (stage two keeps 20, counts 180); a budget met only without the ranks' values
    leaves 8 entries and one point a group (stage three); one never met leaves no point (stage four). Each group keeps
    its spike while it shows a point, and its ranks, range and calls throughout."""
    given_found(monkeypatch, eight)
    asked = []

    def budget(reply):
        asked.append(stage_of(reply))
        return fits(reply)

    reply = mcp_series.get_series(_Store(), {"name": "w", "whole": True, "max_points": 64}, budget)
    holds_every_group(reply)
    assert stage_of(reply) == stage and asked == sorted(asked)
    assert [g["points"] for g in reply["groups"]] == [points] * 8
    assert len(reply["not_checked"]) == listed and reply["not_checked_omitted"] == 200 - listed
    assert reply["stride"] == (math.ceil(1375 / points) if points else 1375)


def test_the_run_level_entries_are_cut_after_every_step_entry(monkeypatch):
    built = records(range(30), [(0, 1), (2, 3)], missing={(1, s) for s in range(10, 30)}, unlabelled={3})
    given_found(monkeypatch, evidence_whole.whole_series(built, ended={0, 1, 2, 3}))
    reply = mcp_series.get_series(_Store(), {"name": "w", "whole": True},
                                  lambda answer: len(answer["not_checked"]) <= 9)
    assert len(reply["not_checked"]) == 9 and reply["not_checked"][0]["why"] == "not_labelled"
    assert reply["not_checked_omitted"] == 1 + 20 + 30 - 9


# --- The property ---------------------------------------------------------------------------------------------

def _reference(built, groups, other, bad):
    """Each group whose ranks share one start and whose label adds up: its whole value at every step each of its
    ranks wrote, worked apart from the code."""
    out = {}
    for members in groups:
        if set(members) & bad or len({rank in other for rank in members}) > 1:
            continue
        by_step = [{row["step"]: row["grad_norms"]["w"] for row in built[rank]} for rank in members]
        steps = set.intersection(*(set(held) for held in by_step))
        out[tuple(members)] = {s: float(sum(Decimal(held[s]) ** 2 for held in by_step).sqrt()) for s in steps}
    return out


@st.composite
def runs(draw):
    count, size = draw(st.integers(1, 3)), draw(st.integers(1, 3))
    ranks = count * size
    groups = [tuple(range(size * g, size * g + size)) for g in range(count)]
    steps = range(draw(st.integers(1, 40)))
    missing = draw(st.sets(st.tuples(st.integers(0, ranks - 1), st.sampled_from(list(steps))), max_size=12))
    stops = draw(st.dictionaries(st.integers(0, ranks - 1), st.integers(0, 40), max_size=2))
    missing |= {(rank, s) for rank, at in stops.items() for s in steps if s >= at}
    values = draw(st.lists(st.floats(0.0, 1e6), min_size=ranks * len(steps), max_size=ranks * len(steps)))
    bad = draw(st.sets(st.integers(0, ranks - 1), max_size=1))
    other = draw(st.sets(st.integers(0, ranks - 1), max_size=2))
    return groups, steps, missing, values, bad, other, stops


@SAME
@given(runs(), st.integers(1, 12), st.integers(1500, 6000))
def test_no_partial_norm_nothing_pooled_each_group_bounded_and_the_reply_within_its_budget(made, max_points, budget):
    groups, steps, missing, values, bad, other, stops = made
    n = len(steps)
    built = records(steps, groups, lambda g, r, s: values[r * n + s], missing=missing, bad_label=bad, other=other)
    found = evidence_whole.whole_series(built, stops=stops)
    reference = _reference(built, groups, other, bad)

    def fits(answer):
        return len(json.dumps(answer, separators=(",", ":"))) <= budget

    original = evidence_whole.whole_norms
    evidence_whole.whole_norms = lambda path: found
    try:
        try:
            reply = mcp_series.get_series(_Store(), {"name": "w", "whole": True, "max_points": max_points}, fits)
        except mcp_series.ToolError:
            assert not any(reference.values())
            return
    finally:
        evidence_whole.whole_norms = original
    entries = found["not_checked"] + [item for entry in found["steps"] for item in entry["not_checked"]]
    assert reply["not_checked"] == entries[:len(reply["not_checked"])]
    assert len(reply["not_checked"]) + reply.get("not_checked_omitted", 0) == len(entries)
    for group in reply["groups"]:
        ranks = tuple(group["ranks"])
        assert ranks in reference, "a value of a group with a shard of another start or a label that does not add up"
        expected = reference[ranks]
        assert group["points"] == len(group["steps"]) == len(group["values"]["grad_norm"]) <= max_points
        assert group["steps"] == sorted(group["steps"]) and set(group["steps"]) <= set(expected)
        for i, (step, value) in enumerate(zip(group["steps"], group["values"]["grad_norm"])):
            assert value == mcp_series._strict_number(expected[step])
            for rank, slices in group["by_rank"].items():
                assert slices[i] == mcp_series._strict_number(values[int(rank) * n + step])
        if group.get("by_rank_omitted"):
            assert group["by_rank"] == {}
        else:
            assert sorted(group["by_rank"], key=int) == [str(rank) for rank in ranks]
        top = group["over_range"]["grad_norm"]
        assert top["recorded"] == len(expected)
        if expected:
            high = max(expected.values())
            assert top["max"] == mcp_series._strict_number(high)
            assert top["max_step"] == min(s for s, v in expected.items() if v == high)
            assert top["max_step"] in group["steps"] or group["points"] == 0 or top["max_step"] in (
                group.get("thinning", {}).get("extrema_omitted_from_points", ()))
    assert fits(reply) or all(g["points"] == 0 and g.get("by_rank_omitted") for g in reply["groups"])


# --- A store the server wrote, its records folder, and the server's standard input and output ---------------------

def store_ranks():
    """Groups (0, 1) and (2, 3) over steps 0 to 29, slices 3 on even ranks and 4 on odd ones (whole 5), but group
    (0, 1) 30 and 40 at step 11 and 0.3 and 0.4 at step 4, group (2, 3) 6 and 8 at step 23 and 0.6 and 0.8 at step
    17; rank 1 never wrote step 7."""
    marks = {(0, 11): 10.0, (0, 4): 0.1, (1, 23): 2.0, (1, 17): 0.2}
    return records(range(30), [(0, 1), (2, 3)], lambda g, r, s: (3.0, 4.0)[r % 2] * marks.get((g, s), 1.0),
                   missing={(1, 7)})


def worked_apart(built, members, steps):
    """The whole values and the range of one group over `steps`, from the ranks' own values: the root of the sum of
    their squares at six significant digits, and the minimum, maximum (first steps), median, first and last."""
    held = [{row["step"]: row["grad_norms"]["w"] for row in built[rank]} for rank in members]
    every = sorted(set.intersection(*(set(h) for h in held)))
    whole = {s: math.sqrt(sum(h[s] ** 2 for h in held)) for s in every}
    six = lambda v: float(f"{v:.6g}")  # noqa: E731
    low, high = min(whole.values()), max(whole.values())
    ordered = sorted(whole.values())
    middle = (ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) / 2
    return ([six(whole[s]) for s in steps], {str(rank): [six(h[s]) for s in steps] for rank, h in zip(members, held)},
            {"recorded": len(every), "min": six(low), "min_step": next(s for s in every if whole[s] == low),
             "max": six(high), "max_step": next(s for s in every if whole[s] == high), "median": six(middle),
             "first": six(whole[every[0]]), "last": six(whole[every[-1]])})


def holds_the_worked_figures(reply, built):
    """Group (0, 1) holds 29 steps (no 7): its maximum at 11 is position 10, its minimum at 4 position 4, the ends 0
    and 28, the grid round(28/3) = 9 and round(56/3) = 19: steps 0, 4, 10, 11, 20, 29, one in ceil(29/6) = 5. Group
    (2, 3) holds 30: maximum 23, minimum 17, ends 0 and 29, grid round(29/3) = 10 and round(58/3) = 19: steps 0, 10,
    17, 19, 23, 29, one in 5."""
    expected = {(0, 1): [0, 4, 10, 11, 20, 29], (2, 3): [0, 10, 17, 19, 23, 29]}
    assert reply["stride"] == 5 and [g["ranks"] for g in reply["groups"]] == [[0, 1], [2, 3]]
    for group in reply["groups"]:
        steps = expected[tuple(group["ranks"])]
        values, by_rank, over_range = worked_apart(built, group["ranks"], steps)
        assert group["steps"] == steps and group["points"] == 6
        assert group["values"]["grad_norm"] == values and group["by_rank"] == by_rank
        assert group["over_range"]["grad_norm"] == over_range
        assert group["thinning"]["stride"] == 5 and group["thinning"]["pinned_extrema_steps"] == sorted(
            [over_range["min_step"], over_range["max_step"]])
    assert [(n["why"], n["ranks"], n["step"]) for n in reply["not_checked"]] == [("no_record", [1], 7)]


def test_a_whole_series_over_a_store_the_server_wrote_on_the_line_and_from_its_records_folder(tmp_path):
    """The four ranks' records written to the server's records folder, stored by the program, then the whole series
    of the store's run folder through `call_tool` at the margins 256 and 512, strict JSON, against figures worked
    from the ranks' own values; and the same run read from its records folder gives the same answer."""
    from _judge_harness import HAS_BINARY, HAS_PYARROW

    if not HAS_PYARROW:
        pytest.skip("pyarrow is not installed")
    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    from test_judge_cross_and_bad_parts import RUN, Server, _wait
    from test_judge_worker import _write

    built = store_ranks()
    for rows in built.values():
        for row in rows:
            row["run_id"] = RUN
    server = Server(tmp_path)
    try:
        for rank, rows in built.items():
            _write(server.records, RUN, rank, rows)
        server.start()
        _wait(lambda: all(server.stored_through(rank, 29) for rank in range(4)), "every rank stored")
        run = server.store / "runs" / RUN
        answers = []
        for route in (256, 512):
            reply = mcp_server.call_tool(mcp_server.Source(run), 1, {"name": "get_series", "arguments": {
                "name": "w", "whole": True, "max_points": 6}}, route)
            assert len(mcp_server._line(reply)) + 1 + route <= mcp_server.MAX_ANSWER_BYTES
            text = reply["result"]["content"][0]["text"]
            answers.append(json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} is not JSON")))
        holds_the_worked_figures(answers[0], built)
        assert answers[0] == answers[1]
        assert ask(mcp_server.Source(server.records), {"name": "w", "whole": True, "max_points": 6}, 512) == answers[0]
        own = ask(mcp_server.Source(run), {"name": "w", "rank": 0}, 512)
        assert own["steps"] == list(range(30))
        assert own["values"]["grad_norm"] == [30.0 if s == 11 else 0.3 if s == 4 else 3.0 for s in range(30)]
    finally:
        server.stop()


def test_a_whole_series_over_the_servers_standard_input_and_output(tmp_path):
    from test_mcp_server import Client

    source = folder(tmp_path / "run", store_ranks())
    (tmp_path / "cwd").mkdir()
    client = Client(source, cwd=tmp_path / "cwd", log=tmp_path / "server.log")
    try:
        client.initialize()
        answer = client.call("get_series", name="w", whole=True, max_points=6)
        holds_the_worked_figures(answer, store_ranks())
        assert answer == ask(mcp_server.Source(source), {"name": "w", "whole": True, "max_points": 6})
        assert client.close() == 0
    finally:
        client.kill()
