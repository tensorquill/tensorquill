"""A slice norm that is not finite is a value of the whole norm, not a value missing, in every reader of a whole value.

The sink writes a NaN or an infinity as the string "nan", "inf" or "-inf" (`sink._finite`), and a record a reader is
handed by hand can hold the float itself; both read the same. The whole norm of a parameter one of whose slices is not
finite is not finite: "nan" when a slice is NaN, otherwise "inf"; each rank's value under `by_rank` is as it recorded
it, and the group's total is not finite in the same way. No entry says a rank recorded no norm for it, and nothing
the module returns holds a float that strict JSON refuses.

Every case is written by the real sink (`sink.JsonlSink`) to a folder every rank writes to, but the float rows
and the rows of a block put in place of one too large, and one
case has the server program store them (skipped without the program or pyarrow). The layout: rank 0 holds 8 of w's 12
elements and rank 1 the other 4; their slices' gradient norms are 3 and 4 (whole 5) and b, not sharded, is 2 on each,
so the total is sqrt(25 + 4) = sqrt(29) and rank 0's own total is sqrt(13). At the last step, step 3, rank 1's slice
of w and its own total are the value the case plants. Every expected value is worked from that by hand.

Deliberate breaks, each made on the code of Dec 25, 2026 and taken out again, run on this file, `test_whole_norms.py`
and `test_mcp_whole_series_groups.py` with the program (macOS, CPU, Python 3.12): the sink's string read as no value
again fails 32 (every test here on the sink's records, and the sink's row of the lookup-call test); a float that is not
finite left in what the module returns fails 5 (the three float rows and the two rows of an integer too large for a
float); the total not made beside a value that is not finite fails 29; the total's squares taken of the string fails
34; a weight check whose one norm is NaN read as no check fails the window test; an integer too large for a float
raising again fails its two rows; the MCP tool's whole series dropping a point whose whole value is the string fails
8 (the three rows of the series test, the store test, the two integer rows and both rows of the lookup-call test).
Those of a rank held out of the whole fail tests of `test_whole_norms.py`: its step entries said to be of another
start again fails 4 (the not-labelled test and the three rows of the held-out test); `not_labelled` taken out of the
reasons of a missing rank, which gives the judge's block a step with nothing in it, fails 2; `label_not_read` and
`launch_unknown` taken out of them fails the other 2.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_whole, mcp_server
from tensorquill.sink import JsonlSink

LAUNCH = "a" * 32
RUN = "r"
NAN, INF = float("nan"), float("inf")
BAD = pytest.mark.parametrize("bad, marker, whole", [(NAN, "nan", "nan"), (INF, "inf", "inf"), (-INF, "-inf", "inf")],
                              ids=["nan", "inf", "minus-inf"])
"""The value planted, the sink's string for it (each rank's value is as recorded), and the whole norm it makes."""


def rows(rank: int, steps=range(4), *, w=None, b=None, weights=None, run=RUN, at=3):
    """One rank's records; `w`, `b` (rank 1's slice of w, rank 0's b) replace the value at step `at`, and `weights`
    maps a step to this rank's weight norms."""
    out = []
    for step in steps:
        slice_ = (3.0, 4.0)[rank] if not (step == at and w is not None and rank == 1) else w
        unsharded = 2.0 if not (step == at and b is not None and rank == 0) else b
        norms = {} if slice_ is ... else {"w": slice_}
        norms["b"] = unsharded
        row = {"schema_version": 1, "run_id": run, "rank": rank, "attempt": 100 + rank, "step": step,
               "ts": 1000.0 + step, "loss": 1.0, "grad_norms": norms,
               "grad_norm": math.sqrt(sum(v * v for v in norms.values()))}
        if weights and step in weights:
            row["weight_norms"] = dict(weights[step])
        if step == steps[0]:
            row["slices"] = {"v": 1, "launch": LAUNCH,
                             "params": {"w": {"local": (8, 4)[rank], "whole": 12, "ranks": [0, 1]}}}
        out.append(row)
    return out


def written(folder: Path, by_rank: dict[int, list[dict]], run: str = RUN) -> Path:
    """The records as each rank's sink writes them in a folder they share: `<run>.rank<N>.jsonl`."""
    folder.mkdir(parents=True, exist_ok=True)
    for rank, records in by_rank.items():
        sink = JsonlSink(folder / f"{run}.rank{rank}.jsonl")
        sink.write(records)
        sink.close()
    return folder


def strict(value) -> None:
    json.dumps(value, allow_nan=False)


def at(found, step):
    entry = next(e for e in found["steps"] if e["step"] == step)
    return entry, entry["groups"][0]


# --- The combination ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("scale", [1e200, 2.75e153, 1e-200], ids=["square-overflows", "sum-overflows", "tiny"])
def test_representable_whole_norms_survive_the_scale_of_their_squares(tmp_path, scale):
    """Slices of 3 and 4 make 5. The unsharded 12 counts once, so the total is 13, all at the same scale."""
    built = {}
    for rank, part in enumerate((3 * scale, 4 * scale)):
        row, = rows(rank, steps=[0])
        row.update(grad_norms={"w": part, "b": 12 * scale}, weight_norms={"w": part},
                   grad_norm=math.sqrt((3 + rank) ** 2 + 12 ** 2) * scale)
        built[rank] = [row]
    folder = written(tmp_path / "run", built)
    found = evidence_whole.whole_norms(folder)
    strict(found)
    entry, group = at(found, 0)
    assert entry["not_checked"] == []
    for stat in ("grad_norm", "weight_norm"):
        value = group["params"]["w"][stat]
        assert value["whole"] == pytest.approx(5 * scale, rel=1e-14, abs=0)
        assert value["by_rank"] == {"0": 3 * scale, "1": 4 * scale}
    assert group["grad_norm"]["whole"] == pytest.approx(13 * scale, rel=1e-14, abs=0)
    block = ev.all_ranks_evidence(folder)["whole_norms"]
    assert block["groups"][0]["grad_norm"] == group["grad_norm"]


def test_a_whole_norm_too_large_for_a_float_is_an_infinity_in_strict_json():
    built = {rank: rows(rank, steps=[0]) for rank in (0, 1)}
    for records in built.values():
        records[0].update(grad_norms={"w": 1.5e308}, grad_norm=1.5e308)
    found = evidence_whole.whole_series(built)
    strict(found)
    entry, group = at(found, 0)
    assert entry["not_checked"] == []
    assert group["params"]["w"]["grad_norm"]["whole"] == group["grad_norm"]["whole"] == "inf"


@BAD
def test_a_slice_norm_that_is_not_finite_makes_the_whole_and_the_total_not_finite_with_nothing_said_missing(
        tmp_path, bad, marker, whole):
    folder = written(tmp_path / "run", {0: rows(0), 1: rows(1, w=bad)})
    assert marker in (folder / "r.rank1.jsonl").read_text().splitlines()[3]
    found = evidence_whole.whole_norms(folder)
    strict(found)
    entry, group = at(found, 3)
    assert entry["not_checked"] == []
    assert group["params"]["w"]["grad_norm"] == {"whole": whole, "by_rank": {"0": 3.0, "1": marker}, "slice": True}
    assert group["grad_norm"] == {"whole": whole, "by_rank": {"0": math.sqrt(13), "1": whole}, "slice": True,
                                  "unsharded_from_rank": 0}
    _, before = at(found, 2)
    assert before["params"]["w"]["grad_norm"]["whole"] == 5.0 and before["grad_norm"]["whole"] == math.sqrt(29)


@BAD
def test_a_float_that_is_not_finite_in_a_record_reads_as_the_sinks_string_and_nothing_returned_holds_one(
        bad, marker, whole):
    by_rank = {0: rows(0), 1: rows(1, w=bad)}
    found = evidence_whole.whole_series(by_rank)
    strict(found)
    _, group = at(found, 3)
    assert group["params"]["w"]["grad_norm"] == {"whole": whole, "by_rank": {"0": 3.0, "1": marker}, "slice": True}
    assert group["grad_norm"]["whole"] == whole and group["grad_norm"]["by_rank"]["1"] == whole
    held = {rank: evidence_whole.RankSlices(rank) for rank in by_rank}
    for rank, records in by_rank.items():
        held[rank].feed(records)
    block = evidence_whole.newest_whole(held)
    strict(block)
    assert block["groups"][0]["step"] == 3 and block["groups"][0]["grad_norm"]["whole"] == whole


def test_a_nan_on_one_rank_and_an_infinity_on_the_other_make_a_nan(tmp_path):
    by_rank = {0: rows(0), 1: rows(1, w=INF)}
    by_rank[0][3]["grad_norms"]["w"] = NAN
    _, group = at(evidence_whole.whole_norms(written(tmp_path / "run", by_rank)), 3)
    assert group["params"]["w"]["grad_norm"] == {"whole": "nan", "by_rank": {"0": "nan", "1": "inf"}, "slice": True}
    assert group["grad_norm"]["whole"] == "nan"


def test_every_ranks_slice_not_finite_is_a_value_and_never_a_parameter_with_no_gradient(tmp_path):
    """Read as no value on every rank, w was left out as a parameter no rank has a gradient of, and the total made of
    b alone: 2, a finite number where the gradient is NaN."""
    by_rank = {0: rows(0), 1: rows(1, w=NAN)}
    by_rank[0][3]["grad_norms"]["w"] = NAN
    entry, group = at(evidence_whole.whole_norms(written(tmp_path / "run", by_rank)), 3)
    assert entry["not_checked"] == []
    assert group["params"]["w"]["grad_norm"] == {"whole": "nan", "by_rank": {"0": "nan", "1": "nan"}, "slice": True}
    assert group["grad_norm"]["whole"] == "nan"


def test_a_rank_with_no_value_is_still_named_where_the_other_ranks_value_is_not_finite(tmp_path):
    """Rank 0's slice is NaN and rank 1 recorded no norm for its slice: rank 1 alone is named, and the total, which
    needs w, is not made, as at a step whose other values are finite."""
    by_rank = {0: rows(0), 1: rows(1, w=...)}
    by_rank[0][3]["grad_norms"]["w"] = NAN
    entry, group = at(evidence_whole.whole_norms(written(tmp_path / "run", by_rank)), 3)
    assert [(e["why"], e["ranks"], e.get("parameters")) for e in entry["not_checked"]] == [
        ("grads_not_read", [1], ["w"]), ("total_not_combined", [0, 1], None)]
    assert entry["not_checked"][0]["reason"] == ("rank 1 recorded no gradient norm for its non-empty slice of these"
                                                 " parameters, so their whole gradient norms and the total are not"
                                                 " combined")
    assert group["params"] == {} and "grad_norm" not in group


@BAD
def test_an_unsharded_norm_that_is_not_finite_makes_the_total_not_finite(tmp_path, bad, marker, whole):
    entry, group = at(evidence_whole.whole_norms(written(tmp_path / "run", {0: rows(0, b=bad), 1: rows(1)})), 3)
    assert entry["not_checked"] == []
    assert group["params"]["w"]["grad_norm"]["whole"] == 5.0
    assert group["grad_norm"] == {"whole": whole, "by_rank": {"0": "nan" if marker == "nan" else "inf",
                                                              "1": math.sqrt(20)}, "slice": True,
                                  "unsharded_from_rank": 0}


@BAD
def test_a_weight_slice_norm_that_is_not_finite_makes_the_whole_weight_norm_not_finite(tmp_path, bad, marker, whole):
    weights = {1: {"w": 6.0, "b": 1.0}}
    by_rank = {0: rows(0, weights=weights), 1: rows(1, weights={1: {"w": bad, "b": 1.0}})}
    found = evidence_whole.whole_norms(written(tmp_path / "run", by_rank))
    strict(found)
    entry, group = at(found, 1)
    assert entry["not_checked"] == []
    assert group["params"]["w"]["weight_norm"] == {"whole": whole, "by_rank": {"0": 6.0, "1": marker}, "slice": True}


def test_a_weight_check_that_read_only_norms_that_are_not_finite_ends_an_earlier_refusal_that_left_the_window(
        tmp_path):
    """Rank 1 refused its slice of w at step 0; at step 1 both ranks checked their weights, and the one norm rank 1
    recorded, its slice's, was NaN; then the window moved past both. The check at step 1 was made by every rank, so the refusal at step 0 is over and not
    listed; read as no check, the refusal stayed in the block as if no rank had checked since."""
    steps = range(evidence_whole.STEPS_HELD + 10)
    by_rank = {0: rows(0, steps, weights={0: {"w": 6.0, "b": 1.0}, 1: {"w": 6.0, "b": 1.0}}),
               1: rows(1, steps, weights={0: {"b": 1.0}, 1: {"w": NAN}})}
    by_rank[1][0]["weights_not_read"] = {"w": "made unreadable by the test"}
    block = ev.all_ranks_evidence(written(tmp_path / "run", by_rank))["whole_norms"]
    assert block["groups"][0]["step"] == steps[-1]
    assert block["not_checked"] == [] and "weights" not in block["groups"][0]


@pytest.mark.parametrize("sign, marker", [(1, "inf"), (-1, "-inf")], ids=["plus", "minus"])
def test_an_integer_too_large_for_a_float_reads_as_the_infinity_of_its_sign_in_every_reader(tmp_path, sign, marker):
    """The sink writes an integer as it is, 10**400 among them, and no float holds it: it reads as a float parser reads
    1e400, the infinity of its sign, so the whole is "inf" and the rank's value the sink's string for that infinity."""
    import os
    import subprocess
    import sys

    big = 10 ** 400
    second = rows(1, w=INF)
    second[3]["grad_norms"]["w"], second[3]["grad_norm"] = sign * big, big
    folder = written(tmp_path / "run", {0: rows(0), 1: second})
    found = evidence_whole.whole_norms(folder)
    entry, group = at(found, 3)
    assert entry["not_checked"] == []
    assert group["params"]["w"]["grad_norm"] == {"whole": "inf", "by_rank": {"0": 3.0, "1": marker}, "slice": True}
    assert group["grad_norm"] == {"whole": "inf", "by_rank": {"0": math.sqrt(13), "1": "inf"}, "slice": True,
                                  "unsharded_from_rank": 0}
    block = ev.all_ranks_evidence(folder)["whole_norms"]
    assert block["groups"][0]["params"]["w"]["grad_norm"]["by_rank"] == {"0": 3.0, "1": marker}
    series = mcp_server.get_series(mcp_server.Source(folder), {"name": "w", "whole": True})
    (one,) = series["groups"]
    assert one["values"]["grad_norm"] == [5.0, 5.0, 5.0, "inf"] and one["by_rank"]["1"][3] == marker
    assert one["over_range"]["grad_norm"]["not_finite"] == 1
    for value in (found, block, series):
        strict(value)
        assert str(big) not in json.dumps(value)
    done = subprocess.run([sys.executable, "-m", "tensorquill", str(folder), "--rank", "all", "-o",
                           str(tmp_path / "all.json")], capture_output=True, text=True, cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "Whole norms (ranks 0, 1, slices combined): step 3, whole gradient norm inf, 1 sharded parameters" in done.stdout


# --- The readers --------------------------------------------------------------------------------------------------

@BAD
def test_the_all_ranks_view_its_block_and_its_lines_show_the_marker(tmp_path, bad, marker, whole):
    folder = written(tmp_path / "run", {0: rows(0), 1: rows(1, w=bad)})
    view = ev.all_ranks_evidence(folder)
    block = view["whole_norms"]
    strict(view)
    (group,) = block["groups"]
    assert group["step"] == 3 and block["not_checked"] == []
    assert group["params"] == {"w": {"grad_norm": {"whole": whole, "by_rank": {"0": 3.0, "1": marker}, "slice": True}}}
    assert group["grad_norm"] == {"whole": whole, "by_rank": {"0": math.sqrt(13), "1": whole}, "slice": True,
                                  "unsharded_from_rank": 0}
    assert evidence_whole.whole_lines(view) == [
        f"Whole norms (ranks 0, 1, slices combined): step 3, whole gradient norm {whole}, 1 sharded parameters; each"
        " rank's own norms are over its slices"]
    assert evidence_whole.whole_lines(view)[0] in ev.incident_summary(view)
    assert mcp_server.get_all_ranks_status(mcp_server.Source(folder), {})["whole_norms"] == block


@BAD
def test_the_status_block_bounded_keeps_the_marker_where_the_ranks_values_are_left_out(monkeypatch, tmp_path, bad,
                                                                                        marker, whole):
    monkeypatch.setattr(evidence_whole, "BY_RANK_MOST", 1)
    block = ev.all_ranks_evidence(written(tmp_path / "run", {0: rows(0), 1: rows(1, w=bad)}))["whole_norms"]
    (group,) = block["groups"]
    assert group["by_rank_omitted"] is True
    assert group["params"] == {"w": {"grad_norm": {"whole": whole, "slice": True}}}
    assert group["grad_norm"]["whole"] == whole


@BAD
def test_the_block_put_in_place_of_one_too_large_holds_no_value(bad, marker, whole):
    by_rank = {0: rows(0), 1: rows(1, w=bad)}
    held = {rank: evidence_whole.RankSlices(rank) for rank in by_rank}
    for rank, records in by_rank.items():
        held[rank].feed(records)
    block = evidence_whole.newest_whole(held)
    sent = evidence_whole.not_sent(block)
    strict(sent)
    assert sent["groups"] == [] and [e["why"] for e in sent["not_checked"]] == ["not_sent"]
    assert sent["not_checked"][0]["ranks"] == [0, 1]


@BAD
def test_the_all_ranks_command_prints_and_writes_the_marker(tmp_path, bad, marker, whole):
    import os
    import subprocess
    import sys

    folder = written(tmp_path / "run", {0: rows(0), 1: rows(1, w=bad)})
    done = subprocess.run([sys.executable, "-m", "tensorquill", str(folder), "--rank", "all", "-o",
                           str(tmp_path / "all.json")], capture_output=True, text=True, cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, timeout=120)
    assert done.returncode == 0, done.stderr
    assert (f"Whole norms (ranks 0, 1, slices combined): step 3, whole gradient norm {whole}, 1 sharded parameters"
            in done.stdout)
    assert "recorded no gradient norm" not in done.stdout and "Whole norms not checked" not in done.stdout
    group = json.loads((tmp_path / "all.json").read_text())["whole_norms"]["groups"][0]
    assert group["params"]["w"]["grad_norm"]["by_rank"] == {"0": 3.0, "1": marker}
    assert group["grad_norm"]["whole"] == whole


@BAD
def test_the_watch_of_every_rank_writes_the_marker(tmp_path, bad, marker, whole):
    folder = written(tmp_path / "run", {0: rows(0), 1: rows(1, w=bad)})
    path = ev.watch(folder, tmp_path / "all.json", rank="all", polls=1, interval=0.01)
    block = json.loads(Path(path).read_text())["whole_norms"]
    assert block["not_checked"] == []
    assert block["groups"][0]["params"]["w"]["grad_norm"] == {"whole": whole, "by_rank": {"0": 3.0, "1": marker},
                                                              "slice": True}


@BAD
def test_the_whole_series_shows_the_marker_counts_it_over_the_range_and_keeps_it_when_thinned(tmp_path, bad, marker,
                                                                                            whole):
    source = mcp_server.Source(written(tmp_path / "run", {0: rows(0), 1: rows(1, w=bad)}))
    series = mcp_server.get_series(source, {"name": "w", "whole": True})
    strict(series)
    (group,) = series["groups"]
    assert series["not_checked"] == []
    assert group["steps"] == [0, 1, 2, 3]
    assert group["values"]["grad_norm"] == [5.0, 5.0, 5.0, whole]
    assert group["by_rank"] == {"0": [3.0] * 4, "1": [4.0, 4.0, 4.0, marker]}
    assert group["over_range"]["grad_norm"] == {"recorded": 4, "min": 5.0, "min_step": 0, "max": 5.0, "max_step": 0,
                                                "median": 5.0, "first": 5.0, "last": 5.0, "not_finite": 1,
                                                "first_not_finite_step": 3}
    thinned = mcp_server.get_series(source, {"name": "w", "whole": True, "max_points": 1})["groups"][0]
    assert thinned["steps"] == [3] and thinned["values"]["grad_norm"] == [whole]
    assert thinned["thinning"]["pinned_extrema_steps"] == [3]
    total = mcp_server.get_series(source, {"name": "grad_norm", "whole": True})["groups"][0]
    assert total["values"]["grad_norm"] == [5.38516] * 3 + [whole]
    assert total["by_rank"]["1"][3] == whole and total["over_range"]["grad_norm"]["first_not_finite_step"] == 3


# --- Through the server ---------------------------------------------------------------------------------------------

def test_a_block_holding_the_marker_is_taken_in_stored_and_read_back_by_every_reader_of_the_store(tmp_path):
    from _judge_harness import HAS_BINARY, HAS_PYARROW

    if not HAS_PYARROW:
        pytest.skip("pyarrow is not installed")
    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    from test_judge_cross_and_bad_parts import RUN as STORED, Server, _looks, _wait

    server = Server(tmp_path)
    try:
        second = rows(1, range(5), w=NAN, run=STORED, at=2)
        second[4]["grad_norms"]["w"] = second[4]["grad_norm"] = INF
        written(server.records, {0: rows(0, range(5), run=STORED), 1: second}, run=STORED)
        server.start()
        _wait(lambda: server.stored_through(0, 4) and server.stored_through(1, 4), "both ranks stored")
        judge = server.judge()
        _looks(judge, lambda: ((server.status().get("replica") or {}).get("whole_norms") or {"groups": [{}]})[
            "groups"][0].get("step") == 4, "the whole values at step 4")
        block = server.status()["replica"]["whole_norms"]
        (group,) = block["groups"]
        assert block["not_checked"] == []
        assert group["params"]["w"]["grad_norm"] == {"whole": "inf", "by_rank": {"0": 3.0, "1": "inf"}, "slice": True}
        assert group["grad_norm"]["whole"] == "inf" and group["grad_norm"]["by_rank"]["1"] == "inf"

        run = server.store / "runs" / STORED
        view = ev.all_ranks_evidence(run)
        assert view["whole_norms"] == block
        assert ("Whole norms (ranks 0, 1, slices combined): step 4, whole gradient norm inf, 1 sharded parameters"
                in ev.incident_summary(view))
        assert mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["whole_norms"] == block
        series = mcp_server.get_series(mcp_server.Source(run), {"name": "w", "whole": True})
        (one,) = series["groups"]
        assert series["not_checked"] == [] and one["steps"] == [0, 1, 2, 3, 4]
        assert one["values"]["grad_norm"] == [5.0, 5.0, "nan", 5.0, "inf"]
        assert one["by_rank"]["1"] == [4.0, 4.0, "nan", 4.0, "inf"]
        assert one["over_range"]["grad_norm"]["not_finite"] == 2
        assert one["over_range"]["grad_norm"]["first_not_finite_step"] == 2
        strict(series)
    finally:
        server.stop()
