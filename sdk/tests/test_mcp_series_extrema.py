"""A thinned series keeps each column's first value that is not a finite number, first integer too large for a
float, maximum and minimum, then both ends, then points spread evenly (`round(j * (N - 1) / (b + 1))`), then the
midpoint of the largest gap until exactly the cap is filled; and it says which extrema it shows, which it left out
and a call that reads the steps around each.

Every expected value below is worked out from what the case plants, never read from the code. The named case: of
50,001 steps with the minimum at 0 and the maximum at 12480, six points are 0 (minimum and start), 12480
(maximum), 12500, 25000 and 37500 (`round(j * 50000 / 4)` for j = 1, 2, 3) and 50000 (end), stride ceil(50001 / 6)
= 8334. Each case is asked of the sampler alone, of `get_series`, and of `call_tool` at the margins 256 and 512 the
MCP SDK's envelope can add; the named cases once more over the server's standard input and output.
"""
from __future__ import annotations

import copy
import json

import pytest

from tensorquill import mcp_series, mcp_server

from test_mcp_server import Client

LAYER = "blocks.22.mlp.down_proj"
N = 50_001


def _write(path, rows, layer=LAYER):
    """`rows` is a list of (step, attempt, {stat: value}) for the one layer, written in that order."""
    with open(path, "w", encoding="utf-8") as out:
        for step, attempt, stats in rows:
            out.write(json.dumps({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": step,
                                  "layers": {layer: stats}}) + "\n")
    return path


def _planted(high: int, nan: int | None = None) -> list[float | str]:
    """50,001 values of 14.0, the minimum 4.12 at step 0, the maximum 184.2 at `high`, "nan" at `nan`."""
    values: list[float | str] = [14.0] * N
    values[0] = 4.12
    values[high] = 184.2
    if nan is not None:
        values[nan] = "nan"
    return values


@pytest.fixture(scope="module")
def captures(tmp_path_factory):
    folder = tmp_path_factory.mktemp("extrema")
    made = {}
    for label, high, nan in (("six", 12_480, None), ("grid", 12_500, None), ("nan", 12_480, 25_001)):
        made[label] = _write(folder / f"{label}.rank0.jsonl",
                             [(step, 1, {"abs_max": value}) for step, value in enumerate(_planted(high, nan))])
    return made


def _ask(capture, arguments, route):
    """The answer of `get_series` asked directly (`route` None) or through `call_tool` at margin `route`, whose
    whole line with its newline and margin must hold to the cap and must not have been cut."""
    if route is None:
        return mcp_series.get_series(mcp_server.Source(capture), arguments)
    reply = mcp_server.call_tool(mcp_server.Source(capture), 1, {"name": "get_series", "arguments": arguments}, route)
    assert reply["result"]["isError"] is False, reply["result"]["content"][0]["text"]
    assert len(mcp_server._line(reply)) + 1 + route <= mcp_server.MAX_ANSWER_BYTES
    answer = json.loads(reply["result"]["content"][0]["text"])
    assert "truncated" not in answer
    return answer


def _call(start: int, end: int, **more) -> dict:
    return {"tool": "get_series", "arguments": {"name": LAYER, "kind": "layer", "stat": "abs_max", "start": start,
                                                "end": end, "rank": 0, **more}}


def _aligned(answer):
    assert answer["points"] == len(answer["steps"]) and all(len(v) == answer["points"] for v in answer["values"].values())


ROUTES = pytest.mark.parametrize("route", [None, 256, 512], ids=["direct", "margin256", "margin512"])


# --- The sampler alone ------------------------------------------------------------------------------------------


def _rows(values):
    return [(step, {"abs_max": value}) for step, value in enumerate(values)]


def test_the_sampler_gives_the_six_points_of_fifty_thousand_and_one_steps():
    found = mcp_series._anchors(_rows(_planted(12_480)), ["abs_max"])
    assert found == [12_480, 0]  # the maximum's tier comes before the minimum's
    assert mcp_series._select(N, found, 6) == ([0, 12_480, 12_500, 25_000, 37_500, 50_000], [12_480, 0], [])


def test_the_sampler_backfills_a_collision_at_the_leftmost_largest_gap():
    # The maximum at 12500 is the first grid index: five chosen, four gaps of 12500, the leftmost (0, 12500) split.
    found = mcp_series._anchors(_rows(_planted(12_500)), ["abs_max"])
    assert mcp_series._select(N, found, 6)[0] == [0, 6_250, 12_500, 25_000, 37_500, 50_000]


def test_the_sampler_keeps_the_spike_the_nan_and_both_ends_in_two_hundred_points():
    found = mcp_series._anchors(_rows(_planted(12_480, 25_001)), ["abs_max"])
    assert found == [25_001, 12_480, 0]
    shown, pinned, omitted = mcp_series._select(N, found, 200)
    assert len(shown) == len(set(shown)) == 200 and shown == sorted(shown)
    assert {0, 12_480, 25_001, 50_000} <= set(shown) and (pinned, omitted) == ([25_001, 12_480, 0], [])
    # Two ends and three anchors leave 196 for the grid, round(j * 50000 / 197): j = 49 is 12436.55, so 12437.
    assert 12_437 in shown and 25_127 in shown


def test_the_sampler_at_two_points_leaves_out_the_minimum_at_zero():
    found = mcp_series._anchors(_rows(_planted(12_480, 25_001)), ["abs_max"])
    assert mcp_series._select(N, found, 2) == ([12_480, 25_001], [25_001, 12_480], [0])


def test_the_grid_rounds_a_half_to_the_even_number():
    # 3 * 4 / 8 = 1.5 rounds to 2; 5 * 4 / 8 = 2.5 rounds to 2; 7 * 4 / 8 = 3.5 rounds to 4.
    assert [mcp_series._grid(j, 5, 7) for j in (3, 5, 7)] == [2, 2, 4]


# --- The named cases through get_series and call_tool -----------------------------------------------------------


@ROUTES
def test_six_points_of_fifty_thousand_and_one_steps(captures, route):
    answer = _ask(captures["six"], {"name": LAYER, "kind": "layer", "stat": "abs_max", "max_points": 6}, route)
    assert answer["steps"] == [0, 12_480, 12_500, 25_000, 37_500, 50_000]
    assert answer["values"] == {"abs_max": [4.12, 184.2, 14.0, 14.0, 14.0, 14.0]}
    assert (answer["stride"], answer["points"]) == (8_334, 6)
    assert answer["thinning"] == {
        "thinned": True, "stride": 8_334, "recorded_points": N, "returned_points": 6, "max_points": 6,
        "pinned_extrema_steps": [0, 12_480], "extrema_omitted_from_points": [],
        "exact_lookup_calls": [_call(12_460, 12_500), _call(0, 20)],
    }
    assert answer["over_range"]["abs_max"]["max_step"] == 12_480 and answer["over_range"]["abs_max"]["min_step"] == 0
    assert answer["note"].startswith("6 of the 50001 recorded points in the range are shown, about one in 8334:")


@ROUTES
def test_a_maximum_on_the_grid_is_backfilled(captures, route):
    answer = _ask(captures["grid"], {"name": LAYER, "stat": "abs_max", "max_points": 6}, route)
    assert answer["steps"] == [0, 6_250, 12_500, 25_000, 37_500, 50_000]
    assert answer["values"]["abs_max"] == [4.12, 14.0, 184.2, 14.0, 14.0, 14.0]
    assert answer["thinning"]["pinned_extrema_steps"] == [0, 12_500]


@ROUTES
def test_two_hundred_points_keep_a_spike_and_a_nan(captures, route):
    answer = _ask(captures["nan"], {"name": LAYER}, route)
    _aligned(answer)
    assert (answer["points"], answer["stride"]) == (200, 251)  # ceil(50001 / 200)
    assert {0, 12_480, 25_001, 50_000} <= set(answer["steps"]) and answer["steps"] == sorted(answer["steps"])
    shown = dict(zip(answer["steps"], answer["values"]["abs_max"]))
    assert (shown[0], shown[12_480], shown[25_001]) == (4.12, 184.2, "nan")
    assert answer["thinning"]["pinned_extrema_steps"] == [0, 12_480, 25_001]
    assert answer["thinning"]["extrema_omitted_from_points"] == []


@ROUTES
def test_a_two_point_limit_leaves_out_the_minimum_and_a_call_reads_it(captures, route):
    answer = _ask(captures["nan"], {"name": LAYER, "max_points": 2}, route)
    assert answer["steps"] == [12_480, 25_001] and answer["values"] == {"abs_max": [184.2, "nan"]}
    assert answer["thinning"]["pinned_extrema_steps"] == [12_480, 25_001]
    assert answer["thinning"]["extrema_omitted_from_points"] == [0]
    calls = answer["thinning"]["exact_lookup_calls"]
    windows = [(c["arguments"]["start"], c["arguments"]["end"]) for c in calls]
    assert windows == [(24_981, 25_021), (12_460, 12_500), (0, 20)]
    assert all(c["arguments"] == {"name": LAYER, "kind": "layer", "start": s, "end": e, "rank": 0}
               for c, (s, e) in zip(calls, windows))
    looked = _ask(captures["nan"], calls[2]["arguments"], route)
    assert looked["steps"] == list(range(21)) and looked["stride"] == 1 and "thinning" not in looked
    assert looked["values"]["abs_max"][0] == answer["over_range"]["abs_max"]["min"] == 4.12


# --- Failure cases ---------------------------------------------------------------------------------------------


def test_a_single_step_comes_back_whole_and_at_zero_points_keeps_its_range_and_call(tmp_path):
    capture = _write(tmp_path / "one.rank0.jsonl", [(7, 1, {"abs_max": 2.5})])
    whole = _ask(capture, {"name": LAYER, "max_points": 1}, None)
    assert (whole["steps"], whole["stride"]) == ([7], 1) and "thinning" not in whole and "note" not in whole
    none = mcp_series.get_series(mcp_server.Source(capture), {"name": LAYER}, lambda reply: reply["points"] == 0)
    assert (none["points"], none["steps"], none["values"], none["stride"]) == (0, [], {"abs_max": []}, 1)
    assert none["thinning"]["extrema_omitted_from_points"] == [7] and none["thinning"]["pinned_extrema_steps"] == []
    assert none["thinning"]["exact_lookup_calls"] == [{"tool": "get_series", "arguments": {
        "name": LAYER, "kind": "layer", "start": 7, "end": 7, "rank": 0}}]
    assert none["over_range"]["abs_max"]["max"] == 2.5
    assert none["note"].startswith("None of the 1 recorded points in the range is shown: the first value")


def test_tied_extrema_pin_the_first_of_each(tmp_path):
    values = [1.0, 5.0, 0.0, 5.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    capture = _write(tmp_path / "t.rank0.jsonl", [(s, 1, {"abs_max": v}) for s, v in enumerate(values)])
    answer = _ask(capture, {"name": LAYER, "max_points": 2}, 256)
    assert answer["steps"] == [1, 2] and answer["thinning"]["extrema_omitted_from_points"] == []
    assert answer["note"].startswith("2 of the 10 recorded points in the range are shown, about one in 5:")


def test_several_columns_pin_tier_by_tier_each_step_once(tmp_path):
    a = [0.0, 9.0, 1.0, 1.0, 1.0, "inf", 1.0, 1.0]
    b = [5.0, 5.0, 5.0, 10 ** 400, 5.0, 5.0, 9.0, -1.0]
    c = [2.0, 9.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.5]
    capture = _write(tmp_path / "w.rank0.jsonl", [(s, 1, {"mean": a[s], "std": b[s], "abs_max": c[s]}) for s in range(8)])
    # Tier 1: mean's inf at 5. Tier 2: std's 10**400 at 3. Tier 3: maxima at 1, 6, 1. Tier 4: minima at 0, 7, 7.
    # So [5, 3, 1, 6, 0, 7]; four points pin the first four, and 0 and 7 are left out.
    answer = _ask(capture, {"name": LAYER, "max_points": 4}, 512)
    assert answer["steps"] == [1, 3, 5, 6]
    assert answer["thinning"]["pinned_extrema_steps"] == [1, 3, 5, 6]
    assert answer["thinning"]["extrema_omitted_from_points"] == [0, 7]
    assert answer["values"]["std"][1] == 10 ** 400 and answer["values"]["mean"][2] == "inf"
    # Every anchor's window is clipped to the range 0..7, so the six calls are one.
    assert answer["thinning"]["exact_lookup_calls"] == [{"tool": "get_series", "arguments": {
        "name": LAYER, "kind": "layer", "start": 0, "end": 7, "rank": 0}}]


def test_a_very_large_integer_is_pinned_as_too_large_not_as_the_maximum(tmp_path):
    values = [1.0, 2 ** 70, 10 ** 400, 3.0, 2.0]
    capture = _write(tmp_path / "l.rank0.jsonl", [(s, 1, {"abs_max": v}) for s, v in enumerate(values)])
    answer = _ask(capture, {"name": LAYER, "max_points": 2}, 256)
    # Tier 2: 10**400 at 2; tier 3: 2**70 (a float holds it) at 1; tier 4: 1.0 at 0, left out.
    assert answer["steps"] == [1, 2] and answer["thinning"]["extrema_omitted_from_points"] == [0]
    assert answer["values"]["abs_max"] == [2 ** 70, 10 ** 400]


def test_all_non_finite_pins_the_first_and_fills_the_rest(tmp_path):
    values = ["nan", "inf", "-inf", "nan", "nan"]
    capture = _write(tmp_path / "n.rank0.jsonl", [(s, 1, {"abs_max": v}) for s, v in enumerate(values)])
    answer = _ask(capture, {"name": LAYER, "max_points": 3}, 256)
    # Anchor 0; ends 0 (again) and 4; one grid point round(1 * 4 / 2) = 2.
    assert answer["steps"] == [0, 2, 4] and answer["values"]["abs_max"] == ["nan", "-inf", "nan"]
    assert answer["thinning"]["pinned_extrema_steps"] == [0] and "max" not in answer["over_range"]["abs_max"]


def test_sparse_columns_pin_only_points_that_hold_them(tmp_path):
    rows = [(s, 1, {"abs_max": 1.0, **({"mean": {2: 7.0, 4: 1.0}[s]} if s in (2, 4) else {})}) for s in range(8)]
    capture = _write(tmp_path / "s.rank0.jsonl", rows)
    answer = _ask(capture, {"name": LAYER, "stat": "mean", "max_points": 4}, 256)
    # mean is held at 2 and 4 only: its maximum 2 and minimum 4, then the ends 0 and 7.
    assert answer["steps"] == [0, 2, 4, 7] and answer["values"]["mean"] == [None, 7.0, 1.0, None]
    assert answer["over_range"]["mean"]["recorded"] == 2


@pytest.mark.parametrize("margin", [256, 512])
def test_eight_hundred_six_column_rows_are_thinned_to_fit_the_line(tmp_path, margin):
    stats = [f"c{k}" for k in range(6)]
    rows = [(s, 1, {c: -1.234567e-05 * (1 + (s % 7) + k) for k, c in enumerate(stats)}) for s in range(800)]
    rows[777][2]["c3"] = 9.87654e30
    capture = _write(tmp_path / "e.rank0.jsonl", rows)
    answer = _ask(capture, {"name": LAYER, "max_points": 1000}, margin)
    _aligned(answer)
    # 800 points do not fit: halved to 400, stride ceil(800 / 400) = 2, the planted maximum kept.
    assert (answer["points"], answer["stride"]) == (400, 2) and 777 in answer["steps"]
    assert answer["thinning"]["max_points"] == 1000 and answer["thinning"]["recorded_points"] == 800


def test_a_series_that_fits_only_without_a_margin_is_halved_with_one(tmp_path):
    """560 six-column rows, the layer's name made long enough that the whole answer's line measures between 256
    bytes and 50 bytes under the cap: whole at margin 0, halved to 280 points at the margins 256 and 512."""
    stats = [f"c{k}" for k in range(6)]
    rows = [(s, 1, {c: -1.234567e-05 * (1 + (s % 7) + k) for k, c in enumerate(stats)}) for s in range(560)]

    def line(name: str, margin: int):
        capture = _write(tmp_path / f"{len(name)}.rank0.jsonl", rows, layer=name)
        reply = mcp_server.call_tool(mcp_server.Source(capture), 1, {"name": "get_series", "arguments": {
            "name": name, "max_points": 1000}}, margin)
        return len(mcp_server._line(reply)) + 1, json.loads(reply["result"]["content"][0]["text"]), capture

    short, _, _ = line(LAYER, 0)
    name = LAYER + "x" * (mcp_server.MAX_ANSWER_BYTES - 100 - short)
    size, whole, capture = line(name, 0)
    assert mcp_server.MAX_ANSWER_BYTES - 256 < size <= mcp_server.MAX_ANSWER_BYTES - 50
    assert (whole["points"], whole["stride"]) == (560, 1) and "thinning" not in whole
    for margin in (256, 512):
        answer = _ask(capture, {"name": name, "max_points": 1000}, margin)
        _aligned(answer)
        assert (answer["points"], answer["stride"]) == (280, 2)


def test_a_series_that_fits_is_whole_and_no_call_changes_the_kept_series(captures):
    source = mcp_server.Source(captures["nan"])
    small = mcp_series.get_series(source, {"name": LAYER, "start": 100, "end": 299})
    assert (small["stride"], small["steps"]) == (1, list(range(100, 300))) and "thinning" not in small
    index = source.series_index(source.rank_records(None)[0])
    kept = copy.deepcopy([(key, series.rows) for key, series in index.series.items()])
    for cap in (1, 2, 6, 200, 1000):
        mcp_series.get_series(source, {"name": LAYER, "max_points": cap})
    mcp_series.get_series(source, {"name": LAYER}, lambda reply: reply["points"] == 0)
    assert [(key, series.rows) for key, series in index.series.items()] == kept


def test_a_reply_that_named_an_attempt_lists_each_step_once_and_its_calls_name_the_attempt(tmp_path):
    # Attempt 1 writes steps 0 to 39 and step 5 a second time; attempt 2 resumes from 30. At step 5 the first row
    # holds the maximum 9.0 and the second the minimum -9.0: 41 points, the anchors at positions 5 and 6.
    rows = [(s, 1, {"abs_max": 1.0}) for s in range(40)]
    rows[5] = (5, 1, {"abs_max": 9.0})
    rows.insert(6, (5, 1, {"abs_max": -9.0}))
    rows += [(s, 2, {"abs_max": 2.0}) for s in range(30, 60)]
    capture = _write(tmp_path / "a.rank0.jsonl", rows)
    four = _ask(capture, {"name": LAYER, "attempt": 1, "max_points": 4}, 256)
    assert four["steps"] == [0, 5, 5, 39] and four["values"]["abs_max"] == [1.0, 9.0, -9.0, 1.0]
    assert four["thinning"]["recorded_points"] == 41 and four["thinning"]["pinned_extrema_steps"] == [5]
    assert four["thinning"]["exact_lookup_calls"] == [{"tool": "get_series", "arguments": {
        "name": LAYER, "kind": "layer", "start": 0, "end": 25, "rank": 0, "attempt": 1}}]
    one = _ask(capture, {"name": LAYER, "attempt": 1, "max_points": 1}, 512)
    assert one["steps"] == [5] and one["values"]["abs_max"] == [9.0]
    assert one["thinning"]["pinned_extrema_steps"] == [5] and one["thinning"]["extrema_omitted_from_points"] == [5]
    assert one["note"].startswith("1 of the 41 recorded points in the range is shown, about one in 41:")
    looked = _ask(capture, one["thinning"]["exact_lookup_calls"][0]["arguments"], 512)
    assert looked["attempt"] == 1 and looked["steps"][5:7] == [5, 5] and looked["values"]["abs_max"][5:7] == [9.0, -9.0]


def test_the_named_cases_over_the_servers_standard_input_and_output(captures, tmp_path):
    asked = [("six", {"name": LAYER, "kind": "layer", "stat": "abs_max", "max_points": 6}),
             ("grid", {"name": LAYER, "stat": "abs_max", "max_points": 6}),
             ("nan", {"name": LAYER}), ("nan", {"name": LAYER, "max_points": 2})]
    for n, (label, arguments) in enumerate(asked):
        (tmp_path / f"cwd{n}").mkdir()
        client = Client(captures[label], cwd=tmp_path / f"cwd{n}", log=tmp_path / f"server{n}.log")
        try:
            client.initialize()
            assert client.call("get_series", **arguments) == _ask(captures[label], arguments, None)
            assert client.close() == 0
        finally:
            client.kill()


def test_a_withheld_name_is_said_and_each_call_reads_its_extremum_with_the_name_asked(tmp_path):
    """A logged value named like a private path is withheld in the reply, in its calls too: the note says so, and
    each call made with the name asked reads the extremum it is for. One named like a module says nothing of it."""
    for asked, withheld in (("/home/alice/loss", True), ("loss", False)):
        rows = [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s,
                 "scalars": {asked: 50.0 if s == 17 else 1.0}} for s in range(30)]
        capture = tmp_path / f"{withheld}.rank0.jsonl"
        capture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        answer = _ask(capture, {"name": asked, "kind": "scalar", "max_points": 1}, 256)
        # The maximum at 17 is kept; the minimum's first point, 0, is left out.
        assert answer["steps"] == [17] and answer["thinning"]["extrema_omitted_from_points"] == [0]
        said = ("The series' name is shown changed in this reply, in each call of thinning.exact_lookup_calls too: made"
                " with the name that was asked for, each call reads the series.")
        assert (answer["name"] != asked) == withheld and (said in answer["note"]) == withheld
        for call, step in zip(answer["thinning"]["exact_lookup_calls"], (17, 0)):
            assert (call["arguments"]["name"] != asked) == withheld
            looked = _ask(capture, {**call["arguments"], "name": asked}, 256)
            assert step in looked["steps"]


def test_a_name_only_part_of_which_is_cleaned_is_said_to_be_shown_changed_not_withheld(tmp_path):
    """A logged value whose name holds a private path among plain words shows those words: the note says the name is
    shown changed, and does not call it withheld, and each call made with the name asked reads its extremum."""
    asked = "eval loss of /home/alice/run"
    rows = [{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": s,
             "scalars": {asked: 50.0 if s == 17 else 1.0}} for s in range(30)]
    capture = tmp_path / "part.rank0.jsonl"
    capture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    answer = _ask(capture, {"name": asked, "kind": "scalar", "max_points": 1}, 256)
    assert answer["name"] != asked and answer["name"].startswith("eval loss of ") and "alice" not in answer["name"]
    assert ("The series' name is shown changed in this reply, in each call of thinning.exact_lookup_calls too: made"
            " with the name that was asked for, each call reads the series.") in answer["note"]
    assert "withheld" not in answer["note"]
    for call, step in zip(answer["thinning"]["exact_lookup_calls"], (17, 0)):
        assert step in _ask(capture, {**call["arguments"], "name": asked}, 256)["steps"]


def test_two_extrema_at_one_step_of_an_attempt_are_one_step_left_out_and_one_call(tmp_path):
    # Positions: steps 0 to 4, then step 5 twice (9.0, then -9.0), then steps 6 to 29, step 11 "nan" at position 12.
    # Anchors [12 (nan), 5 (max), 6 (min)]; one point keeps step 11 and leaves out step 5, said once, read by one call.
    rows = [(s, 1, {"abs_max": "nan" if s == 11 else 1.0}) for s in range(30)]
    rows[5] = (5, 1, {"abs_max": 9.0})
    rows.insert(6, (5, 1, {"abs_max": -9.0}))
    capture = _write(tmp_path / "o.rank0.jsonl", rows)
    answer = _ask(capture, {"name": LAYER, "attempt": 1, "max_points": 1}, 256)
    assert answer["steps"] == [11] and answer["thinning"]["extrema_omitted_from_points"] == [5]
    assert [(c["arguments"]["start"], c["arguments"]["end"]) for c in answer["thinning"]["exact_lookup_calls"]] == [
        (0, 29), (0, 25)]
