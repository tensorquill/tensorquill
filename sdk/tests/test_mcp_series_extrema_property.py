"""The thinning of a series as properties, over generated columns, caps and limits on a reply: two properties, one
for the sampler alone and one for the replies `get_series` makes from a records file.

- the sampler: the positions shown are sorted and unique; a series that fits comes back whole; when thinning, their
  count is exactly the cap, the anchors pinned are the first of them in the order a plain reading of the rule gives
  (every column's first value that is not a finite number, then first integer too large for a float, then first
  maximum, then first minimum, each position once), the ones left out are the rest, and the ends are shown while
  there is room after the anchors;
- a reply: its arrays are aligned with `points`; a reply that fits is whole with stride 1 and no `thinning`; every
  pinned step is shown; every step left out has a lookup call whose own reply shows it.

Hypothesis runs them derandomized, with no example database, so every run draws the same cases.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings, strategies as st

from tensorquill import mcp_series, mcp_server

SAME = settings(max_examples=60, deadline=None, derandomize=True, database=None, suppress_health_check=list(HealthCheck))
LAYER = "blocks.0"
VALUE = st.one_of(st.floats(allow_nan=False, allow_infinity=False, width=64), st.integers(-10, 10),
                  st.sampled_from(["nan", "inf", "-inf", 10 ** 400, 2 ** 70, None, 0.0, 1.0, -1.0]))


def _plain_anchors(columns: list[list]) -> list[int]:
    """The rule read plainly, for comparison: four passes over the columns."""
    def too_large(v):
        return isinstance(v, int) and not isinstance(v, bool) and not _fits_float(v)

    def finite(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and not too_large(v) and math.isfinite(v)

    tiers = [[], [], [], []]
    for column in columns:
        held = [(i, v) for i, v in enumerate(column) if v is not None]
        bad = [i for i, v in held if not finite(v) and not too_large(v)]
        large = [i for i, v in held if too_large(v)]
        numbers = [(i, v) for i, v in held if finite(v)]
        if bad:
            tiers[0].append(bad[0])
        if large:
            tiers[1].append(large[0])
        if numbers:
            top = max(v for _, v in numbers)
            tiers[2].append(next(i for i, v in numbers if v == top))
            low = min(v for _, v in numbers)
            tiers[3].append(next(i for i, v in numbers if v == low))
    out: list[int] = []
    for tier in tiers:
        for i in tier:
            if i not in out:
                out.append(i)
    return out


def _fits_float(v: int) -> bool:
    try:
        float(v)
    except OverflowError:
        return False
    return True


@st.composite
def columns_and_cap(draw):
    n = draw(st.integers(1, 300))
    width = draw(st.integers(1, 4))
    columns = [draw(st.lists(VALUE, min_size=n, max_size=n)) for _ in range(width)]
    return n, columns, draw(st.integers(0, n + 3))


@SAME
@given(columns_and_cap())
def test_the_sampler_on_any_columns_and_cap(case):
    n, columns, cap = case
    rows = [(10 * i, {f"c{k}": column[i] for k, column in enumerate(columns) if column[i] is not None}) for i in range(n)]
    found = mcp_series._anchors(rows, [f"c{k}" for k in range(len(columns))])
    assert found == _plain_anchors(columns)
    shown, pinned, omitted = mcp_series._select(n, found, cap)
    assert shown == sorted(set(shown)) and all(0 <= i < n for i in shown)
    if cap >= n:
        assert shown == list(range(n)) and omitted == []
        return
    assert len(shown) == cap
    assert pinned == found[:cap] and omitted == found[cap:] and set(pinned) <= set(shown) and not set(omitted) & set(shown)
    room = cap - len(pinned)
    for end in [e for e in dict.fromkeys((0, n - 1)) if e not in pinned][:room]:
        assert end in shown


@st.composite
def records_and_limit(draw):
    n = draw(st.integers(1, 90))
    width = draw(st.integers(1, 3))
    columns = [draw(st.lists(VALUE, min_size=n, max_size=n)) for _ in range(width)]
    rows = []
    for step in range(n):
        stats = {f"s{k}": column[step] for k, column in enumerate(columns) if column[step] is not None}
        rows.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": 3 * step,
                     **({"layers": {LAYER: stats}} if stats else {"scalars": {"other": 1.0}})})
    if not any("layers" in row for row in rows):
        rows[0]["layers"] = {LAYER: {"s0": 1.0}}
    return rows, draw(st.integers(1, 120)), draw(st.integers(0, 120))


@SAME
@given(records_and_limit())
def test_any_reply_is_aligned_shows_its_pinned_steps_and_reads_each_step_left_out(case):
    rows, max_points, limit = case
    with tempfile.TemporaryDirectory() as folder:
        capture = Path(folder) / "p.rank0.jsonl"
        capture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        source = mcp_server.Source(capture)
        answer = mcp_series.get_series(source, {"name": LAYER, "max_points": max_points},
                                       lambda reply: reply["points"] <= limit)
        n = answer["range"]["steps"]
        assert answer["points"] == len(answer["steps"]) and all(len(v) == answer["points"] for v in answer["values"].values())
        assert answer["steps"] == sorted(answer["steps"])
        if n <= min(max_points, limit):
            assert answer["points"] == n and answer["stride"] == 1 and "thinning" not in answer
            return
        thinning = answer["thinning"]
        assert answer["points"] == thinning["returned_points"] <= min(max_points, limit)
        assert thinning["recorded_points"] == n and thinning["max_points"] == max_points
        assert answer["stride"] == thinning["stride"] == (math.ceil(n / answer["points"]) if answer["points"] else n)
        assert set(thinning["pinned_extrema_steps"]) <= set(answer["steps"])
        calls = thinning["exact_lookup_calls"]
        for step in thinning["extrema_omitted_from_points"]:
            reading = [c for c in calls if c["arguments"]["start"] <= step <= c["arguments"]["end"]]
            assert reading, step
            looked = mcp_series.get_series(source, reading[0]["arguments"])
            assert step in looked["steps"]
