"""The judge worker of `python -m tensorquill serve`, against a real server, on a rank whose stored parts hold
update sizes near the largest float: the rank is judged through them and through the ordinary steps after them,
and the rank beside it is judged as if they were not there. Skipped without the binary or pyarrow.
"""

from __future__ import annotations

import json

import pytest

from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
from test_extreme_finite_values import _update_run
from test_judge_worker import _rank_differences, _write

pytestmark = [
    pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed"),
    pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built"),
]

RUN = "huge"


def _ranks() -> dict[int, list[dict]]:
    """Rank 0 holds `_update_run` (the huge update sizes at steps 40 to 199, a jump at step 400); rank 1 holds
    ordinary update sizes throughout and its own jump at step 300."""
    huge = [{**row, "attempt": 1} for row in _update_run()]
    beside = [{**row, "rank": 1, "update_rms": {"w": 0.5 if row["step"] == 300 else 1e-3 * (1 + 0.01 * (row["step"] % 3))}}
              for row in huge]
    return {0: huge, 1: beside}


def test_the_worker_judges_a_rank_through_such_update_sizes_and_the_rank_beside_it_as_before(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    rows = _ranks()
    files = {rank: _write(records, RUN, rank, own[:40]) for rank, own in rows.items()}
    served = Served(tmp_path, records, tmp_path / "store")

    def refused() -> list[str]:
        return [line for line in served.err if "cannot be judged" in line]

    try:
        served.wait_for(lambda: judged(served.store, RUN, {0: 39, 1: 39}), "both ranks judged through step 39")
        for first, last in ((40, 200), (200, 401)):
            for rank, own in rows.items():
                _write(records, RUN, rank, own[first:last], mode="a")
            served.wait_for(lambda: bool(refused()) or judged(served.store, RUN, {0: last - 1, 1: last - 1}),
                            f"both ranks judged through step {last - 1}")
            assert refused() == []
        assert [d for rank, path in files.items() for d in _rank_differences(served, RUN, rank, path)] == []
        found = {}
        for rank in rows:
            report = json.loads((served.store / "runs" / RUN / f"rank={rank}" / "incidents.json").read_text())
            found[rank] = [(incident["kind"], incident["step"]) for incident in report["incidents"]]
        assert found == {0: [("update_spike", 400)], 1: [("update_spike", 300)]}
    finally:
        assert served.stop() == 0, served.said()
