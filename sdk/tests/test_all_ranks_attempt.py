"""The rank and the attempt an incident names are its rank's own address: each rank names itself, and numbers its
attempt by its own session start, so two ranks of one job carry different numbers for the same attempt. The all-ranks
view groups the same finding on two ranks and says whether their numbers differ; neither is one of those numbers, in
the view of local records files and in the view of a store's reports, where the judge writes an attempt on every rank
incident."""

from __future__ import annotations

import json

import pytest

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill import judge as jd

import _guidance_data_cases as cases
from test_whole_norms_judge import Store

KIND = "reply_terminator_masked"
ATTEMPTS = {0: 1766000000001, 1: 1766000000007}
VIEWS = ("local records files", "a store's reports")


def _rows(rank: int, masked: int) -> list[dict]:
    """`reply_records` on `rank`, in that rank's own attempt, with `masked` replies of four ending on a masked terminator
    at the step after `MASKED_STEP`: the incident, at `MASKED_STEP`, counts them in `total_masked` alone."""
    rows = [dict(r, rank=rank, attempt=ATTEMPTS[rank], run_id="r") for r in cases.reply_records()]
    held = rows[cases.MASKED_STEP + 1]
    rows[cases.MASKED_STEP + 1] = {**held, "data": {**held["data"], "reply_endings": cases.endings(masked)}}
    return rows


def _view(tmp_path, monkeypatch, view: str, masked: dict[int, int]) -> dict:
    if view == "local records files":
        folder = tmp_path / "records"
        folder.mkdir()
        for rank in (0, 1):
            (folder / f"r.rank{rank}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in _rows(rank, masked[rank])), encoding="utf-8")
        return ev.all_ranks_evidence(folder)
    store = Store(tmp_path, monkeypatch, _rows(0, masked[0]) + _rows(1, masked[1]))
    monkeypatch.setattr(jd, "_read_footer", lambda part: None)
    store.restart()
    assert {store.read(name)["incidents"][0]["attempt"] for name in ("ranks/0/report", "ranks/1/report")} == set(
        ATTEMPTS.values())
    return ev.all_ranks_evidence(store.run)


def _group(view: dict) -> dict:
    [group] = [g for g in view["incident_groups"] if g["kind"] == KIND]
    return group


def test_the_two_ranks_findings_differ_only_in_the_rank_and_the_attempt_they_name():
    found = {rank: [i for i in tq.build_evidence(_rows(rank, 1))["incidents"] if i["kind"] == KIND] for rank in (0, 1)}
    [own], [peer] = found[0], found[1]
    assert {key for key in own.keys() | peer.keys() if own.get(key) != peer.get(key)} == {"rank", "attempt"}
    assert (own["rank"], own["attempt"], peer["rank"], peer["attempt"]) == (0, ATTEMPTS[0], 1, ATTEMPTS[1])
    [more] = [i for i in tq.build_evidence(_rows(1, 2))["incidents"] if i["kind"] == KIND]
    assert {key for key in own.keys() | more.keys() if own.get(key) != more.get(key)} == {"rank", "attempt", "total_masked"}


@pytest.mark.parametrize("view", VIEWS)
def test_the_same_finding_in_each_rank_s_own_attempt_has_numbers_that_do_not_differ(tmp_path, monkeypatch, view):
    group = _group(_view(tmp_path, monkeypatch, view, {0: 1, 1: 1}))
    assert (group["ranks"], group["numbers_differ"]) == ([0, 1], False)
    assert group["incident"]["attempt"] == ATTEMPTS[group["incident_rank"]]


@pytest.mark.parametrize("view", VIEWS)
def test_a_measured_number_that_differs_still_reads_as_differing(tmp_path, monkeypatch, view):
    """Rank 1's finding differs from rank 0's in `total_masked` alone, besides the rank and the attempt."""
    group = _group(_view(tmp_path, monkeypatch, view, {0: 1, 1: 2}))
    assert (group["ranks"], group["numbers_differ"]) == ([0, 1], True)
    assert group["incident"]["attempt"] == ATTEMPTS[group["incident_rank"]]
