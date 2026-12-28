"""The report's `degraded_required_checks` lists every check a rank of the run could not make.

In the view of all ranks a rank's own `not_checked` entries stay on that rank (`not_checked_by_rank`, or the `ranks`
rows of a store's view) and are not lifted to the top-level `not_checked`, while the run state counts them. The
coverage bucket lists each check those entries name, once for each check, so the count the report prints agrees with
the run state. Each run here is written by the real capture, one records file a rank, and read by the report's own
folder reader.
"""

from __future__ import annotations

import re
import warnings

import torch
from torch import nn

import tensorquill
from tensorquill import evidence_report as rep
from tensorquill import evidence_report_runs as runs_report
from tensorquill.capture import Router
from tensorquill.evidence import build_evidence

AT = "2026-12-27T05:20:00Z"
EXPERTS, TOP_K = 8, 2
KEYS = {"check", "source", "reason", "detail"}


class CountsFirstRouter(nn.Module):
    """As nanoMoE's: per-expert counts first, so the capture refuses it."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.w_g = nn.Linear(width, EXPERTS, bias=False)

    def forward(self, x):
        logits = self.w_g(x)
        mask = torch.nn.functional.one_hot(logits.topk(TOP_K, dim=-1).indices, EXPERTS).sum(-2)
        return mask.sum(dim=(0, 1)), logits.softmax(-1) * mask, mask.bool()


class IndexRouter(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.w_g = nn.Linear(width, EXPERTS, bias=False)

    def forward(self, x):
        return self.w_g(x).topk(TOP_K, dim=-1).indices


class Model(nn.Module):
    def __init__(self, router: nn.Module | None = None, skip: str | None = None) -> None:
        super().__init__()
        self.embed = nn.Linear(4, 16)
        self.router = router
        self.extra = nn.Linear(16, 16)
        self.other = nn.Linear(16, 16)
        self.head = nn.Linear(16, 1)
        self.skip = skip

    def forward(self, x):
        hidden = self.embed(x)
        if self.router is not None:
            self.router(hidden)
        for name in ("extra", "other"):
            if name != self.skip:
                hidden = getattr(self, name)(hidden)
        return self.head(hidden).pow(2).mean()


def _capture(monkeypatch, folder, run_id, rank, model, **kwargs):
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "2")
    torch.manual_seed(0)
    path = folder / f"{run_id}.rank{rank}.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, run_id=run_id, sink=tensorquill.JsonlSink(path), every=4, **kwargs)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in range(8):
            optimizer.zero_grad()
            model(torch.randn(6, 20, 4)).backward()
            optimizer.step()
        session.close()
    return path


def _layers_run(monkeypatch, folder, skips):
    """A run of two ranks with `layers=["embed", "extra", "other"]`; rank n never calls `skips[n]` (None: calls all)."""
    folder.mkdir(parents=True, exist_ok=True)
    return [_capture(monkeypatch, folder, "runL", rank, Model(skip=skip), layers=["embed", "extra", "other"])
            for rank, skip in enumerate(skips)]


def _report(folder):
    run, every = runs_report._choose(folder, None)
    report, _ = runs_report._folder_report(folder, run, every, generated_at_utc=AT)
    markdown = rep._markdown(report)
    assert rep._verify(report, markdown) == []
    return report, markdown


def _printed_count(markdown):
    """The count the Markdown prints for the first coverage bucket: the first code span of the first line under the
    coverage heading."""
    lines = markdown.split("\n")
    first = next(line for line in lines[lines.index(rep._HEADINGS[2]) + 1:] if line.strip())
    return re.search(r"`([^`]*)`", first).group(1)


def _own(path):
    """The rank's own `not_checked` entries, from its records file read alone."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_evidence(path).get("not_checked") or []


def _not_checked_reason(report):
    return [reason for reason in report["progress"]["run_state"]["reasons"] if reason.get("checks")]


def test_a_named_layer_one_rank_never_read_is_listed_and_counted(tmp_path, monkeypatch):
    paths = _layers_run(monkeypatch, tmp_path / "out", [None, "extra"])
    assert [e["check"] for e in _own(paths[0])] == [] and [e["check"] for e in _own(paths[1])] == ["layers"]
    report, markdown = _report(tmp_path / "out")
    bucket = report["coverage"]["degraded_required_checks"]
    assert [item["check"] for item in bucket] == ["layers"]
    assert all(set(item) == KEYS for item in bucket)
    assert bucket[0]["source"] == "not_checked" and bucket[0]["reason"] == _own(paths[1])[0]["reason"]
    assert report["progress"]["run_state"]["state"] == "degraded"
    named = {check for reason in _not_checked_reason(report) for check in reason["checks"]}
    assert named == {"layers"} and named <= {item["check"] for item in bucket}
    assert _printed_count(markdown) == "1"


def test_a_router_refused_on_one_rank_is_listed_once_as_its_check(tmp_path, monkeypatch):
    """The item stands for the check, as in the refusing rank's own report: `router` once, which covers both MoE kinds
    it makes unavailable."""
    folder = tmp_path / "out"
    folder.mkdir()
    paths = [_capture(monkeypatch, folder, "runM", rank, Model(router=router), routers={"router": Router(EXPERTS, TOP_K)})
             for rank, router in enumerate([IndexRouter(16), CountsFirstRouter(16)])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = build_evidence(paths[1])
    own = alone["not_checked"]
    assert [e["check"] for e in own] == ["router"]
    assert {kind: (check["value"], check.get("check")) for kind, check in alone["kind_checks"].items()
            if kind in own[0]["kinds"]} == {kind: ("unavailable", "router") for kind in own[0]["kinds"]}
    assert len(own[0]["kinds"]) == 2
    report, markdown = _report(folder)
    bucket = report["coverage"]["degraded_required_checks"]
    assert [item["check"] for item in bucket] == ["router"]
    assert all(set(item) == KEYS for item in bucket)
    assert bucket == rep._summary(alone, generated_at_utc=AT)["coverage"]["degraded_required_checks"]
    named = {check for reason in _not_checked_reason(report) for check in reason["checks"]}
    assert named == {"router"} and named <= {item["check"] for item in bucket}
    assert _printed_count(markdown) == "1"


def test_a_check_two_ranks_name_is_listed_once_with_the_first_ranks_reason(tmp_path, monkeypatch):
    paths = _layers_run(monkeypatch, tmp_path / "out", ["other", "extra"])
    reasons = [_own(path)[0]["reason"] for path in paths]
    assert reasons[0] != reasons[1]
    report, markdown = _report(tmp_path / "out")
    bucket = report["coverage"]["degraded_required_checks"]
    assert [(item["check"], item["reason"]) for item in bucket] == [("layers", reasons[0])]
    assert _printed_count(markdown) == "1"


def test_a_run_where_every_rank_is_clean_lists_nothing(tmp_path, monkeypatch):
    paths = _layers_run(monkeypatch, tmp_path / "out", [None, None])
    assert [_own(path) for path in paths] == [[], []]
    report, markdown = _report(tmp_path / "out")
    assert report["coverage"]["degraded_required_checks"] == []
    assert _not_checked_reason(report) == []
    assert _printed_count(markdown) == "0"


def test_a_rank_entry_whose_check_is_not_a_text_is_counted_once_under_no_name():
    view = {"not_checked_by_rank": [{"rank": 1, "not_checked": [{"check": ["layers", "x"], "reason": "r"}]}]}
    assert rep._check_buckets(view)["degraded_required_checks"] == [
        {"check": None, "source": "not_checked", "reason": "r", "detail": None}]


def test_a_check_the_top_level_and_a_rank_name_is_listed_once_with_the_top_level_reason():
    view = {"not_checked": [{"check": "layers", "reason": "top"}],
            "not_checked_by_rank": [{"rank": 1, "not_checked": [{"check": "layers", "reason": "r1"}]}]}
    assert [(i["check"], i["reason"]) for i in rep._check_buckets(view)["degraded_required_checks"]] == [("layers", "top")]
