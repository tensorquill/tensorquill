"""Exercise the calculation contract through guarded public calls."""

import copy

import pytest

from tensorquill.mcp_reader import Reader
from tensorquill.mcp_source import Source, ToolError
from test_mcp_access_dispatch import ask
from test_mcp_measurements import GEN, ID, TOKEN, catalog


def source_with(*responses, rank=None):
    source = Source("unrelated")
    source.reader = Reader(None, rank)
    sent = []
    pending = iter(responses)

    def request(op, selectors):
        sent.append((op, selectors))
        result = next(pending)
        if isinstance(result, Exception):
            raise result
        return copy.deepcopy(result)

    source.reader.request = request
    return source, sent


def calculations(**changes):
    return catalog(dict(id="host", kind="derived", status="available", reason=None, complete=True),
                   calculations=True, **changes)


def result(**changes):
    ref = dict(id=ID, rank=0, attempt="9", step="10", ordinal="3", seq=None)
    sample = dict(type="sample", kind="derived", status="available", reason=None, rank=0, attempt="9", step="10",
                  ordinal="3", inputs=[ref], units={"cpu_percent": "%"}, value={"cpu_percent": 0.0})
    return dict(generation=GEN, next_page_token=None, items=[sample], missing_ranges=[], missing_omitted=0,
                complete=True, calculation="host", status="available", reason=None, history="resolved",
                rank=0, attempt=None) | changes


def request(source):
    listed = ask(source, "list_outputs", {"calculations": True, "q": "host", "rank": 0})
    [item] = listed["items"]
    assert item["kind"] == "derived"
    return dict(id=item["id"], generation=listed["generation"], rank=0)


def test_calculation_reports_measured_zero_with_exact_input_and_no_report_read():
    source, sent = source_with(calculations(), result())
    selectors = request(source)
    answer = ask(source, "get_output", selectors | {"from_step": 10, "to_step": 11})
    [item] = answer["items"]
    assert item["payload"] == result()["items"][0]
    assert item["kind"] == "derived"
    assert answer["coverage"]["status"] == "complete"
    assert sent[-1] == ("get_measurement", dict(calculation="host", generation=GEN, rank=0,
                                               from_step=10, to_step=11, fragments=True))


def test_failed_uncached_calculation_scan_requires_a_fresh_start():
    first = result(items=[], status="scanning", complete=False, next_page_token=TOKEN)
    source, sent = source_with(calculations(), first, ToolError("unavailable"))
    answer = ask(source, "get_output", request(source))
    assert answer["coverage"]["status"] == "scanning"
    call = answer["pagination"]["next_call"]
    assert TOKEN not in repr(answer)
    assert ask(source, "get_output", call["arguments"], error=True).startswith("restart_required:")
    assert ask(source, "get_output", call["arguments"], error=True).startswith("stale_continuation:")
    assert len(sent) == 3 and sent[-1][1]["page_token"] == TOKEN


def test_replay_keeps_calculation_refusals_and_counts_missing_ranges_once():
    missing = result()["items"][0] | dict(status="unavailable", reason="baseline", value=None)
    initial = result(items=[], status="scanning", next_page_token=TOKEN, complete=False, missing_omitted=2)
    final = result(complete=False, items=[missing], missing_omitted=2)
    source, sent = source_with(calculations(), initial, final)
    first = ask(source, "get_output", request(source))
    assert first["coverage"]["omissions"] == [{"reason": "missing_omitted", "count": 2}]
    call = first["pagination"]["next_call"]["arguments"]
    last = ask(source, "get_output", call)
    assert last["coverage"]["status"] == "partial"
    assert "baseline" in last["coverage"]["reasons"] and not last["coverage"]["omissions"]
    assert last == ask(source, "get_output", call)
    assert len(sent) == 3


@pytest.mark.parametrize("change", [{"rank": 1}, {"calculation": "optimizer"}, {"history": "historical"}])
def test_other_calculation_scope_never_supplies_an_answer(change):
    source, _ = source_with(calculations(), result(**change))
    assert ask(source, "get_output", request(source), error=True).startswith("unavailable:")


@pytest.mark.parametrize("fault", ["other_rank", "other_attempt", "no_input_id", "step", "empty", "not_complete"])
def test_inconsistent_calculation_page_never_claims_a_valid_sample(fault):
    page = result(history="historical", attempt="9")
    ref = page["items"][0]["inputs"][0]
    if fault == "other_rank":
        ref["rank"] = 1
    elif fault == "other_attempt":
        ref["attempt"] = "2"
    elif fault == "no_input_id":
        del ref["id"]
    elif fault == "step":
        page["items"][0]["step"] = "11"
    elif fault == "empty":
        page["items"] = []
    else:
        page["complete"] = "false"
    source, _ = source_with(calculations(), page)
    args = request(source) | {"attempt": 9, "from_step": 10, "to_step": 11}
    assert ask(source, "get_output", args, error=True).startswith("unavailable:")


def test_restore_inputs_can_only_cross_attempts_to_the_named_save():
    descriptor = calculations()
    descriptor["items"][0]["id"] = "recovery"
    page = result(calculation="recovery", attempt="9", history="historical")
    item, = page["items"]
    item.update(type="recovery_component", value={"kind": "load", "parent": {"rank": 0, "attempt": "8", "event_id": "1"}})
    for earlier in ("8", "7"):
        item["inputs"][1:] = [dict(item["inputs"][0], attempt=earlier)]
        source, _ = source_with(descriptor, page)
        listing = ask(source, "list_outputs", {"calculations": True, "q": "rng", "rank": 0})
        args = dict(id=listing["items"][0]["id"], generation=listing["generation"], rank=0, attempt=9)
        if earlier == "8":
            restored, = ask(source, "get_output", args)["items"]
            assert restored["payload"]["inputs"][1]["attempt"] == "8"
        else:
            assert ask(source, "get_output", args, error=True).startswith("unavailable:")


def test_scoped_rank_does_not_accept_other_ranks_or_mismatched_attempts():
    source, sent = source_with(calculations(), rank=0)
    assert ask(source, "list_outputs", {"calculations": True, "rank": 1}, error=True).startswith("invalid_selection:")
    args = request(source)
    for change in ({"id": "calc_other"}, {"from_step": 7, "to_step": 2}, {"rank": 1},
                   {"work_unit": "rows", "remaining": 5, "assume_stable": True}):
        assert ask(source, "get_output", args | change, error=True).startswith("invalid_selection:")
    assert len(sent) == 1


def test_changed_generation_revokes_calculation_replay_without_reissuing_the_scan():
    initial = result(items=[], status="scanning", next_page_token=TOKEN, complete=False)
    source, sent = source_with(calculations(), initial, result(), calculations(generation="f" * 32),
                                  result(generation="f" * 32))
    args = request(source)
    first = ask(source, "get_output", args)
    follow = first["pagination"]["next_call"]["arguments"]
    assert ask(source, "get_output", follow)["items"][0]["payload"]["value"]["cpu_percent"] == 0
    fresh = request(source)
    assert fresh["generation"] != args["generation"]
    assert ask(source, "get_output", follow, error=True).startswith("stale_continuation:")
    assert len(sent) == 4
    assert ask(source, "get_output", fresh)["generation"] == fresh["generation"]


def test_report_change_keeps_unchanged_calculation_continuations():
    from tensorquill.mcp_outputs import _observe
    from tensorquill.mcp_paging import for_source

    source, sent = source_with(calculations(), result(items=[], status="scanning", complete=False,
                                                     next_page_token=TOKEN), result())
    args = request(source)
    page = ask(source, "get_output", args)
    _observe(source, for_source(source), ("first", "version"))
    _observe(source, for_source(source), ("second", "version"))
    follow = page["pagination"]["next_call"]["arguments"]
    assert ask(source, "get_output", follow)["items"][0]["payload"]["inputs"][0]["id"] == ID
    assert len(sent) == 3


def test_refused_calculation_preserves_unavailable_input_without_fabricating_a_zero():
    refused = result()["items"][0] | {"status": "unavailable", "reason": "denied", "value": None}
    source, _ = source_with(calculations(), result(items=[refused], complete=False))
    answer = ask(source, "get_output", request(source))
    assert answer["items"][0]["payload"] == refused
    assert answer["coverage"]["status"] == "partial" and "denied" in answer["coverage"]["reasons"]


def test_unreadable_aggregate_ends_without_reporting_a_complete_scan():
    source, sent = source_with(calculations(), result(items=[], complete=False, status="unavailable",
                                                    reason="unreadable"))
    selection = request(source)
    answer = ask(source, "get_output", selection)
    assert answer["coverage"]["status"] == "missing" and "unreadable" in answer["coverage"]["reasons"]
    assert answer["items"] == [] and answer["pagination"]["next_call"] is None
    assert len(sent) == 2


@pytest.mark.parametrize("count", [None, "9007199254740993"])
def test_derived_omission_scope_survives_fragmentation_and_keeps_unknown_distinct_from_large_counts(count):
    gap = dict(id=ID, rank=0, attempt="9", step="12", reason="omitted", count=count)
    item = result()["items"][0]
    item["inputs"][0]["step"] = "12"
    item.update(status="partial", reason="omitted", source_omissions=[gap], value={"samples": [1.0] * 15000})
    source, _ = source_with(calculations(), result(items=[item], complete=False))
    first = ask(source, "get_output", request(source) | {"to_step": 11})
    assert first["fragment"] and first["coverage"]["omissions"] == [gap]
    next_part = ask(source, "get_output", first["pagination"]["next_call"]["arguments"])
    assert next_part["coverage"]["status"] == "partial" and next_part["coverage"]["omissions"] == []


@pytest.mark.parametrize("bad", [{"step": "11"}, {"rank": False}, {"count": -1}, {"count": "3.5"}])
def test_misattributed_or_invalid_calculation_omissions_cannot_enter_coverage(bad):
    gap = dict(id=ID, rank=0, attempt="9", step="10", reason="omitted", count=4) | bad
    item = result()["items"][0] | dict(status="partial", reason="omitted", source_omissions=[gap])
    source, _ = source_with(calculations(), result(items=[item], complete=False))
    assert ask(source, "get_output", request(source), error=True).startswith("unavailable:")
