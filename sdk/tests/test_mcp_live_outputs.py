"""Public live calls are isolated from file tools and retain one observation per catalog."""

import threading
from types import SimpleNamespace

import pytest

from tensorquill import mcp_access
from tensorquill.mcp_source import Source, ToolError
from test_mcp_access_dispatch import ask
from test_mcp_run_summary import saved_evidence


def progress(rank, step):
    return dict(rank=rank, attempt=202, last_step=step, state="active", severity=None, end_state=None)


def sample(*ranks, omitted=0, state="active", written=1798100000000):
    return dict(status=dict(read_api=1, protocol=8, judge_intake=False, records=dict(bytes_stored=0)),
                ranks=list(ranks), omitted=omitted, run_state=state, status_written_ms=written)


def configured(path, *responses):
    pending = iter(responses)
    source = Source(path, live=(12345, "selected"))
    calls = []

    def request(operation, args):
        calls.append((operation, args))
        response = next(pending)
        if isinstance(response, Exception):
            raise response
        return response

    source.reader = SimpleNamespace(live=True, request=request, lock=threading.RLock(), rank=None,
                                    capture=None, failed=False, store_changed=False, generation=None,
                                    source="sample")
    return source, calls


def pick(catalog, name):
    [entry] = [d for d in catalog["items"] if d["payload"]["name"] == name]
    return dict(id=entry["id"], generation=catalog["generation"], **entry["payload"]["scope"])


def test_live_output_discovery_pins_status_and_rank_progress_without_displacing_legacy_files(tmp_path):
    path = saved_evidence(tmp_path, compact=True)
    before = ask(Source(path), "get_run_summary", {})["progress"]
    source, calls = configured(path, sample(progress(2, 91), omitted=3, state="server_stopped"),
                               sample(progress(2, 97), written=1798100010000))
    first = ask(source, "list_outputs", {})
    args = pick(first, "live_progress")
    status = ask(source, "get_output", pick(first, "live_status"))
    [server] = status["items"]
    assert server["payload"]["records"]["bytes_stored"] == 0
    result = ask(source, "get_output", args)
    assert result["generation"] == first["generation"]
    assert result["provenance"]["reader"] == "live"
    assert result["coverage"]["status"] == "partial" and result["coverage"]["omissions"][0]["count"] == 3
    [item] = result["items"]
    assert item["payload"]["last_step"] == 91
    assert item["payload"]["state"] == "active"
    assert result["freshness"]["progress"] == "last_known"
    assert result["freshness"]["run_state"] == "server_stopped"
    assert result["freshness"]["status_written_ms"] == "1798100000000"
    assert "server_stopped" in result["coverage"]["reasons"]
    assert ask(source, "get_run_summary", {})["progress"] == before
    later = ask(source, "list_outputs", {"rank": 2, "q": "progress"})
    assert ask(source, "get_output", args, error=True).startswith("stale_selection:")
    second = ask(source, "get_output", pick(later, "live_progress"))
    assert second["items"][0]["payload"]["last_step"] == 97
    assert second["coverage"]["status"] == "complete"
    assert second["freshness"]["progress"] == "reported"
    assert second["freshness"]["status_written_ms"] == "1798100010000"
    assert calls == [("live_progress", {}), ("live_progress", {"rank": 2})]


def test_live_cursor_replays_a_fixed_rank_subset_and_dies_with_the_store(tmp_path):
    source, calls = configured(tmp_path, sample(progress(0, 5), progress(1, None), progress(2, 0)))
    catalog = ask(source, "list_outputs", {})
    args = pick(catalog, "live_progress") | {"limit": 1}
    page = ask(source, "get_output", args)
    follow = page["pagination"]["next_call"]["arguments"]
    other = ask(source, "get_output", follow)
    assert other["items"][0]["payload"]["last_step"] is None
    assert other["coverage"]["status"] == "partial"
    assert ask(source, "get_output", follow, request_id=88) == other
    last = ask(source, "get_output", other["pagination"]["next_call"]["arguments"])
    assert last["items"][0]["payload"]["last_step"] == 0 and last["pagination"]["next_call"] is None
    source.reader.store_changed = True
    assert ask(source, "get_output", follow, error=True).startswith("stale_continuation:")
    assert len(calls) == 1


@pytest.mark.parametrize("malformed", [
    sample(progress(2, 4)), sample(progress(0, 10), progress(0, 11)),
    sample(progress(0, True)), sample(dict(progress(0, 1), host="private")),
    sample(dict(progress(0, 1), state="undocumented")), sample(progress(0, 1), omitted=-1),
    sample(progress(0, 1)) | {"status": {"read_api": 1, "protocol": 8, "judge_intake": True, "store_id": "private"}},
])
def test_malformed_live_sample_never_reaches_the_client_or_falls_back_to_local_evidence(tmp_path, malformed):
    source, _ = configured(saved_evidence(tmp_path, compact=True), malformed)
    message = ask(source, "list_outputs", {"rank": 0}, error=True)
    assert message.startswith("unavailable:") and "private" not in message


def test_live_reader_failure_is_never_answered_by_a_local_source(tmp_path):
    source, calls = configured(saved_evidence(tmp_path, compact=True),
                               ToolError(mcp_access.NO_READER), sample(progress(0, 12)))
    assert ask(source, "list_outputs", {}, error=True).startswith("unavailable:")
    again = ask(source, "list_outputs", {})
    assert pick(again, "live_progress")
    source.reader.live = False
    ask(source, "get_output", pick(again, "live_progress"), error=True)
    source.reader = None
    for tool, args in (("list_measurements", {}), ("list_outputs", {}),
                       ("get_output", pick(again, "live_progress")), ("list_outputs", {"calculations": True})):
        assert ask(source, tool, args, error=True).startswith("unavailable:")
    assert len(calls) == 2


def test_untrusted_live_selectors_are_rejected_before_reading_and_rank_scope_cannot_be_widened(tmp_path):
    source, calls = configured(tmp_path, sample(progress(3, 17)))
    for args in ({"attempt": 4}, {"rank": True}, {"cursor": "lost"}, {"url": "outside"}):
        ask(source, "list_outputs", args, error=True)
    assert not calls
    catalog = ask(source, "list_outputs", {"rank": 3, "limit": 1})
    second = ask(source, "list_outputs", catalog["pagination"]["next_call"]["arguments"])
    args = pick(second, "live_progress")
    for fault in ({"rank": 4}, {"attempt": 8}, {"to_step": 18}):
        assert ask(source, "get_output", args | fault, error=True).startswith("invalid_selection:")
    assert ask(source, "get_output", args)["items"][0]["payload"]["rank"] == 3
    assert calls == [("live_progress", {"rank": 3})]


def test_live_measurement_and_calculation_catalogs_are_separate_from_operational_samples(tmp_path):
    from test_mcp_calculations import calculations
    from test_mcp_measurements import catalog

    source, calls = configured(tmp_path, sample(progress(0, 19)), catalog(), calculations())
    outputs = ask(source, "list_outputs", {})
    descriptors = ask(source, "list_measurements", {})
    families = ask(source, "list_outputs", {"calculations": True})
    assert descriptors["provenance"]["reader"] == families["provenance"]["reader"] == "live"
    assert descriptors["generation"] == families["generation"] != outputs["generation"]
    page = ask(source, "get_output", pick(outputs, "live_progress"))
    assert page["items"][0]["payload"]["last_step"] == 19
    assert [op for op, _ in calls] == ["live_progress", "list_measurements", "list_measurements"]


def test_status_counters_have_server_scope_and_an_empty_run_has_no_rank_progress(tmp_path):
    source, _ = configured(tmp_path, sample(), sample(progress(2, 0), state="unknown"))
    whole = ask(source, "list_outputs", {})
    none = ask(source, "get_output", pick(whole, "live_progress"))
    assert none["items"] == [] and none["coverage"]["status"] == "missing"
    selected = ask(source, "list_outputs", {"rank": 2})
    status = ask(source, "get_output", pick(selected, "live_status"))
    assert status["provenance"]["scope"] == "server"
    progress_view = ask(source, "get_output", pick(selected, "live_progress"))
    assert progress_view["provenance"]["scope"] == {"rank": 2}
    assert progress_view["coverage"]["status"] == "partial"
    assert progress_view["freshness"]["progress"] == "last_known"
    assert "unknown_freshness" in progress_view["coverage"]["reasons"]


def test_a_replaced_store_retires_unread_measurements_and_operational_replays_together(tmp_path):
    from test_mcp_measurements import TOKEN, catalog

    source, _ = configured(tmp_path, sample(progress(0, 3), progress(1, 7)),
                           catalog(next_page_token=TOKEN, scan_complete=False, scan_in_progress=True))
    listing = ask(source, "list_outputs", {})
    rows = ask(source, "get_output", pick(listing, "live_progress") | {"limit": 1})
    next_rank = rows["pagination"]["next_call"]["arguments"]
    assert ask(source, "get_output", next_rank)["items"][0]["payload"]["rank"] == 1
    measures = ask(source, "list_measurements", {})
    cursor = measures["pagination"]["next_call"]["arguments"]

    def changed(op, selectors):
        source.reader.store_changed = True
        raise ToolError(mcp_access.STALE_SELECTION)

    source.reader.request = changed
    assert ask(source, "list_measurements", cursor, error=True).startswith("stale_continuation:")
    assert ask(source, "get_output", next_rank, error=True).startswith("stale_continuation:")
    assert ask(source, "list_outputs", {}, error=True).startswith("unavailable:")
