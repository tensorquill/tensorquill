"""`get_run_summary`, called with a `Source` as the protocol will call it, and through the reply's own cleaning and its
generic cut at the margins 256 and 512.

What these tests hold:

- the document the tool projects is the JSON `tensorquill report` writes for the same input under one clock, for a
  records file the sink wrote, saved evidence whole and compact, and a run folder and a rank folder of a store;
- the snapshot is carried whole and never sealed again, and the projection says what it is;
- the configuration is counted and not shown unless asked, and no credential, signed URL or private path is shown in
  either mode, also before the reply's own cleaning;
- incidents are listed in the list's own sequence with `guidance_available` and the list's own ids; when the list is
  cut, `incidents_continuation` is the list's own block for the count returned, and the storm of 6,016 incidents is
  walked from the summary through the list to the detail with every id once, whatever the size of a page;
- with `rank` on a store, the run's own incidents are given apart with the call that reaches them; where the report
  and the list disagree, the reply says so and goes on from the list's start;
- a kept report is given again only for a kind whose document no clock changes but in its as-of, a store is read at
  every call, and the cut changes nothing kept;
- a records folder, a file of several ranks without `rank` and `rank` on evidence of every rank are refused.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence_report as rep
from tensorquill import evidence_report_store as store_rep
from tensorquill import mcp_protocol, mcp_server, mcp_summary, sink
from tensorquill.mcp_incidents import list_incidents

from _real_server_readers import needs_binary, needs_pyarrow
from test_capture_stopped_every_reader import _run as stopped_store
from test_mcp_bounded_replies import all_ranks, legacy_run, rank_evidence
from test_mcp_server import dense
from test_stored_judgment_report import finished, rank_folder, rows, run_folder, stored_report

CLOCK = 1_766_682_000  # 2025-12-25T17:00:00Z
AN_HOUR = 3600
SIGNED = "https://bucket.example.com/ckpt?X-Amz-Signature=0f0f0f0f&X-Amz-Credential=someone"
SECRET_WORD = "plainly-not-a-secret-value-41"
PRIVATE = "/Users/someone/private/weights.pt"


def fixed_clock(monkeypatch, seconds: int) -> None:
    real = time.gmtime
    monkeypatch.setattr(time, "gmtime", lambda secs=None: real(seconds) if secs is None else real(secs))


def fitting(margin: int, request_id=1):
    def fits(payload):
        line = mcp_protocol._line(mcp_protocol._tool_reply(request_id, mcp_protocol._text(mcp_protocol._strict(payload)),
                                                           False))
        return len(line) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES
    return fits


def cleaning(source):
    return lambda payload: mcp_protocol._private(mcp_protocol._strict(payload), mcp_protocol._own_paths(source))


def sent(source, margin: int = 256, request_id=1, **arguments) -> dict:
    """The reply as the protocol sends it: the handler's answer, cleaned, then the generic cut."""
    fits = fitting(margin, request_id)
    clean = cleaning(source)
    answer = mcp_summary.get_run_summary(source, arguments, fits, clean)
    out = mcp_protocol.fit(clean(answer), fits)
    assert fits(out)
    return out


def listed(source, margin=256, **arguments) -> dict:
    reply = mcp_protocol.call_tool(source, 1, {"name": "list_incidents", "arguments": arguments}, margin)
    return json.loads(reply["result"]["content"][0]["text"])


def detail(source, margin=256, **arguments) -> dict:
    reply = mcp_protocol.call_tool(source, 1, {"name": "get_incident", "arguments": arguments}, margin)
    assert reply["result"]["isError"] is False, reply
    return json.loads(reply["result"]["content"][0]["text"])


def refused(source, **arguments) -> str:
    with pytest.raises(mcp_server.ToolError) as error:
        mcp_summary.get_run_summary(source, arguments)
    return str(error.value)


def cli_json(monkeypatch, tmp_path: Path, given: Path, *more: str) -> dict:
    out = tmp_path / "cli-out"
    out.mkdir(exist_ok=True)
    assert rep._main([str(given), "--format", "json", "-o", str(out / "x"), "--overwrite", *more]) == 0
    return json.loads((out / "x.report.json").read_text(encoding="utf-8"))


def records_file(folder: Path, run: str = "sumrun", steps: int = 120, ranks=(0,), spike=None) -> Path:
    """Records written by the sink itself, one file holding `ranks`."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run}.rank{ranks[0]}.jsonl"
    writer = sink.JsonlSink(path)
    for rank in ranks:
        writer.write(dense(steps, rank=rank, run=run, spike=spike))
    getattr(writer, "close", lambda: None)()
    return path


def saved_evidence(tmp_path: Path, compact: bool = False) -> Path:
    path = records_file(tmp_path / "ev", spike=(70, "blocks.2.weight", 60.0))
    written = path.with_name(path.name[: -len(".jsonl")] + (".evidence.compact.json" if compact else ".evidence.json"))
    from tensorquill import evidence_rank as ev_rank
    evidence = ev_rank._build_evidence([json.loads(line) for line in path.read_text().splitlines()], None)
    if compact:
        from tensorquill import compact as ev_compact
        evidence = ev_compact.compact_evidence(evidence)
    written.write_text(json.dumps(evidence), encoding="utf-8")
    path.unlink()
    return written


def no_pyarrow(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)


def status_store(root: Path, *, incident_of_the_run: bool = True, thresholds=None) -> Path:
    """A store of two current ranks: rank 0 non-finite at step 20, rank 1 at step 40, and, with
    `incident_of_the_run`, one incident the status holds of the run as a whole. `thresholds` gives rank 1's report
    other thresholds than rank 0's."""
    folder = run_folder(root, "sumstore", [finished(0, 1, 60), finished(1, 1, 60)], world_size=2)
    for rank, nan_at in ((0, 20), (1, 40)):
        records = rows("sumstore", rank, 1, 0, 60, nan_at=nan_at, every=1)
        report = stored_report(records, attempt=1, last_step=60, **((thresholds or {}) if rank == 1 else {}))
        rank_folder(folder, rank, [(1, 0, 60)], report, order=[1])
    if incident_of_the_run:
        status = json.loads((folder / "watchdog.json").read_text())
        status["incidents"] = [{"kind": "job_stalled", "seconds": 900, "since_step": 60,
                                "sentence": "No rank wrote a step for 900 seconds."}]
        (folder / "watchdog.json").write_text(json.dumps(status), encoding="utf-8")
    return folder


# --- acceptance 1: the document, its identity, the configuration ---------------------------------------------------

@pytest.mark.parametrize("kind", ["records", "evidence", "compact", "store", "rank_folder"])
def test_the_document_projected_is_the_json_the_command_writes_under_one_clock(tmp_path, monkeypatch, kind):
    fixed_clock(monkeypatch, CLOCK)
    if kind == "records":
        given = records_file(tmp_path / "r", spike=(70, "blocks.2.weight", 60.0))
    elif kind in ("evidence", "compact"):
        given = saved_evidence(tmp_path, compact=kind == "compact")
    else:
        run = status_store(tmp_path)
        given = run if kind == "store" else run / "rank=1"
    source = mcp_server.Source(given)
    document = mcp_summary._sealed(source, None)
    assert json.loads(json.dumps(document)) == cli_json(monkeypatch, tmp_path, given)
    reply = sent(source)
    assert reply["snapshot"] == mcp_protocol._private(mcp_protocol._strict(document["snapshot"]), ())
    assert reply["snapshot"]["generated_at_utc"] == "2025-12-25T17:00:00Z"


def test_the_snapshot_is_carried_whole_and_the_projection_says_what_it_is(tmp_path, monkeypatch):
    fixed_clock(monkeypatch, CLOCK)
    path = records_file(tmp_path / "r", spike=(70, "blocks.2.weight", 60.0))
    source = mcp_server.Source(path)
    document = mcp_summary._sealed(source, None)
    reply = sent(source)
    assert reply["projection"]["sentence"] == mcp_summary.PROJECTION_SENTENCE
    assert reply["projection"]["of"] == "tensorquill.single_run_report"
    assert reply["snapshot"] == document["snapshot"]
    assert rep._verify(document) == []
    assert set(reply["snapshot"]) == {"generated_at_utc", "source_kind", "run_closed_at_snapshot",
                                      "concurrent_modification_detected", "changed_sources", "snapshot_sha256",
                                      "snapshot_id"}
    for key in ("artifact_kind", "report_schema_version", "scope", "progress", "coverage", "incidents_note",
                "next_checks", "source_limitations", "attempts", "co_occurring_steps"):
        assert reply[key] == mcp_protocol._private(mcp_protocol._strict(document[key]), ()), key
    left = {item["path"] for item in reply["projection"]["left_out"]}
    assert {"evidence_pointers", "incidents[].guidance", "incidents[].record"} <= left


HOSTILE_CONFIG = {"lr": 0.1, "data_url": SIGNED, "note": f"password={SECRET_WORD}", "weights": PRIVATE,
                  "<b>markup</b>": "x\u0000y", **{f"k{i}": i for i in range(10_000)}}


def hostile_capture(tmp_path: Path) -> Path:
    path = records_file(tmp_path / "h", run="hostile")
    (path.parent / "hostile.run.json").write_text(json.dumps(
        {"schema_version": 1, "run_id": "hostile", "project": "p", "name": "hostile", "world_size": 1,
         "config": HOSTILE_CONFIG}), encoding="utf-8")
    return path


def no_secret(text: str) -> None:
    for secret in ("X-Amz-Signature=0f0f0f0f", SECRET_WORD, PRIVATE):
        assert secret not in text, secret


def test_the_configuration_is_counted_unless_asked_and_never_shows_a_secret(tmp_path, monkeypatch):
    fixed_clock(monkeypatch, CLOCK)
    source = mcp_server.Source(hostile_capture(tmp_path))
    document = mcp_summary._sealed(source, None)
    fact = document["provenance"]["config"]
    lean = sent(source, 512, include_provenance=True)
    config = lean["provenance"]["config"]
    assert config["included"] is False and "value" not in config
    assert config["key_count"] == len(fact["value"])
    assert config.get("omitted") == fact.get("omitted")
    full = sent(source, 512, include_config=True)
    shown = full["provenance"]["config"]
    if shown["included"]:
        assert shown["value"] == mcp_protocol._private(mcp_protocol._strict(fact["value"]), ())
    else:
        assert any(item["path"] == "provenance.config.value" for item in full["projection"]["left_out"])
    for reply in (lean, full):
        no_secret(json.dumps(reply))
    for include in (False, True):
        no_secret(json.dumps(mcp_summary.get_run_summary(source, {"include_config": include})))


# --- acceptance 2: compact entries, the continuation, the walk -----------------------------------------------------

def test_compact_entries_carry_guidance_available_and_the_lists_own_ids(tmp_path, monkeypatch):
    fixed_clock(monkeypatch, CLOCK)
    path = rank_evidence(tmp_path, incidents=6, layers=2)
    source = mcp_server.Source(path)
    document = mcp_summary._sealed(source, None)
    reply = sent(source)
    order = [e["id"] for e in listed(source, order="priority", limit=200)["incidents"]]
    assert [e["id"] for e in reply["incidents"]] == order
    by_id = {e["id"]: e for e in reply["incidents"]}
    for incident in document["incidents"]:
        entry = by_id[incident["id"]]
        assert entry["guidance_available"] is (incident["guidance"] is not None)
        assert (entry["kind"], entry["class"], entry["step"], entry["sentence"]) == (
            incident["kind"], incident["class"], incident["step"], incident["sentence"])
        assert detail(source, **entry["get_incident"])["id"] == entry["id"]
    assert reply["by_class"] == listed(source)["by_class"]
    assert reply["incident_count"] == 6 and reply["incidents_returned"] == 6 and reply["incidents_omitted"] == 0
    assert reply["incidents_continuation"] is None


@pytest.fixture(scope="module")
def storm(tmp_path_factory):
    """The storm's one `Source` for the module, so that its report is judged once and every later call is given the
    report it keeps, as a server that stays up gives it."""
    return mcp_server.Source(all_ranks(tmp_path_factory.mktemp("storm"), incidents=6016, ranks=128, layers=3))


def storm_first_page(source, margin: int, request_id=1) -> dict:
    """The storm's summary as sent at `margin`, with its first page and continuation held to the list's own and fewer
    than 200 size checks made."""
    checks = []
    fits = fitting(margin, request_id)
    clean = cleaning(source)

    def counted(payload):
        checks.append(1)
        return fits(payload)

    reply = mcp_protocol.fit(clean(mcp_summary.get_run_summary(source, {}, counted, clean)), fits)
    assert "truncated" not in reply and fits(reply)
    assert len(checks) < 200
    k = reply["incidents_returned"]
    assert 0 < k < 6016 and reply["incident_count"] == 6016 and reply["incidents_omitted"] == 6016 - k
    go = reply["incidents_continuation"]
    assert go["order"] == "priority" and go["rank"] is None and go["offset"] == k and go["limit"] == 200
    own = list_incidents(source, {"order": "priority", "limit": k})
    assert [e["id"] for e in reply["incidents"]] == [e["id"] for e in own["incidents"]]
    assert go["cursor"] == own["pagination"]["next_cursor"] and go["next_call"] == {
        "tool": "list_incidents", "arguments": {"cursor": own["pagination"]["next_cursor"], "limit": 200}}
    return reply


def test_the_storm_is_walked_from_the_summary_through_the_list_to_the_detail(storm):
    """At the margin 512, which binds harder than 256; the first page at 256 is held in the cut's test."""
    source, margin = storm, 512
    reply = storm_first_page(source, margin)
    go = reply["incidents_continuation"]
    seen = [e["id"] for e in reply["incidents"]]
    # The first page as an agent reads it, cut to fit the reply; the rest by the list's own pages, whatever their size.
    page = listed(source, margin, **go["next_call"]["arguments"])
    while True:
        assert page["pagination"]["snapshot_changed_since_cursor"] is False
        seen += [e["id"] for e in page["incidents"]]
        call = page["pagination"]["next_call"]
        if call is None:
            break
        page = list_incidents(source, call["arguments"])
    assert seen == [e["id"] for e in mcp_summary._kept_sequence(source, None)[0]]
    assert len(seen) == len(set(seen)) == 6016
    for entry in (reply["incidents"][0], reply["incidents"][-1]):
        found = detail(source, margin, **entry["get_incident"])
        assert (found["id"], found["kind"], found["step"]) == (entry["id"], entry["kind"], entry["step"])


def test_a_list_changed_since_the_summary_is_flagged_as_the_list_flags_it(tmp_path):
    path = rank_evidence(tmp_path, incidents=40, layers=2)
    source = mcp_server.Source(path)
    reply = mcp_summary.get_run_summary(source, {}, lambda payload: len(payload["incidents"]) <= 5)
    assert reply["incidents_returned"] == 5 and reply["incidents_continuation"]["offset"] == 5
    evidence = json.loads(path.read_text())
    evidence["incidents"].insert(0, dict(evidence["incidents"][0], step=1))
    path.write_text(json.dumps(evidence), encoding="utf-8")
    page = listed(source, **reply["incidents_continuation"]["next_call"]["arguments"])
    assert page["pagination"]["snapshot_changed_since_cursor"] is True and page["pagination"]["previous_total"] == 40


# --- decisions 4 and 5: a rank of a store, and a report the list does not agree with -------------------------------

def test_a_rank_of_a_store_lists_the_lists_own_sequence_and_gives_the_runs_incident_apart(tmp_path, monkeypatch):
    no_pyarrow(monkeypatch)
    run = status_store(tmp_path)
    source = mcp_server.Source(run)
    reply = sent(source, rank=1)
    own = listed(source, rank=1, order="priority", limit=200)
    assert [e["id"] for e in reply["incidents"]] == [e["id"] for e in own["incidents"]] == ["non_finite@40"]
    assert reply["incidents_sequence"]["matches_list_incidents"] is True
    apart = reply["run_incidents_apart"]
    assert apart["count"] == 1 and [e["kind"] for e in apart["incidents"]] == ["job_stalled"]
    reached = detail(source, **apart["incidents"][0]["get_incident"])
    assert reached["kind"] == "job_stalled" and reached["ranks"] == {"on_ranks": "the run as a whole"}
    assert reply["incident_count"] == 2 and reply["incidents_returned"] == 1
    assert reply["incidents_continuation"] is None
    whole = sent(source)
    assert whole["run_incidents_apart"] is None
    assert sorted(e["id"] for e in whole["incidents"]) == sorted(e["id"] for e in listed(source)["incidents"])


def test_a_rank_s_prefix_cut_goes_on_in_the_list_and_never_holds_the_runs_incident(tmp_path, monkeypatch):
    no_pyarrow(monkeypatch)
    run = status_store(tmp_path)
    source = mcp_server.Source(run)
    reply = mcp_summary.get_run_summary(source, {"rank": 1}, lambda p: len(p["incidents"]) == 0)
    assert reply["incidents"] == [] and reply["run_incidents_apart"]["count"] == 1
    go = reply["incidents_continuation"]
    assert go["offset"] == 0 and go["rank"] == 1
    page = listed(source, **go["next_call"]["arguments"])
    assert [e["id"] for e in page["incidents"]] == ["non_finite@40"] and page["pagination"]["has_more"] is False


def test_ranks_judged_under_other_thresholds_are_one_sequence_and_named_by_both_tools(tmp_path, monkeypatch):
    """A store whose ranks were judged under other thresholds is read by the report's rules in both tools: no rank is
    current, the summary and the list are one sequence, and each says of those ranks what the report says."""
    no_pyarrow(monkeypatch)
    run = status_store(tmp_path, thresholds={"overload_threshold": 7.5})
    source = mcp_server.Source(run)
    reply = sent(source)
    page = listed(source)
    assert reply["incidents_sequence"] == {"matches_list_incidents": True, "listed_now": page["incident_count"]}
    assert [e["id"] for e in reply["incidents"]] == [e["id"] for e in page["incidents"]] == ["job_stalled"]
    first = mcp_summary.get_run_summary(source, {}, lambda payload: not payload["incidents"])
    go = first["incidents_continuation"]
    assert go["offset"] == 0 and listed(source, **go["next_call"]["arguments"])["incidents"][0]["id"] == "job_stalled"
    report = cli_json(monkeypatch, tmp_path, run)
    said = report["progress"]["ranks"]
    assert [(r["rank"], r["why"], r["report_state"]) for r in said] == [(0, "thresholds_changed", "other_thresholds"),
                                                                        (1, "thresholds_changed", "other_thresholds")]
    assert "different thresholds" in said[0]["report_reason"]
    assert [{k: v for k, v in r.items() if k not in ("judge_revision", "report_written_at_utc", "last_known")}
            for r in reply["progress"]["ranks"]] == [
        {k: v for k, v in r.items() if k not in ("judge_revision", "report_written_at_utc", "last_known")} for r in said]
    assert all(f"rank {n} is not current (thresholds_changed)" in reply["incidents_note"] for n in (0, 1))
    left = ("report_state", "report_reason", "judge_revision", "report_written_at_utc", "last_known")
    assert page["freshness"]["ranks"] == [{k: v for k, v in r.items() if k not in left} for r in said]
    assert page["freshness"]["ranks_not_current"] == 2 and page["ranks"]["unknown"] == {"count": 2, "ranks": "0-1"}


# --- acceptance 3 and the failure cases ----------------------------------------------------------------------------

def test_a_stale_stored_judgment_without_pyarrow_is_carried_as_the_report_gives_it(tmp_path, monkeypatch):
    no_pyarrow(monkeypatch)
    fixed_clock(monkeypatch, CLOCK)
    run = stopped_store(tmp_path / "store", "stale", "X", ranks=(0, 1), stopped_ranks=(1,))
    (run / "rank=0" / "attempt=1" / "part-00000010-00000019.parquet").write_bytes(b"")
    source = mcp_server.Source(run)
    document = mcp_summary._sealed(source, None)
    reply = sent(source)
    assert reply["progress"] == mcp_protocol._private(mcp_protocol._strict(document["progress"]), ())
    assert [(r["rank"], r["current"]) for r in reply["progress"]["ranks"]] == [(0, False), (1, True)]
    assert reply["progress"]["freshness"]["current"] is False
    full = sent(source, include_provenance=True)
    assert reply["progress"] == full["progress"] and reply["coverage"] == full["coverage"]
    assert reply["provenance"]["checkpoints"] == full["provenance"]["checkpoints"]
    assert reply["provenance"]["checkpoints"]["reason_code"] == "not_checked"
    assert reply["scope"]["ranks_stale_or_unjudged"] == [0]
    assert [s["rank"] for s in reply["progress"]["capture_stopped"]] == [1]


def test_one_rank_of_two_carries_the_single_rank_sentence(tmp_path, monkeypatch):
    no_pyarrow(monkeypatch)
    run = status_store(tmp_path)
    reply = sent(mcp_server.Source(run), rank=0)
    assert reply["scope"]["single_rank_disclaimer"] == (
        "This report covers rank 0 alone; the run has 2 ranks, and no other rank's evidence is in it.")


def test_a_legacy_run_is_summarized_with_nothing_private_shown(tmp_path):
    legacy_run(tmp_path / "legacy")
    reply = sent(mcp_server.Source(tmp_path / "legacy" / "legacy.jsonl"), include_config=True)
    text = json.dumps(reply)
    assert "X-Amz" not in text and "sk-live" not in text and reply["snapshot"]["snapshot_id"].startswith("tqrep-")


@pytest.mark.parametrize("margin", [256, 512])
def test_128_rank_summaries_keep_what_is_never_cut(tmp_path, margin):
    path = all_ranks(tmp_path, incidents=47, ranks=128, layers=3)
    source = mcp_server.Source(path)
    document = mcp_summary._sealed(source, None)
    reply = sent(source, margin)
    assert reply["snapshot"] == document["snapshot"] and reply["incident_count"] == 47
    assert reply["source_limitations"] == mcp_protocol._private(mcp_protocol._strict(document["source_limitations"]), ())
    for cut in reply["projection"]["cut"]:
        assert cut["kept"] < cut["total"]


NEVER_CUT = ("projection", "artifact_kind", "report_schema_version", "snapshot", "incident_count", "by_class",
             "incidents_returned", "incidents_omitted", "incidents_continuation", "source_limitations")


@pytest.mark.parametrize("case, margin, request_id", [
    (case, margin, request_id) for case in ("storm", "ranks", "config") for margin in (256, 512)
    for request_id in (300, 20_000, 46_000) if case != "storm" or request_id == 46_000])
def test_what_is_never_cut_survives_the_generic_cut(storm, tmp_path, monkeypatch, case, margin, request_id):
    """The storm at the largest request id alone, the one that binds at each margin: what is never cut there is never
    cut with a shorter id, which leaves the reply more room."""
    fixed_clock(monkeypatch, CLOCK)
    source = storm if case == "storm" else mcp_server.Source(
        all_ranks(tmp_path, incidents=47, ranks=128, layers=3) if case == "ranks" else hostile_capture(tmp_path))
    document = mcp_summary._sealed(source, None)
    reply = sent(source, margin, "r" * request_id, **({"include_config": True} if case == "config" else {}))
    assert "truncated" not in reply
    for key in NEVER_CUT:
        assert key in reply, key
    assert reply["snapshot"] == mcp_protocol._private(mcp_protocol._strict(document["snapshot"]), ())
    assert reply["scope"]["single_rank_disclaimer"] == document["scope"]["single_rank_disclaimer"]
    assert reply["incidents_returned"] + reply["incidents_omitted"] == len(document["incidents"])
    if reply["incidents_omitted"]:
        assert reply["incidents_continuation"]["offset"] == reply["incidents_returned"]
    if case in ("storm", "ranks") and margin == 512 and request_id == 46_000:
        for arguments in ({}, {"include_config": True}):
            params = {"name": "get_run_summary", "arguments": arguments}
            wire = mcp_server.call_tool(source, "r" * request_id, params, margin)
            assert len(mcp_protocol._line(wire)) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES
            assert wire["result"]["isError"] is False
            actual = json.loads(wire["result"]["content"][0]["text"])
            assert "truncated" not in actual, arguments
            assert actual["incidents_note"] and not actual["incidents"]
            assert any("parts" in entry for entry in actual["projection"]["left_out"])
            for key in NEVER_CUT:
                if key != "projection":
                    assert actual[key] == reply[key], key


# --- decision 2: a kept report, proven for its kind ----------------------------------------------------------------

def without_as_of(document: dict) -> dict:
    out = copy.deepcopy(document)
    for key in ("generated_at_utc", "snapshot_id", "snapshot_sha256"):
        out["snapshot"].pop(key)
    return out


@pytest.mark.parametrize("kind", ["records", "evidence", "compact"])
def test_two_clocks_an_hour_apart_change_nothing_but_the_as_of(tmp_path, monkeypatch, kind):
    given = (records_file(tmp_path / "r", spike=(70, "blocks.2.weight", 60.0)) if kind == "records"
             else saved_evidence(tmp_path, compact=kind == "compact"))
    fixed_clock(monkeypatch, CLOCK)
    first = mcp_summary._sealed(mcp_server.Source(given), None)
    fixed_clock(monkeypatch, CLOCK + AN_HOUR)
    second = mcp_summary._sealed(mcp_server.Source(given), None)
    assert first["snapshot"]["generated_at_utc"] != second["snapshot"]["generated_at_utc"]
    assert without_as_of(first) == without_as_of(second)


@pytest.mark.parametrize("kind", ["records", "evidence"])
def test_a_second_call_judges_nothing_again_and_a_moved_stamp_reads_again(tmp_path, monkeypatch, kind):
    given = records_file(tmp_path / "r") if kind == "records" else saved_evidence(tmp_path)
    built = []
    for module, name in ((rep, "_rank_file_report"), (rep, "_summary")):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, _real=real, _name=name, **k: built.append(_name) or _real(*a, **k))
    source = mcp_server.Source(given)
    fixed_clock(monkeypatch, CLOCK)
    first = mcp_summary.get_run_summary(source, {})
    once = len(built)
    fixed_clock(monkeypatch, CLOCK + AN_HOUR)
    second = mcp_summary.get_run_summary(source, {})
    assert len(built) == once and second == first
    stamp = given.stat()
    os.utime(given, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    third = mcp_summary.get_run_summary(source, {})
    assert len(built) > once
    assert third["snapshot"]["generated_at_utc"] != first["snapshot"]["generated_at_utc"]


def test_a_store_is_read_at_every_call(tmp_path, monkeypatch):
    no_pyarrow(monkeypatch)
    run = status_store(tmp_path)
    built = []
    real = store_rep._store_document
    monkeypatch.setattr(store_rep, "_store_document", lambda *a, **k: built.append(1) or real(*a, **k))
    source = mcp_server.Source(run)
    mcp_summary.get_run_summary(source, {})
    mcp_summary.get_run_summary(source, {})
    assert len(built) == 2


def test_the_cut_changes_nothing_kept_and_no_other_reply(storm):
    """At the margin 256, where the first page and its continuation are also held to the list's own."""
    source = storm
    before = mcp_protocol.call_tool(source, 1, {"name": "list_incidents", "arguments": {}}, 256)
    kept = copy.deepcopy(mcp_summary._sealed(source, None))
    one = storm_first_page(source, 256)
    two = sent(source, 256)
    assert json.dumps(one) == json.dumps(two) and one["incidents_omitted"] > 0
    assert mcp_summary._sealed(source, None) == kept
    assert mcp_protocol.call_tool(source, 1, {"name": "list_incidents", "arguments": {}}, 256) == before


def test_the_cut_is_measured_as_the_cleaning_it_is_given_sends_it(tmp_path):
    path = rank_evidence(tmp_path, incidents=300, layers=2)
    source = mcp_server.Source(path)
    fits = fitting(512)

    def grows(payload):
        if isinstance(payload, str):
            return payload + "~" * 8
        if isinstance(payload, list):
            return [grows(item) for item in payload]
        if isinstance(payload, dict):
            return {key: grows(value) for key, value in payload.items()}
        return payload

    answer = mcp_summary.get_run_summary(source, {}, fits, lambda p: grows(mcp_protocol._strict(p)))
    assert fits(grows(mcp_protocol._strict(answer))) and answer["incidents_omitted"] > 0


# --- decisions 3 and 10: what is refused ---------------------------------------------------------------------------

def test_a_folder_of_records_files_is_refused_in_the_lists_words(tmp_path):
    folder = tmp_path / "folder"
    records_file(folder, run="infolder")
    with pytest.raises(mcp_server.ToolError) as error:
        list_incidents(mcp_server.Source(folder), {})
    words = refused(mcp_server.Source(folder))
    assert words.startswith(str(error.value))
    assert "tensorquill report" in words and "get_all_ranks_status" in words


def test_several_ranks_without_rank_and_rank_on_evidence_of_every_rank_are_refused_naming_rank(tmp_path):
    path = records_file(tmp_path / "two", ranks=(0, 1))
    words = refused(mcp_server.Source(path))
    assert "`rank`" in words and "--rank" not in words and "0" in words and "1" in words
    assert sent(mcp_server.Source(path), rank=1)["scope"]["rank"] == 1
    view = all_ranks(tmp_path, incidents=3, ranks=4, layers=2)
    words = refused(mcp_server.Source(view), rank=2)
    assert "`rank`" in words


def test_a_rank_of_other_evidence_is_refused_as_the_list_refuses_it(tmp_path):
    path = saved_evidence(tmp_path)
    assert refused(mcp_server.Source(path), rank=3) == (
        f"{path} is rank 0's evidence; it says nothing about rank 3.")


def test_the_projection_reads_no_manifest_of_its_own(tmp_path, monkeypatch):
    path = hostile_capture(tmp_path)
    source = mcp_server.Source(path)
    raw = mcp_summary.get_run_summary(source, {"include_config": True})
    assert math.isfinite(raw["provenance"]["config"]["key_count"])
    no_secret(json.dumps(raw))


# --- a store the real server wrote, with the judge beside it --------------------------------------------------------

@pytest.fixture(scope="module")
def real_store(tmp_path_factory):
    """`runs/sumreal`: two ranks streamed to the real server with the judge beside it, rank 1 with a gradient spike at
    step 70, every rank's report current; the server stopped."""
    from tensorquill import evidence as ev
    from tensorquill.flight import send_file
    from _judge_harness import start_server
    from test_mcp_server import write_capture

    base = tmp_path_factory.mktemp("real")
    root = base / "store"
    server = start_server(root, "--flush-steps", "50", "--flush-seconds", "0.2")
    try:
        for rank, spike in ((0, None), (1, (70, "blocks.2.weight", 60.0))):
            path = write_capture(base / f"sumreal.rank{rank}.jsonl", dense(120, rank=rank, run="sumreal", spike=spike))
            assert send_file(path, server.endpoint, "sumreal", rank, timeout=30.0)
        deadline = time.monotonic() + 30
        while any(ev.read_server_report(root / "runs" / "sumreal" / f"rank={k}")["state"] != "current" for k in (0, 1)):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert server.terminate() == 0
    finally:
        if server.process.poll() is None:
            server.kill()
    return root / "runs" / "sumreal"


@needs_binary
@needs_pyarrow
@pytest.mark.parametrize("folder", ["run", "rank=1"])
def test_a_store_the_real_server_wrote_is_projected_from_the_json_the_command_writes(real_store, tmp_path, monkeypatch,
                                                                                    folder):
    fixed_clock(monkeypatch, CLOCK)
    given = real_store if folder == "run" else real_store / folder
    source = mcp_server.Source(given)
    document = mcp_summary._sealed(source, None)
    assert json.loads(json.dumps(document)) == cli_json(monkeypatch, tmp_path, given)
    reply = sent(source)
    assert reply["snapshot"] == mcp_protocol._private(mcp_protocol._strict(document["snapshot"]), ())
    own = listed(source, order="priority", limit=200)
    assert [e["id"] for e in reply["incidents"]] == [e["id"] for e in own["incidents"]]
    assert reply["incidents_sequence"]["matches_list_incidents"] is True
    assert any(e["kind"] == "grad_spike" for e in reply["incidents"])
    for entry in reply["incidents"]:
        assert detail(source, **entry["get_incident"])["id"] == entry["id"]


@pytest.fixture(scope="module")
def hand_stall(tmp_path_factory):
    """`status_store` with 250 incidents on rank 1 (one at each step from 1 to 250) beside the status's stall."""
    run = status_store(tmp_path_factory.mktemp("hand"))
    target = run / "rank=1" / "incidents.json"
    stored = json.loads(target.read_text())
    one = stored["incidents"][0]
    stored["incidents"] = []
    for step in range(1, 251):
        made = copy.deepcopy(one)
        made["step"] = step
        made["batch"]["step"] = step
        made["sentence"] = f"NaN or Inf at step {step} in <total>"
        stored["incidents"].append(made)
    target.write_text(json.dumps(stored), encoding="utf-8")
    return run, 1, 0


@pytest.fixture(scope="module")
def real_stall(tmp_path_factory):
    """One rank streamed to the real server with the judge beside it, a non-finite gradient norm at step 30, the
    stream held open and silent until the server's own status holds a stall of the run; closed after the module."""
    from test_streamed_record_sets import FAST, Stream, needs_server

    needs_server()
    from tensorquill import evidence as ev
    from _records import record, wobble
    from test_server_reports import QUICK_STATUS, keep_open

    stream = Stream(tmp_path_factory.mktemp("real-stall"), *FAST, *QUICK_STATUS, "--silent-seconds", "1",
                    "--silent-factor", "0")
    sender = keep_open(stream, [record(step, 1, grad_norm=float("nan") if step == 30 else wobble(step), lr=[1e-3])
                                for step in range(60)])
    try:
        run = stream.store / "runs" / stream.run
        deadline = time.monotonic() + 30
        while True:
            status = json.loads((run / "watchdog.json").read_text())
            report = ev.read_server_report(run / "rank=0")
            if ([i.get("kind") for i in status.get("incidents") or ()] == ["job_stalled"]
                    and report["state"] == "current" and (report.get("report") or {}).get("incidents")):
                break
            assert time.monotonic() < deadline, (status.get("summary"), report["state"])
            time.sleep(0.1)
        yield run, 0, None
    finally:
        sender.close(0.0)
        if stream.server.process.poll() is None:
            stream.server.terminate()


@pytest.mark.parametrize("store", ["hand", "real"])
def test_every_path_and_rank_reads_the_rank_and_the_run_s_incidents_by_one_rule(request, monkeypatch, store):
    """The run folder or a rank's folder, `rank` absent, that rank or another: on unchanged files the list and the
    report pair one to one; the run's stall is in the list with its id for the whole run and apart with its id for one
    rank; every id is walked once at the margin 256; every cell of one rank gives the same reply; a rank's folder with
    another rank reads that rank, as list_incidents and get_incident do there."""
    fixed_clock(monkeypatch, CLOCK)
    run, rank, other = request.getfixturevalue(f"{store}_stall")
    folder = run / f"rank={rank}"
    cells = {"run": (run, {}), "run, rank": (run, {"rank": rank}), "rank folder": (folder, {}),
             "rank folder, rank": (folder, {"rank": rank})}
    if other is not None:
        cells["other rank folder, rank"] = (run / f"rank={other}", {"rank": rank})
        cells["run, other rank"] = (run, {"rank": other})
        cells["rank folder, other rank"] = (folder, {"rank": other})
    replies = {}
    for cell, (path, asked) in cells.items():
        source = mcp_server.Source(path)
        reply = replies[cell] = sent(source, 256, **asked)
        assert reply["incidents_sequence"]["matches_list_incidents"] is True, cell
        seen = walk_ids(source, reply)
        own = [e["id"] for e in list_incidents(source, {"order": "priority", "limit": 200, **asked})["incidents"]]
        pages = list_incidents(source, {"order": "priority", "limit": 200, **asked})["pagination"]
        while pages["next_call"] is not None:
            page = list_incidents(source, pages["next_call"]["arguments"])
            own += [e["id"] for e in page["incidents"]]
            pages = page["pagination"]
        assert seen == own and len(seen) == len(set(seen)), cell
        assert None not in seen, cell
        apart = reply["run_incidents_apart"]
        if cell == "run":
            [stalled] = [i for i in seen if i.startswith("job_stalled")]
            assert apart is None and len(seen) == reply["incident_count"], cell
            stall = {"id": stalled}
        else:
            assert [e["kind"] for e in apart["incidents"]] == ["job_stalled"], cell
            assert len(seen) + apart["count"] == reply["incident_count"], cell
            stall = apart["incidents"][0]["get_incident"]
        assert detail(source, **stall)["kind"] == "job_stalled", cell
    same = [json.dumps(replies[cell]) for cell in ("run, rank", "rank folder", "rank folder, rank",
                                                    "other rank folder, rank") if cell in replies]
    assert len(set(same)) == 1
    if other is not None:
        assert json.dumps(replies["rank folder, other rank"]) == json.dumps(replies["run, other rank"])
        assert replies["run, rank"]["incident_count"] == 251


# --- the expert-load block, left out with the call that gives it ---------------------------------------------------

def expert_load_left_out(reply: dict) -> list[dict]:
    return [entry for entry in reply["projection"]["left_out"]
            if str(entry.get("path", "")).rsplit(".", 1)[-1] in ("expert_load", "expert_load_by_rank")]


@pytest.mark.parametrize("kind", ["records", "evidence", "store", "store_rank"])
def test_the_expert_load_left_out_names_the_get_expert_load_call_that_gives_it(tmp_path, kind):
    from tensorquill import evidence as ev
    from test_mcp_expert_load import _fake_store, _rows, _write

    if kind == "records":
        path = _write(tmp_path / "el.rank0.jsonl", _rows(2, 4, steps=6))
    elif kind == "evidence":
        path = tmp_path / "el.evidence.json"
        path.write_text(json.dumps(ev.build_evidence(_rows(2, 4, steps=6))), encoding="utf-8")
    else:
        path = _fake_store(tmp_path, behind=False)
    source = mcp_server.Source(path)
    arguments = {"rank": 1} if kind == "store_rank" else {}
    left = expert_load_left_out(sent(source, **arguments))
    assert left and all(entry["call"] is not None for entry in left), left
    for entry in left:
        assert entry["call"]["tool"] == "get_expert_load"
        assert entry["call"]["arguments"] == ({"all_ranks": True} if kind == "store" else arguments)
        reply = mcp_protocol.call_tool(source, 1, {"name": "get_expert_load", "arguments": entry["call"]["arguments"]})
        answer = json.loads(reply["result"]["content"][0]["text"])
        assert reply["result"]["isError"] is False and answer["expert_load"]["routers"], answer


@pytest.mark.parametrize("answer", ["refuses", "empty"])
def test_where_get_expert_load_refuses_or_gives_no_router_the_left_out_says_its_words_and_names_no_call(
        tmp_path, monkeypatch, answer):
    """A report carries the block only where it holds a router, so here get_expert_load is made to answer otherwise:
    its own words are given and no call is named."""
    from test_mcp_expert_load import _rows, _write

    source = mcp_server.Source(_write(tmp_path / "el.rank0.jsonl", _rows(2, 4, steps=6)))
    words = "a sentence of the tool's own"

    def other(source, arguments):
        if answer == "refuses":
            raise mcp_server.ToolError(words)
        return {"expert_load": {"routers": {}}, "note": words}

    monkeypatch.setattr(mcp_summary, "get_expert_load", other)
    left = expert_load_left_out(sent(source))
    assert left
    for entry in left:
        assert entry["call"] is None and words in entry["reason"]
        assert ("refuses" if answer == "refuses" else "gives no router here") in entry["reason"]


# --- a rank's own folder, and every fallback, give the run's incidents apart ---------------------------------------

def walk_ids(source, reply) -> list:
    """The ids of the reply's prefix and of every list page its continuation reaches."""
    seen = [e["id"] for e in reply["incidents"]]
    call = (reply["incidents_continuation"] or {}).get("next_call")
    while call is not None:
        page = list_incidents(source, call["arguments"])
        seen += [e["id"] for e in page["incidents"]]
        call = page["pagination"]["next_call"]
    return seen


@pytest.mark.parametrize("cut", [None, 0])
def test_a_rank_s_own_folder_gives_what_the_run_folder_with_rank_gives(tmp_path, monkeypatch, cut):
    no_pyarrow(monkeypatch)
    run = status_store(tmp_path)
    folder = mcp_server.Source(run / "rank=1")
    fits = None if cut is None else (lambda payload: len(payload["incidents"]) <= cut)
    mine = mcp_summary.get_run_summary(folder, {}, fits)
    whole = mcp_summary.get_run_summary(mcp_server.Source(run), {"rank": 1}, fits)
    assert mine["incidents_sequence"]["matches_list_incidents"] is True
    assert [e["kind"] for e in mine["run_incidents_apart"]["incidents"]] == ["job_stalled"]
    for reply in (mine, whole):
        assert reply["run_incidents_apart"]["count"] == 1 and None not in [e["id"] for e in reply["incidents"]]
    [stall] = mine["run_incidents_apart"]["incidents"]
    assert detail(folder, **stall["get_incident"])["kind"] == "job_stalled"
    seen = walk_ids(folder, mine)
    assert seen == [e["id"] for e in list_incidents(folder, {"order": "priority", "limit": 200})["incidents"]]
    assert len(seen) == len(set(seen)) and len(seen) + 1 == mine["incident_count"]


@pytest.mark.parametrize("fallback", ["changed between the readings"])
def test_every_fallback_still_gives_the_run_s_incident_apart_with_its_lookup(tmp_path, monkeypatch, fallback):
    no_pyarrow(monkeypatch)
    run = status_store(tmp_path)
    source = mcp_server.Source(run)
    real = mcp_summary._sequence

    def changed(source, rank):
        entries, pagination, _ = real(source, rank)
        return entries, pagination, rank is not None
    monkeypatch.setattr(mcp_summary, "_sequence", changed)
    reply = mcp_summary.get_run_summary(source, {"rank": 1}, lambda payload: len(payload["incidents"]) <= 1)
    assert reply["incidents_sequence"]["matches_list_incidents"] is False
    apart = reply["run_incidents_apart"]
    assert apart and [e["kind"] for e in apart["incidents"]] == ["job_stalled"]
    assert detail(source, **apart["incidents"][0]["get_incident"])["kind"] == "job_stalled"
    assert "job_stalled" not in [e["kind"] for e in reply["incidents"]]
    assert reply["incidents_returned"] + reply["incidents_omitted"] + apart["count"] == reply["incident_count"]


# --- the configuration's figures are the report's ------------------------------------------------------------------

def capture_with_config(tmp_path: Path, config: dict) -> Path:
    path = records_file(tmp_path / "c", run="conf")
    (path.parent / "conf.run.json").write_text(json.dumps(
        {"schema_version": 1, "run_id": "conf", "project": "p", "name": "conf", "world_size": 1, "config": config}),
        encoding="utf-8")
    return path


@pytest.mark.parametrize("case", ["3 plain keys", "3 redacted keys", "10,005 keys"])
def test_the_configuration_s_counts_are_the_keys_the_report_holds_and_its_own_omitted(tmp_path, monkeypatch, case):
    config = {"3 plain keys": {"lr": 0.1, "batch": 8, "name": "plain"},
              "3 redacted keys": {"data_url": SIGNED, "note": f"password={SECRET_WORD}", "weights": PRIVATE},
              "10,005 keys": {"lr": 0.1, **{f"k{i}": i for i in range(10_004)}}}[case]
    source = mcp_server.Source(capture_with_config(tmp_path, config))
    shown = sent(source, include_provenance=True)["provenance"]["config"]
    kept, omitted = {"3 plain keys": (3, None), "3 redacted keys": (3, None), "10,005 keys": (256, 10_005 - 256)}[case]
    assert shown["key_count"] == kept and shown.get("omitted") == omitted
    assert "omission_count" not in shown


def test_a_small_configuration_asked_for_is_the_report_s_own_value(tmp_path, monkeypatch):
    fixed_clock(monkeypatch, CLOCK)
    config = {"lr": 0.1, "<b>markup</b>": "x\u0000y", "data_url": SIGNED, "note": f"password={SECRET_WORD}",
              "git": {"current": False, "release_note": "experiment"}}
    path = capture_with_config(tmp_path, config)
    written = cli_json(monkeypatch, tmp_path, path)["provenance"]["config"]["value"]
    assert written["<b>markup</b>"] == "x\u0000y" and set(written) == set(config)
    source = mcp_server.Source(path)
    assert "git" not in sent(source).get("provenance", {})
    config_only = sent(source, include_config=True)
    shown = config_only["provenance"]["config"]
    assert set(config_only["provenance"]) == {"config"}
    assert config_only == sent(source, include_config=True, include_provenance=False)
    both = sent(source, include_config=True, include_provenance=True)
    assert "identity" in both["provenance"] and both["provenance"]["config"] == shown
    assert "value" not in sent(source, include_provenance=True)["provenance"]["config"]
    assert shown["value"] == mcp_protocol._private(mcp_protocol._strict(written), ())
    assert SECRET_WORD not in json.dumps(shown)


# --- every part the reply carries is the command's own -------------------------------------------------------------

def carried_as_written(reply: dict, written: dict) -> None:
    """Every key of the reply that the report holds equals the report's JSON as the reply's cleaning sends it, but
    what the projection leaves out by name: the incidents and pointers, the sections' expert-load blocks, the
    configuration's value unless asked, and the counts it adds beside it."""
    expected = copy.deepcopy(written)
    for section in mcp_summary._SECTIONS:
        carried = (expected.get(section) or {}).get("carried")
        for key in mcp_summary._NOT_ANSWERED:
            if isinstance(carried, dict):
                carried.pop(key, None)
    shown = copy.deepcopy(reply)
    config = (shown.get("provenance") or {}).get("config")
    if isinstance(config, dict):
        for key in ("included", "key_count"):
            config.pop(key)
        if "value" not in config:
            expected["provenance"]["config"].pop("value", None)
    keys = [key for key in shown if key in expected and key not in ("incidents", "evidence_pointers")]
    assert {"scope", "snapshot", "progress", "coverage", "provenance", *mcp_summary._SECTIONS} <= set(keys)
    for key in keys:
        assert shown[key] == mcp_protocol._private(mcp_protocol._strict(expected[key]), ()), key


@pytest.mark.parametrize("kind", ["records", "evidence", "compact", "store", "store_rank", "rank_folder"])
def test_every_part_the_reply_carries_is_the_json_the_command_writes(tmp_path, monkeypatch, kind):
    fixed_clock(monkeypatch, CLOCK)
    no_pyarrow(monkeypatch)
    arguments = {}
    if kind == "records":
        given = records_file(tmp_path / "r", spike=(70, "blocks.2.weight", 60.0))
    elif kind in ("evidence", "compact"):
        given = saved_evidence(tmp_path, compact=kind == "compact")
    else:
        run = status_store(tmp_path / "s")
        given = run / "rank=1" if kind == "rank_folder" else run
        arguments = {"rank": 1} if kind == "store_rank" else {}
    reply = sent(mcp_server.Source(given), include_provenance=True, **arguments)
    carried_as_written(reply, cli_json(monkeypatch, tmp_path, given / "rank=1" if arguments else given))


def test_the_whole_run_in_a_fallback_lists_the_run_s_incident_with_its_id(tmp_path, monkeypatch):
    no_pyarrow(monkeypatch)
    source = mcp_server.Source(status_store(tmp_path))
    real = mcp_summary._sequence

    def changed(source, rank):
        entries, pagination, _ = real(source, rank)
        return entries, pagination, True
    monkeypatch.setattr(mcp_summary, "_sequence", changed)
    reply = sent(source)
    assert reply["incidents_sequence"]["matches_list_incidents"] is False and reply["run_incidents_apart"] is None
    [stall] = [e for e in reply["incidents"] if e["kind"] == "job_stalled"]
    assert stall["get_incident"] == {"id": stall["id"]} and detail(source, **stall["get_incident"])["kind"] == "job_stalled"
    assert reply["incidents_returned"] + reply["incidents_omitted"] == reply["incident_count"]
    go = reply["incidents_continuation"]
    assert go["offset"] == 0 and go["cursor"] is None and go["remaining"] == reply["incidents_sequence"]["listed_now"]
    assert "may come again" in go["note"] and "every incident the list holds is reached" in go["note"]
    page = listed(source, **go["next_call"]["arguments"])
    walked = [e["id"] for e in page["incidents"]]
    while page["pagination"]["has_more"]:
        page = listed(source, cursor=page["pagination"]["next_cursor"])
        walked += [e["id"] for e in page["incidents"]]
    whole = listed(source, order="priority", limit=200)
    assert walked == [e["id"] for e in whole["incidents"]] and len(walked) == whole["incident_count"] > 1


def test_only_routine_provenance_leaves_the_default_summary(tmp_path):
    source = mcp_server.Source(records_file(tmp_path / "r", spike=(70, "blocks.2.weight", 60.0)))

    def read(**arguments):
        result = mcp_server.call_tool(source, 1, {"name": "get_run_summary", "arguments": arguments})["result"]
        assert not result["isError"], result
        return json.loads(result["content"][0]["text"])

    for invalid in ("yes", 1, None):
        result = mcp_server.call_tool(source, 1, {"name": "get_run_summary",
                                                  "arguments": {"include_provenance": invalid}})["result"]
        assert result["isError"]
    default = read()
    assert "provenance" not in default
    assert read(include_provenance=False) == default
    full = read(include_provenance=True)
    assert read(include_config=True)["provenance"] == {"config": full["provenance"]["config"]}
    assert "identity" in full["provenance"] and "value" not in full["provenance"]["config"]
    assert default["incidents"] and default["coverage"] and default["progress"]
    assert {k: v for k, v in full.items() if k not in ("provenance", "projection")} == {
        k: v for k, v in default.items() if k != "projection"}
    assert read() == default


def test_a_check_refused_at_one_step_keeps_its_reason_in_both_summaries(tmp_path):
    rows = dense(3)
    reason = "loss weighting precision is missing or unsupported"
    rows[0]["loss_weighting"] = {"objective": "token_mean", "rank_reduction": "local", "precision": "float32"}
    rows[1]["loss_weighting"] = {"state": "not_checked", "reason": reason}
    path = tmp_path / "dense.rank0.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    source = mcp_server.Source(path)
    for arguments in ({"include_provenance": True}, {}, {"include_config": True}):
        result = mcp_server.call_tool(source, 1, {"name": "get_run_summary", "arguments": arguments})["result"]
        assert not result["isError"], result
        summary = json.loads(result["content"][0]["text"])
        history = summary["provenance"]["capture"]["loss_weighting"]["value"]
        assert [item["step"] for item in history] == ([0, 1] if arguments.get("include_provenance") else [1])
        entry = history[-1]
        assert (entry["step"], entry["recorded_state"], entry["detail"]) == (1, "not_checked", reason)
        assert ("identity" in summary["provenance"]) == arguments.get("include_provenance", False)


def test_extra_provenance_does_not_displace_incidents_or_coverage(tmp_path):
    source = mcp_server.Source(records_file(tmp_path / "r", spike=(70, "blocks.2.weight", 60.0)))
    request_id = "x" * 33_000
    summaries = []
    for arguments in ({}, {"include_provenance": True}):
        reply = mcp_server.call_tool(source, request_id, {"name": "get_run_summary", "arguments": arguments}, 512)
        assert len(mcp_server._line(reply)) + 513 <= mcp_server.MAX_ANSWER_BYTES
        assert not reply["result"]["isError"]
        summaries.append(json.loads(reply["result"]["content"][0]["text"]))
    default, full = summaries
    assert default["incidents"] and not default["incidents_omitted"]
    for key in ("incidents", "progress", "coverage", "incidents_note", "snapshot"):
        assert full[key] == default[key]


@pytest.mark.parametrize("field", ["weights_not_read", "checkpoints"])
def test_unread_weights_and_unavailable_resume_comparisons_keep_their_reasons(tmp_path, field):
    rows = dense(3)
    refusal = {"blocks.2.weight": "weight norm reduction would require a host wait"}
    rows[0]["weights_not_read"] = refusal
    rows[1]["checkpoint"] = {"load": {"resume_config": {"v": 1, "state": "unavailable", "why": "no_path"}}}
    path = tmp_path / "dense.rank0.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    source = mcp_server.Source(path)
    for arguments in ({}, {"include_config": True}, {"include_provenance": True}):
        [entry] = sent(source, **arguments)["provenance"][field]["value"]
        if field == "weights_not_read":
            assert (entry["step"], entry["value"]) == (0, refusal)
        else:
            assert (entry["step"], entry["event"], entry["resume_config"]["why"]) == (1, "load", "no_path")


def test_the_stored_checkpoint_block_is_kept_per_judged_rank_even_with_parts_closed(tmp_path, monkeypatch):
    no_pyarrow(monkeypatch)
    run = status_store(tmp_path)
    for rank in (0, 1):
        path = run / f"rank={rank}" / "incidents.json"
        document = json.loads(path.read_text())
        document["checkpoint_tensors"] = {"resumes": 1, "entries": [{"step": 20 + rank, "state": "compared"}]}
        path.write_text(json.dumps(document))
    (run / "rank=1" / "attempt=1" / "part-00000061-00000065.parquet").write_bytes(b"")
    source = mcp_server.Source(run)
    report = cli_json(monkeypatch, tmp_path, run)
    expected = [{"rank": 0, "checkpoint_tensors": {"resumes": 1, "entries": [{"step": 20, "state": "compared"}]}}]
    block = report["checkpoints_and_evaluations"]
    assert block["carried"]["checkpoint_tensors_by_rank"] == expected
    assert "checkpoint_tensors" not in block["not_in_stored_reports"]
    for config in (False, True):
        for provenance in (False, True):
            args = {"include_config": config, "include_provenance": provenance}
            wire = mcp_protocol.call_tool(source, "s" * 256, {"name": "get_run_summary", "arguments": args}, 512)
            assert not wire["result"]["isError"]
            answer = json.loads(wire["result"]["content"][0]["text"])
            assert answer["checkpoints_and_evaluations"] == block
            assert answer["scope"]["ranks_stale_or_unjudged"] == [1]
            assert answer["provenance"]["datasets"]["reason_code"] == "not_checked"
            assert answer["provenance"]["datasets"]["detail"] == "stored parts not opened"
