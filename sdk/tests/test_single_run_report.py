"""The sealed single-run report made from saved evidence, and its Markdown account.

The seal is checked by a verifier written here from its rule alone. The Markdown is read by markdown-it-py as a
permissive renderer reads it: raw HTML on, tables on, bare addresses linked (`linkify`) and every link target taken.
Every expected value is worked out from what the case planted."""

from __future__ import annotations

import builtins
import copy
import hashlib
import io
import json
import math
import os
import pathlib
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st
from markdown_it import MarkdownIt

from tensorquill import evidence as ev
from tensorquill import evidence_common, evidence_report as rep, sink
from tensorquill.manifest import build_manifest, manifest_to_send, sanitize_text

AT = "2026-12-23T19:15:00Z"
CONTROL = "plain"


def independent_seal(document):
    """The seal from its rule alone, not from the module: strip the two derived fields, dump strictly, hash, derive
    the ID from the generation time and the digest."""
    stripped = json.loads(json.dumps(document))
    del stripped["snapshot"]["snapshot_id"]
    del stripped["snapshot"]["snapshot_sha256"]
    raw = json.dumps(stripped, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    at = document["snapshot"]["generated_at_utc"].replace("-", "").replace(":", "")
    return digest, f"tqrep-{at}-{digest[:12]}"


def parser():
    md = MarkdownIt("commonmark", {"html": True, "linkify": True}).enable(["table", "linkify"])
    md.validateLink = lambda url: True
    return md


def tokens(markdown):
    flat = []
    for token in parser().parse(markdown):
        flat.append(token)
        flat.extend(token.children or ())
    return flat


def text_of(inline):
    return "".join(c.content for c in inline.children if c.type in ("text", "code_inline"))


def codes(inline):
    return [c.content for c in inline.children if c.type == "code_inline"]


def evidence(**extra):
    """Rank 0's evidence of a run of two ranks, as build_evidence writes one."""
    doc = {
        "schema_version": 1, "run_id": "run-7", "rank": 0,
        "run": {"project": "proj", "name": "nightly", "run_id": "run-7"},
        "incidents": [
            {"kind": "grad_spike", "class": "observation", "step": 40, "rank": 0, "attempt": 1,
             "sentence": "grad norm 24.3 at step 40"},
            {"kind": "non_finite", "class": "invariant", "step": 41, "rank": 0, "attempt": 1,
             "sentence": "loss is nan at step 41", "value": float("nan")},
        ],
        "kind_checks": {
            "grad_spike": {"value": "checked", "records": 80, "records_needed": 1, "enough_history": True},
            "non_finite": {"value": "checked", "records": 80, "records_needed": 1, "enough_history": True},
            "update_spike": {"value": "checked", "records": 30, "records_needed": 101, "enough_history": False},
            "moe_imbalance": {"value": "not_configured", "needs": "moe: a router's expert counts"},
            "memory_growth": {"value": "unavailable", "reason": "memory readings missing", "needs": "memory"},
        },
        "run_state": {"state": "unhealthy", "reasons": [
            {"state": "unhealthy", "code": "incidents", "kinds": ["non_finite"], "detail": "1 invariant: non_finite"}]},
        "compute_at_risk": {"label": "at risk", "hours": 0.25, "since_step": 41},
        "run_end": {"state": "closed"},
        "watchdog": {"world_size": 2},
    }
    doc.update(extra)
    return doc


def report_of(doc=None, **kw):
    return rep._summary(doc if doc is not None else evidence(), generated_at_utc=AT, **kw)


def rows(run, steps=60, *, spike_at=None, nan_at=None):
    """Step records of a small dense model: a gradient norm 60 times its usual size at `spike_at`, and every
    statistic of one layer not finite at `nan_at`."""
    out = []
    for step in range(steps):
        wobble = 1.0 + 0.05 * math.sin(step * 0.7)
        grads = {f"blocks.{block}.weight": 0.2 * wobble * (block + 1) for block in range(3)}
        if step == spike_at:
            grads["blocks.1.weight"] *= 60.0
        layers = {f"blocks.{block}": {"mean": wobble, "std": 2 * wobble, "abs_max": 3 * wobble, "zero_frac": 0.0}
                  for block in range(3)}
        if step == nan_at:
            layers["blocks.2"] = {"mean": float("nan"), "std": float("nan"), "abs_max": float("nan"), "zero_frac": 0.0}
        out.append({"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": step, "ts": 1.7e9 + step,
                    "layers": layers, "grad_norm": math.sqrt(sum(v * v for v in grads.values())), "grad_norms": grads,
                    "lr": [1e-3], "scalars": {"loss": 2.0 * wobble}})
    return out


def records_file(folder, run, records):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# What each incident says of itself


def test_each_incident_of_saved_evidence_carries_its_proven_tier_and_the_judge_s_sentence():
    """Saved evidence as build_evidence writes it, whose incidents carry no `proven` and no `sentence`: a
    `grad_spike`, which the table holds as proven on a GPU run; a `resume_data_mismatch`, proven on CPU only; and a
    kind the table does not hold, which keeps `proven` null. Each sentence is the one the judge's report of the same
    evidence gives, in the JSON and the Markdown."""
    from tensorquill import judge as judge_module

    doc = evidence(incidents=[
        {"kind": "grad_spike", "class": "observation", "step": 40, "rank": 0, "attempt": 1, "grad_norm": 24.3},
        {"kind": "resume_data_mismatch", "class": "observation", "step": 50, "rank": 0, "attempt": 2},
        {"kind": "custom_check", "class": "observation", "step": 55, "rank": 0, "attempt": 2}])
    made = judge_module.report_from_evidence(copy.deepcopy(doc), attempt=2, last_step=59, steps=60)
    said = {i["kind"]: (i.get("proven"), i.get("sentence")) for i in made["incidents"]}
    report = report_of(doc)
    assert {e["kind"]: e["proven"] for e in report["incidents"]} == {
        "grad_spike": "gpu", "resume_data_mismatch": "cpu", "custom_check": None}
    markdown = rep._markdown(report)
    for entry in report["incidents"]:
        assert (entry["proven"], entry["sentence"]) == said[entry["kind"]]
        assert isinstance(entry["sentence"], str) and f"step {entry['step']}" in entry["sentence"]
        assert f"- **Sentence:** {rep._md(entry['sentence'])}" in markdown
    assert said["custom_check"][1] == "Incident at step 55: custom_check"
    assert "**Sentence:** `null`" not in markdown


def test_an_incident_s_own_proven_and_sentence_are_kept_and_the_others_are_made_from_its_cleaned_names():
    """A `grad_spike` that carries its own `proven` ("untested", where the table holds the kind as proven on a GPU
    run) and its own sentence keeps both. A `custom_check` at step 55, a kind with no sentence of its own, reads
    "Incident at step 55: custom_check". A `non_finite` at step 20 whose layer is `/home/zqmadeup/a` and whose loss
    term is `x`, a tab and `/home/zqmadeup/b` is proven on CPU only (its training-loss branch), and each name is
    cleaned before the line is made: the layer whole, the loss term from its path on, the tab written `\\t`."""
    doc = evidence(incidents=[
        {"kind": "grad_spike", "class": "observation", "step": 40, "rank": 0, "attempt": 1, "grad_norm": 24.3,
         "proven": "untested", "sentence": "Words of the judge for step 40"},
        {"kind": "custom_check", "class": "observation", "step": 55, "rank": 0, "attempt": 2},
        {"kind": "non_finite", "class": "invariant", "step": 20, "rank": 0, "attempt": 1,
         "layers": ["/home/zqmadeup/a"], "gradients": [],
         "training_loss": {"name": "x\t/home/zqmadeup/b", "value": "nan", "contributions": 1}}])
    report = report_of(doc)
    assert {e["kind"]: (e["proven"], e["sentence"]) for e in report["incidents"]} == {
        "grad_spike": ("untested", "Words of the judge for step 40"),
        "custom_check": (None, "Incident at step 55: custom_check"),
        "non_finite": ("cpu", "NaN or Inf at step 20 in training loss x\\t<redacted:private_path> = nan,"
                              " layers <redacted:private_path>")}
    markdown = rep._markdown(report)
    assert "zqmadeup" not in json.dumps(report) + markdown
    for entry in report["incidents"]:
        assert f"- **Sentence:** {rep._md(entry['sentence'])}" in markdown


def test_an_incident_whose_sentence_cannot_be_made_says_so_in_the_markdown():
    """A `starved_experts` whose experts are numbers, not entries with a layer, cannot be described: the judge
    leaves its sentence out, the JSON gives null and the Markdown says none was made, as it says of a step none
    names. The table holds the kind as proven on a GPU run."""
    doc = evidence(incidents=[{"kind": "starved_experts", "class": "observation", "step": 40, "rank": 0,
                               "attempt": 1, "experts": [3]}])
    [entry] = report_of(doc)["incidents"]
    assert (entry["proven"], entry["sentence"]) == ("gpu", None)
    markdown = rep._markdown(report_of(doc))
    assert "- **Sentence:** none made" in markdown and "**Sentence:** `null`" not in markdown


# The seal


def _own_example(stopped):
    """An example document of the report's shape, of this file's own making."""
    return rep._seal(rep._plain({
        "artifact_kind": "tensorquill.single_run_report", "report_schema_version": 1,
        "snapshot": {"generated_at_utc": "2026-12-20T08:30:00Z", "source_kind": "evidence_document",
                     "run_closed_at_snapshot": not stopped, "concurrent_modification_detected": False,
                     "changed_sources": []},
        "scope": {"run_id": "example-run", "rank": 0, "ranks_covered": [0], "single_rank_disclaimer": None},
        "progress": {"run_state": {"state": "unknown" if stopped else "unhealthy", "reasons": []},
                     "freshness": {"stated": stopped, "current": not stopped, "judged_to_step": 460 if stopped else None,
                                   "records_to_step": 480 if stopped else None, "why": "records_newer" if stopped
                                   else None, "unjudged_steps": 20 if stopped else None},
                     "compute_at_risk": {"available": not stopped, "label": "at risk",
                                         **({"hours": 0.5} if not stopped else {"reason": "not in the evidence"})}},
        "incidents": [] if stopped else [{"index": 1, "id": "non_finite@450", "kind": "non_finite", "step": 450,
                                          "record": {"loss": float("inf")}}],
    }, None))


@pytest.mark.parametrize("stopped", [False, True])
def test_an_example_of_each_shape_verifies_by_the_rule_alone(stopped):
    document = _own_example(stopped)
    assert independent_seal(document) == (document["snapshot"]["snapshot_sha256"], document["snapshot"]["snapshot_id"])
    assert document["snapshot"]["snapshot_id"].startswith("tqrep-20261220T083000Z-")
    assert rep._verify(document) == []


def test_a_report_verifies_and_both_identifiers_are_outside_the_hashed_bytes():
    report = report_of()
    assert independent_seal(report) == (report["snapshot"]["snapshot_sha256"], report["snapshot"]["snapshot_id"])
    assert b"snapshot_id" not in rep._canonical_bytes(report) and b"snapshot_sha256" not in rep._canonical_bytes(report)
    assert rep._verify(report, rep._markdown(report)) == []


def test_one_changed_json_value_fails_verification():
    report = report_of()
    report["incidents"][1]["step"] = 42
    assert "snapshot_sha256 is not the digest of the report's canonical bytes" in rep._verify(report)
    assert independent_seal(report)[0] != report["snapshot"]["snapshot_sha256"]


def _shuffled(value, random):
    if isinstance(value, dict):
        items = [(key, _shuffled(item, random)) for key, item in value.items()]
        random.shuffle(items)
        return dict(items)
    if isinstance(value, list):
        return [_shuffled(item, random) for item in value]
    return value


def _floats(value):
    if isinstance(value, dict):
        return [f for v in value.values() for f in _floats(v)]
    if isinstance(value, list):
        return [f for v in value for f in _floats(v)]
    return [value] if isinstance(value, float) else []


_words = st.text(max_size=16)
_numbers = st.one_of(st.integers(-10**6, 10**6), st.floats(allow_nan=True, allow_infinity=True))
_incident = st.fixed_dictionaries({
    "kind": st.sampled_from(["grad_spike", "non_finite", "update_spike", "a_future_kind"]),
    "class": st.sampled_from(["invariant", "anomaly", "observation", "something_else"]),
    "step": st.integers(0, 10**6), "sentence": _words, "value": _numbers})


@settings(derandomize=True, database=None, max_examples=60, deadline=None)
@given(name=_words, incidents=st.lists(_incident, max_size=4), reason=_words, hours=_numbers,
       extra=st.dictionaries(_words, st.one_of(_numbers, _words), max_size=4), random=st.randoms(use_true_random=False))
def test_the_seal_is_the_same_under_any_key_order_and_after_re_rendering_and_no_number_is_left_non_finite(
        name, incidents, reason, hours, extra, random):
    doc = evidence(run={"project": "proj", "name": name, "run_id": "run-7"}, incidents=incidents,
                   not_checked=[{"check": "a_check", "reason": reason}],
                   compute_at_risk={"label": "at risk", "hours": hours}, memory=extra)
    report = report_of(doc)
    held = copy.deepcopy(report)
    rep._markdown(report)
    assert report == held
    reordered = _shuffled(copy.deepcopy(report), random)
    reread = json.loads(json.dumps(reordered, ensure_ascii=False, indent=1))
    for other in (reordered, reread):
        assert rep._canonical_bytes(other) == rep._canonical_bytes(report)
        assert other["snapshot"] == report["snapshot"] and rep._verify(other) == []
    assert independent_seal(report) == (report["snapshot"]["snapshot_sha256"], report["snapshot"]["snapshot_id"])
    assert all(math.isfinite(f) for f in _floats(report))


# The Markdown


def test_markdown_header_numbers_and_headings_agree_with_the_json():
    report = report_of()
    flat = tokens(rep._markdown(report))
    inlines = [t for t in flat if t.type == "inline"]
    header = next(t for t in inlines if "Snapshot ID:" in text_of(t))
    assert codes(header) == [report["snapshot"]["snapshot_id"], report["snapshot"]["snapshot_sha256"], AT]
    assert (f"**Snapshot ID:** `{report['snapshot']['snapshot_id']}` · **JSON SHA-256:** "
            f"`{report['snapshot']['snapshot_sha256']}`") in rep._markdown(report).splitlines()[2]
    headings = [flat[i + 1].content for i, t in enumerate(flat) if t.type == "heading_open"]
    assert headings == ["TensorQuill single-run report", *(h[3:] for h in rep._HEADINGS[:4]),
                        "Incident 1 of 2", "Incident 2 of 2", *(h[3:] for h in rep._HEADINGS[4:])]
    kinds = [codes(t) for t in inlines if text_of(t).startswith("Kind:")]
    assert kinds == [[e["kind"], e["class"], str(e["rank"]), str(e["attempt"]), str(e["step"])]
                     for e in report["incidents"]]
    assert [codes(t) for t in inlines if text_of(t).startswith("Incidents judged:")] == [["2"]]
    assert sum(1 for t in flat if t.type == "list_item_open" and t.markup == ".") == len(report["next_checks"]) == 3


def test_a_changed_number_or_identifier_in_the_markdown_fails_verification():
    report = report_of()
    markdown = rep._markdown(report)
    sid = report["snapshot"]["snapshot_id"]
    assert rep._verify(report, markdown.replace(sid, sid[:-1] + ("0" if sid[-1] != "0" else "1")))
    assert markdown.count("**Step:** `41`") == 1
    assert rep._verify(report, markdown.replace("**Step:** `41`", "**Step:** `42`"))


PLANTED = {
    "email": "someone@example.com", "www": "www.example.com", "web": "https://example.com/a",
    "mailto": "mailto:someone@example.com", "xmpp": "xmpp:a@b.co", "at-decimal": "someone&#64;example.com",
    "at-named": "someone&commat;example.com", "dot-decimal": "someone@example&#46;com",
    "script": "<script>alert(1)</script>", "javascript-link": "[x](javascript:alert(1))",
    "web-link": "[x](https://example.com/)", "image": "![i](https://example.com/i.png)",
    "autolink": "<https://example.com/>", "table-row": "| a | b |", "table-rule": "|---|---|", "heading": "# heading",
    "entity": "&lt;b&gt;", "bidi": "evil\u202etxt.exe", "control": "\x1b[31mred", "line-break": "line\n# injected",
    "emphasis": "**bold** _em_", "backticks": "a ``` b", "backtick-first": "`lead", "backtick-last": "trail`",
    "spaces": "  spaced  ",
}


def _planted(text):
    doc = evidence(run={"project": "proj", "name": text, "run_id": "run-7"})
    doc["incidents"][0]["sentence"] = text
    doc["not_checked"] = [{"check": text, "reason": text}]
    return report_of(doc)


def _outside_code(flat):
    return [t.content for t in flat if t.type == "text"]


@pytest.mark.parametrize("planted", list(PLANTED.values()), ids=list(PLANTED))
def test_run_text_makes_no_link_image_html_heading_or_cell_with_linkify_on(planted):
    flat = tokens(rep._markdown(_planted(planted)))
    assert not [t for t in flat if t.type in ("link_open", "image", "html_inline", "html_block", "table_open")]
    assert sum(t.type == "heading_open" for t in flat) == 1 + 9 + 2
    assert [t.type for t in flat] == [t.type for t in tokens(rep._markdown(_planted(CONTROL)))]


@pytest.mark.parametrize("planted", list(PLANTED.values()), ids=list(PLANTED))
def test_every_value_of_the_run_is_inside_a_code_span_and_nothing_of_it_outside(planted):
    report = _planted(planted)
    flat = tokens(rep._markdown(report))
    assert _outside_code(flat) == _outside_code(tokens(rep._markdown(_planted(CONTROL))))
    run_line = next(t for t in flat if t.type == "inline" and text_of(t).startswith("Run:"))
    assert codes(run_line) == ["run-7", "proj", evidence_common.one_line(report["scope"]["name"])]
    sentence = next(t for t in flat if t.type == "inline" and text_of(t).startswith("Sentence:"))
    assert codes(sentence) == [evidence_common.one_line(report["incidents"][0]["sentence"])]


@settings(derandomize=True, database=None, max_examples=300, deadline=None)
@given(text=st.text(max_size=40))
def test_any_text_becomes_one_code_span_that_holds_it_exactly(text):
    flat = tokens("- **Label:** " + rep._md(text) + "\n")
    item = next(t for t in flat if t.type == "inline")
    assert [c.type for c in item.children if c.type != "text" or c.content] == [
        "strong_open", "text", "strong_close", "text", "code_inline"]
    shown = evidence_common.one_line(text)
    assert codes(item) == [shown if shown else "  "]


def test_signed_urls_and_private_paths_are_scrubbed_before_sealing():
    signed = "https://bucket.example.com/k?X-Amz-Algorithm=AWS4&X-Amz-Signature=abc123"
    private = "/Users/alice/secret/data.bin"
    doc = evidence(run={"project": "proj", "name": f"see {signed}", "run_id": "run-7"})
    doc["incidents"][0]["sentence"] = f"read {private}"
    report = report_of(doc)
    raw = json.dumps(report, ensure_ascii=False) + rep._markdown(report)
    assert "X-Amz-Signature" not in raw and "alice" not in raw
    assert report["scope"]["name"] == "see https://bucket.example.com/k"
    assert report["incidents"][0]["sentence"] == "<redacted:private_path>"


def test_rendering_reads_no_file_and_judges_nothing(monkeypatch):
    report = report_of()
    expected = rep._markdown(report)

    def refuse(*args, **kwargs):
        raise AssertionError("rendering touched a file or a judge")

    for owner, name in ((builtins, "open"), (io, "open"), (os, "open"), (os, "stat"), (os, "listdir"),
                        (pathlib.Path, "open"), (pathlib.Path, "read_text"), (pathlib.Path, "read_bytes"),
                        (pathlib.Path, "exists"), (pathlib.Path, "stat")):
        monkeypatch.setattr(owner, name, refuse)
    from tensorquill import evidence_guidance, evidence_rank
    monkeypatch.setattr(evidence_guidance, "_read_guidance", refuse)
    monkeypatch.setattr(evidence_guidance, "_incident_guidance", refuse)
    monkeypatch.setattr(evidence_rank, "_build_evidence", refuse)
    try:
        rendered = rep._markdown(report)
    finally:
        monkeypatch.undo()
    assert rendered == expected


def report_with_cut_setup():
    """A report whose manifest declared 320 layers and a name of 308 characters: the manifest keeps a prefix of each
    and the report's facts `capture.layers` and `identity.name` carry their value and `field_truncated_size_limit`."""
    doc = build_manifest(run_id="run-7", run_id_source="explicit", name="nightly-" + "n" * 300, project="proj",
                         created_at="2026-12-23T19:00:00Z")
    doc.update(capture={"layers": [f"blocks.{i}.mlp" for i in range(320)]})
    return report_of(manifest=manifest_to_send(doc)[0])


def setup_lines(markdown):
    """Section 2's lines of setup facts, by the names of the fact and of the block that holds it."""
    lines, block = {}, None
    for line in markdown.split("## 2.")[1].split("## 3.")[0].splitlines():
        if not line.startswith("  "):
            block = line
        if line.lstrip(" ").startswith("- `"):
            key = line.lstrip(" ")[3:].split("`")[0]
            lines[(key,) if not line.startswith("  ") else (block[3:].split("`")[0], key)] = line
    return lines


def test_the_markdown_says_a_declared_layer_list_the_manifest_cut_was_cut_and_keeps_the_kept_names():
    report = report_with_cut_setup()
    fact = report["provenance"]["capture"]["layers"]
    assert fact["reason_code"] == "field_truncated_size_limit" and 0 < len(fact["value"]) < 320
    assert setup_lines(rep._markdown(report))[("capture", "layers")] == (
        f"  - `layers`: `declared`: {rep._md(fact['value'])} (`field_truncated_size_limit`)")
    assert rep._verify(report, rep._markdown(report)) == []


def test_a_setup_fact_with_a_value_alone_or_a_reason_alone_reads_as_before():
    """The lines as the Markdown wrote them before a fact with a value and a reason carried both."""
    lines = setup_lines(rep._markdown(report_with_cut_setup()))
    assert lines[("identity", "run_id")] == "  - `run_id`: `declared`: `run-7`"
    assert lines[("identity", "created_at")] == "  - `created_at`: `observed`: `2026-12-23T19:00:00Z`"
    assert lines[("capture", "mode")] == "  - `mode`: `unavailable` (`not_recorded_older_sdk`)"
    assert lines[("identity", "role")] == "  - `role`: `unavailable` (`not_recorded_older_sdk`)"


def test_every_setup_fact_with_a_value_and_a_reason_shown_in_the_markdown_carries_both_on_its_line():
    report = report_with_cut_setup()
    lines = setup_lines(rep._markdown(report))
    held = []
    for block, facts in report["provenance"].items():
        for key, fact in (facts.items() if isinstance(facts, dict) and "state" not in facts else [(None, facts)]):
            place = (block, key) if key is not None else (block,)
            if (isinstance(fact, dict) and "state" in fact and "source" in fact and "value" in fact
                    and fact.get("reason_code") and place in lines):
                assert lines[place].endswith(f": {rep._md(fact['state'])}: {rep._md(fact['value'])} "
                                             f"({rep._md(fact['reason_code'])})"), lines[place]
                held.append(place)
    assert held == [("capture", "layers"), ("identity", "name")]


def test_a_setup_fact_with_a_value_and_no_reason_has_no_bracket_where_the_cut_list_has_one():
    report = report_with_cut_setup()
    lines = setup_lines(rep._markdown(report))
    assert lines[("capture", "layers")].endswith(" (`field_truncated_size_limit`)")
    held = []
    for block, facts in report["provenance"].items():
        for key, fact in (facts.items() if isinstance(facts, dict) and "state" not in facts else [(None, facts)]):
            place = (block, key) if key is not None else (block,)
            if (isinstance(fact, dict) and "state" in fact and "source" in fact and "value" in fact
                    and not fact.get("reason_code") and place in lines):
                assert lines[place] == (f"{'  ' * (len(place) - 1)}- {rep._md(place[-1])}: {rep._md(fact['state'])}: "
                                        f"{rep._md(fact['value'])}"), lines[place]
                held.append(place)
    assert ("identity", "run_id") in held and ("identity", "created_at") in held


# What the evidence holds and what it does not


def test_completed_stopped_and_stale_evidence_from_records(tmp_path):
    done = records_file(tmp_path / "done", "done", rows("done", spike_at=40, nan_at=55))
    sink.write_end_marker(done, run_id="done", rank=0, attempt=1, last_step=59)
    stopped = records_file(tmp_path / "stopped", "stopped", rows("stopped", spike_at=40, nan_at=55))
    sink.write_stop_notice(stopped, run_id="stopped", rank=0, attempt=1, reason="sink_error", step=59)
    completed = report_of(ev.build_evidence(done))
    halted = report_of(ev.build_evidence(stopped))
    stale_doc = ev.build_evidence(done)
    stale_doc["freshness"] = {"current": False, "judged_to_step": 46, "records_to_step": 59, "why": "records_newer"}
    stale = report_of(stale_doc)

    def said(report):
        return {"state": report["progress"]["run_state"]["state"], "ranks": report["scope"]["ranks_covered"],
                "closed": report["snapshot"]["run_closed_at_snapshot"],
                "spans": (report["progress"]["judged_place"]["step"], report["progress"]["stored_place"]["step"]),
                "ids": [e["id"] for e in report["incidents"]],
                "stopped": [(s["rank"], s["reason"]) for s in report["progress"]["capture_stopped"]],
                "groups": [c["group"] for c in report["next_checks"]]}

    assert said(completed) == {"state": "unhealthy", "ranks": [0], "closed": True, "spans": (None, None),
                               "ids": ["grad_spike@40", "non_finite@55"], "stopped": [],
                               "groups": ["invariant", "observation"]}
    assert said(halted)["ids"] == ["grad_spike@40", "non_finite@55"]
    assert said(halted)["closed"] is False and said(halted)["stopped"] == [(0, "sink_error")]
    assert said(halted)["state"] == "unhealthy"
    assert "capture_stopped" in [r["code"] for r in halted["progress"]["run_state"]["reasons"]]
    assert halted["coverage"]["degraded_required_checks"] == completed["coverage"]["degraded_required_checks"] == []
    assert [(s["rank"], s["reason"], s["step"]) for s in halted["progress"]["capture_stopped"]] == [(0, "sink_error", 59)]
    assert said(stale)["spans"] == (46, 59) and stale["progress"]["freshness"]["unjudged_steps"] == 13
    assert stale["progress"]["freshness"]["current"] is False and "unjudged" in stale["incidents_note"]
    for report in (completed, halted, stale):
        assert rep._verify(report, rep._markdown(report)) == []


def test_a_stale_saved_judgment_claims_nothing_after_the_judged_step():
    doc = evidence(incidents=[], freshness={"current": False, "judged_to_step": 12460, "records_to_step": 12480,
                                            "why": "records_newer"},
                   run_state={"state": "unknown", "reasons": [{"state": "unknown", "code": "report_behind",
                                                               "detail": "judged through step 12460"}]})
    del doc["compute_at_risk"]
    doc["run_end"] = {"state": "capture_stopped", "reason": "sink_error"}
    report = report_of(doc)
    assert report["progress"]["freshness"]["unjudged_steps"] == 20
    assert report["progress"]["run_state"]["state"] == "unknown"
    assert report["incidents"] == [] and "unjudged" in report["incidents_note"]
    assert report["progress"]["compute_at_risk"]["available"] is False
    assert report["snapshot"]["run_closed_at_snapshot"] is False
    markdown = rep._markdown(report)
    assert "Not current" in markdown and "healthy" not in markdown.replace("unhealthy", "")


def test_missing_raw_history_is_named_and_never_read_as_not_configured_or_zero():
    report = report_of()
    for name in ("datasets", "checkpoints", "resume_position"):
        assert (report["provenance"][name]["state"], report["provenance"][name]["reason_code"]) == (
            "unavailable", "not_in_saved_evidence")
    assert report["provenance"]["capture"]["batch_plan"]["reason_code"] == "not_in_saved_evidence"
    assert "attempts" not in report and report["checkpoints_and_evaluations"]["evaluations"] is None
    fields = {(limit["section"], limit["field"]): limit["detail"] for limit in report["source_limitations"]}
    assert {("attempts", "attempts"), ("checkpoints_and_evaluations", "evaluations")} <= set(fields)
    line = next(t for t in tokens(rep._markdown(report)) if t.type == "inline" and text_of(t).startswith("Attempts:"))
    assert codes(line) == [fields[("attempts", "attempts")]]


def test_missing_and_stopped_ranks_are_left_out_where_the_source_does_not_give_them():
    scope = report_of()["scope"]
    assert "ranks_missing" not in scope and "ranks_stopped" not in scope
    assert scope["single_rank_disclaimer"] == (
        "This report covers rank 0 alone; the run has 2 ranks, and no other rank's evidence is in it.")


GOLDEN = Path(__file__).with_name("golden")


def test_coverage_buckets_keep_required_pending_and_optional_apart():
    for name, wanted in (("a-resume-after-a-rollback.json", ["resume_data"]),
                         ("a-load-inside-an-attempt-with-a-scheduler-and-without-a-tensor.json",
                          ["resume_state", "resume_lr"])):
        doc = json.loads((GOLDEN / name).read_text(encoding="utf-8"))
        entries = report_of(doc)["coverage"]["degraded_required_checks"]
        assert entries == [{"check": entry["check"], "source": "not_checked", "reason": sanitize_text(entry["reason"]),
                            "detail": None} for entry in doc["not_checked"]]
        assert [entry["check"] for entry in entries] == wanted
    coverage = report_of()["coverage"]
    assert [c["check"] for c in coverage["warming_up_or_pending"]] == ["update_spike"]
    assert [c["check"] for c in coverage["optional_not_configured"]] == ["moe_imbalance"]


def test_compute_at_risk_is_never_made_up():
    doc = evidence()
    del doc["compute_at_risk"]
    assert report_of(doc)["progress"]["compute_at_risk"] == {
        "available": False, "label": "at risk",
        "reason": "The saved evidence holds no compute at risk (a server's stored report leaves it out)."}
    doc["compute_at_risk"] = None
    risk = report_of(doc)["progress"]["compute_at_risk"]
    assert risk["available"] is True and risk["hours"] is None


def test_an_unknown_kind_gets_the_fallback_and_its_class_as_recorded():
    doc = evidence()
    doc["incidents"].append({"kind": "future_kind", "class": "anomaly", "step": 50, "sentence": "something new"})
    entry = report_of(doc)["incidents"][2]
    assert entry["guidance"]["guidance_status"] == "unknown_kind_fallback"
    assert entry["class"] == "anomaly" and entry["id"] == "future_kind@50"


def test_next_checks_recover_coverage_then_invariants_anomalies_and_observations():
    doc = evidence()
    doc["incidents"].append({"kind": "future_kind", "class": "anomaly", "step": 50, "sentence": "something new"})
    checks = report_of(doc)["next_checks"]
    assert [c["group"] for c in checks] == ["coverage_recovery", "invariant", "anomaly", "observation"]
    assert [c["incident"] for c in checks] == [None, 2, 3, 1]


def test_a_lower_bound_is_carried_unchanged_and_the_report_prints_no_count_of_its_own():
    doc = evidence(incidents=[{"kind": "batch_plan_mismatch", "class": "invariant", "category": "total_updates",
                               "step": 60, "rank": 0, "attempt": 1, "reason": "more updates were attempted than the plan has",
                               "planned": 100, "observed": 137, "affected_updates": 37, "lower_bound": True,
                               "sentence": "at least 37 updates more than the plan has"}])
    report = report_of(doc)
    entry = report["incidents"][0]
    assert entry["record"]["lower_bound"] is True
    assert (entry["record"]["observed"], entry["record"]["affected_updates"]) == (137, 37)
    flat = tokens(rep._markdown(report))
    guided = {line for line in (rep._md(g.lstrip(" -")) for g in rep._guide_text._block(entry["guidance"]))}
    own = [codes(t) for t in flat if t.type == "inline" and not text_of(t).startswith(("Sentence:", "Snapshot ID:"))
           and not any(rep._md(c) in guided for c in codes(t))]
    assert own and not [c for line in own for c in line if "137" in c or "37" in c]
    shown = [c for t in flat if t.type == "inline" for c in codes(t) if rep._md(c) in guided]
    assert [c for c in shown if "at least 137" in c] and entry["guidance"]["timing"]["first_affected_step"] is None


def test_an_all_ranks_document_reports_each_group_at_its_own_rank():
    doc = {"run_id": "run-7", "run": {"project": "proj", "name": "n", "run_id": "run-7"}, "judged_ranks": [0, 1],
           "incident_groups": [{"incident": {"kind": "non_finite", "class": "invariant", "step": 9, "rank": 1},
                                "incident_rank": 1, "ranks": [1]}],
           "run_incidents": [], "run_state": {"state": "unhealthy", "reasons": []}}
    report = report_of(doc)
    assert report["scope"]["ranks_covered"] == [0, 1] and report["scope"]["single_rank_disclaimer"] is None
    assert report["evidence_pointers"] == [{"incident": 1, "tool": "get_incident",
                                            "arguments": {"id": "non_finite@9", "rank": 1}}]
    assert rep._verify(report, rep._markdown(report)) == []


def test_the_plain_loop_and_its_lightning_twin_give_the_same_report(tmp_path):
    if find_spec("lightning") is None:
        pytest.skip("Lightning is not installed")
    actual, plain = tmp_path / "integration" / "twins.rank0.jsonl", tmp_path / "plain" / "twins.rank0.jsonl"
    worker = Path(__file__).with_name("_integration_training.py").resolve()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(worker.parents[1] / "src"), os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, worker, "lightning", actual, plain], cwd=tmp_path, env=env, check=True, timeout=120)
    made = []
    for path in (actual, plain):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for index, record in enumerate(records):
            record["attempt"], record["ts"] = 1, float(index)
            for key in ("data_wait", "step_time"):
                record.pop(key, None)
        report = report_of(ev.build_evidence(records))
        made.append((rep._canonical_bytes(report), report["snapshot"]["snapshot_id"], rep._markdown(report)))
    assert made[0] == made[1]


def test_each_check_not_made_is_one_entry_in_every_golden_document():
    paths = sorted(GOLDEN.glob("*.json"))
    assert paths
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        named = {entry.get("check") for entry in doc.get("not_checked") or () if isinstance(entry, dict)}
        kinds = {check.get("check") or kind for kind, check in (doc.get("kind_checks") or {}).items()
                 if isinstance(check, dict) and check.get("value") == "unavailable"}
        entries = report_of(doc)["coverage"]["degraded_required_checks"]
        assert len(entries) == len(named | kinds), path.name
        assert "not_checked" not in [entry["check"] for entry in entries], path.name


def test_an_all_ranks_document_names_each_stopped_rank_and_the_ranks_it_covers(tmp_path):
    folder = tmp_path / "two"
    first = records_file(folder, "two", rows("two", spike_at=40))
    sink.write_end_marker(first, run_id="two", rank=0, attempt=1, last_step=59)
    second = folder / "two.rank1.jsonl"
    second.write_text("".join(json.dumps(dict(r, rank=1)) + "\n" for r in rows("two", steps=46)), encoding="utf-8")
    sink.write_stop_notice(second, run_id="two", rank=1, attempt=1, reason="sink_error", step=45)
    doc = ev.all_ranks_evidence(folder)
    report = report_of(doc)
    assert report["progress"]["capture_stopped"] == [{"rank": 1, "reason": "sink_error", "detail": None, "step": 45}]
    scope = report["scope"]
    assert (scope["ranks_covered"], scope["world_size_expected"], scope["ranks_missing"], scope["ranks_stopped"]) == (
        [0, 1], 2, [], [1])
    assert "capture stopped" in report["incidents_note"]
    markdown = rep._markdown(report)
    line = next(t for t in tokens(markdown) if t.type == "inline" and text_of(t).startswith("Capture stopped:"))
    assert codes(line) == ["1", "45", "sink_error"]
    assert rep._verify(report, markdown) == []


def test_the_guidance_inside_the_report_passes_the_sanitizer():
    doc = evidence(incidents=[{"kind": "non_finite", "class": "invariant", "step": 41, "rank": 0, "attempt": 1,
                               "layers": {"/Users/alice/secret.bin": 1.0}, "sentence": "not finite"}])
    report = report_of(doc)
    assert report["incidents"][0]["guidance"] is not None
    assert "/Users/alice" not in json.dumps(report) and "/Users/alice" not in rep._markdown(report)


def test_an_incident_of_an_unknown_class_is_ranked_after_the_observations():
    doc = evidence(incidents=[{"kind": "grad_spike", "class": "something_else", "step": 3, "sentence": "a"},
                              {"kind": "grad_spike", "class": "observation", "step": 4, "sentence": "b"}])
    checks = [check for check in report_of(doc)["next_checks"] if check["incident"] is not None]
    assert [(check["group"], check["incident"]) for check in checks] == [("observation", 2), ("other", 1)]


def test_freshness_that_does_not_say_current_is_never_shown_as_current():
    for fresh in ({"judged_to_step": 5, "records_to_step": 9}, {"current": "yes", "judged_to_step": 5, "records_to_step": 9}):
        markdown = rep._markdown(report_of(evidence(freshness=fresh)))
        line = next(line for line in markdown.splitlines() if line.startswith("- **Freshness:**"))
        assert line.startswith("- **Freshness:** Not current"), line


def test_a_part_of_another_shape_than_the_writer_gives_is_refused_by_name():
    for part, value in (("run_state", "bad"), ("compute_at_risk", {"available": False}), ("not_checked", 5),
                        ("run_state", {"state": "healthy", "reasons": 5})):
        with pytest.raises(ValueError, match=f"evidence's {part}"):
            report_of(evidence(**{part: value}))
    with pytest.raises(ValueError, match="evidence's judged_ranks"):
        report_of({"run_id": "r", "judged_ranks": 5, "incident_groups": [], "run_state": {"state": "unknown"}})
    report = report_of()
    del report["scope"]
    assert "the report has no scope" in rep._verify(report, "x")


def _ranks(folder, stops=(), *, nan_on=1, empty=None):
    """Ranks 0 and 1 of a local run, one layer not finite on `nan_on` at step 30; each rank of `stops` (rank, reason,
    step) stopped there, the others closed; `empty`, a rank whose file holds nothing."""
    folder.mkdir(parents=True, exist_ok=True)
    stopped = {rank: (reason, step) for rank, reason, step in stops}
    for rank in sorted({0, 1, *stopped}):
        path = folder / f"two.rank{rank}.jsonl"
        steps = 60 if rank not in stopped else stopped[rank][1] + 1
        records = [dict(r, rank=rank) for r in rows("two", steps=steps, nan_at=30 if rank == nan_on else None)]
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        if rank in stopped:
            sink.write_stop_notice(path, run_id="two", rank=rank, attempt=1, reason=stopped[rank][0],
                                   step=stopped[rank][1])
        else:
            sink.write_end_marker(path, run_id="two", rank=rank, attempt=1, last_step=steps - 1)
    if empty is not None:
        (folder / f"two.rank{empty}.jsonl").write_text("", encoding="utf-8")
    return folder


def _says_its_figure(doc):
    report = report_of(doc)
    markdown = rep._markdown(report)
    assert rep._verify(report, markdown) == []
    held, risk = doc.get("compute_at_risk"), report["progress"]["compute_at_risk"]
    line = next(line for line in markdown.splitlines() if line.startswith("- **Compute at risk:**"))
    assert "`null` hours" not in line, line
    figure = (held or {}).get("rank_hours", (held or {}).get("hours"))
    if figure is not None:
        assert (risk.get("rank_hours"), risk.get("unit")) == (held.get("rank_hours"), held.get("unit"))
        assert rep._md(figure) in line, line
    return report


def test_the_document_each_writer_gives_makes_a_report_that_says_its_figure(tmp_path):
    for name, stops, empty in (("plain", (), None), ("stopped", ((1, "sink_error", 50),), None),
                               ("missing", ((1, "sink_error", 50),), 2)):
        doc = ev.all_ranks_evidence(_ranks(tmp_path / name, stops, empty=empty))
        assert isinstance(doc["compute_at_risk"]["rank_hours"], float), (name, doc["compute_at_risk"])
        report = _says_its_figure(doc)
        assert report["scope"]["ranks_stopped"] == [rank for rank, _, _ in stops]
        if empty is not None:
            assert empty in report["scope"]["ranks_missing"] or empty not in doc.get("unknown_ranks", ()), doc.get("unknown_ranks")
    one = ev.build_evidence(_ranks(tmp_path / "one", nan_on=0) / "two.rank0.jsonl")
    assert one["compute_at_risk"]["hours"] is not None
    _says_its_figure(one)


def test_the_store_read_through_the_server_makes_a_report_that_says_its_figure(tmp_path):
    from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
    if not (HAS_BINARY and HAS_PYARROW):
        pytest.skip("needs the tensorquill-server binary and pyarrow")

    folder = _ranks(tmp_path / "records")
    served = Served(tmp_path, folder, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "two", {0: 59, 1: 59}), "both ranks judged")
        doc = ev.all_ranks_evidence(served.store / "two")
    finally:
        assert served.stop() == 0, served.said()
    _says_its_figure(doc)


def test_each_stopped_rank_is_a_next_check_to_recover_first_and_is_named_in_section_3(tmp_path):
    one = ev.build_evidence(_ranks(tmp_path / "one", ((0, "sink_error", 50),), nan_on=None) / "two.rank0.jsonl")
    cases = [(one, [(0, "sink_error", 50)]),
             (ev.all_ranks_evidence(_ranks(tmp_path / "two", ((1, "sink_error", 51), (2, "queue_full", 52)))),
              [(1, "sink_error", 51), (2, "queue_full", 52)]),
             (ev.all_ranks_evidence(_ranks(tmp_path / "all", ((0, "queue_full", 40), (1, "sink_error", 45)))),
              [(0, "queue_full", 40), (1, "sink_error", 45)])]
    for doc, stops in cases:
        report = report_of(doc)
        checks = report["next_checks"]
        first = checks[:len(stops)]
        assert [(c["group"], c["reason"], c["incident"]) for c in first] == [
            ("coverage_recovery", reason, None) for _, reason, _ in stops]
        assert [c["action"] for c in first] == [
            f"Recover the capture of rank {rank}, stopped at step {step}" for rank, _, step in stops]
        assert [c["priority"] for c in checks] == list(range(1, len(checks) + 1))
        assert all(set(c) == {"priority", "group", "action", "reason", "incident"} for c in checks)
        markdown = rep._markdown(report)
        line = next(t for t in tokens(markdown) if t.type == "inline"
                    and text_of(t).startswith("Degraded or unavailable required checks:"))
        assert codes(line) == [str(len(report["coverage"]["degraded_required_checks"])),
                               json.dumps([rank for rank, _, _ in stops])]
        assert rep._verify(report, markdown) == []


@pytest.mark.parametrize("step", [None, "50", True])
def test_a_stop_whose_step_is_not_given_says_the_step_is_not_known(step):
    stop = {"state": "capture_stopped", "reason": "sink_error", **({} if step is None else {"step": step})}
    checks = report_of(evidence(rank=1, run_end=stop))["next_checks"]
    assert checks[0]["action"] == "Recover the capture of rank 1, stopped at a step the saved evidence does not give"


@pytest.mark.parametrize("step, said", [(None, None), ("7", None), (True, None), (7, 7)])
def test_the_progress_line_and_the_next_check_agree_on_whether_a_stop_step_is_known(step, said):
    stop = {"state": "capture_stopped", "reason": "sink_error", **({} if step is None else {"step": step})}
    report = report_of(evidence(rank=1, run_end=stop))
    line = next(t for t in rep._markdown(report).split("\n") if t.startswith("- **Capture stopped:**"))
    if said is None:
        assert "at a step the saved evidence does not give" in line and "at step" not in line
        assert report["next_checks"][0]["action"].endswith("stopped at a step the saved evidence does not give")
    else:
        assert "at step `7`" in line and report["next_checks"][0]["action"].endswith("stopped at step 7")
