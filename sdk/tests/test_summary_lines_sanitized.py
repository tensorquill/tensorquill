"""The lines the evidence command printed before it printed guidance (the summary of `incident_summary`, the lines for
checks not made, the run's end and the `Run state:` line), with every string of the run passed through the text
cleaner of the readers (`manifest._safe_text`) before the one-line formatting, and every line that holds nothing the
cleaner replaces as it was."""

from __future__ import annotations

import copy
import json
import sys
import time

import pytest

from tensorquill import evidence_common, evidence_status, evidence_summary, manifest
from tensorquill.evidence_all_ranks import combine_rank_evidence
from tensorquill.evidence_common import one_line
from tensorquill.evidence_summary import incident_summary

import _guidance_cases as cases
from test_guidance_catalog import COMPLETE, INCOMPLETE
from test_guidance_cli import BARE_QUERY, BIDI, LOCAL, LONG, MARKUP, SIGNED, TOKEN, Handed, command, hostile_evidence

PRIVATE = ((SIGNED, ("PLANTEDSIG9f2c", "PLANTEDCRED", "X-Amz")), (TOKEN, ("PLANTED-not",)),
           (BARE_QUERY, ("PLANTEDSIG",)), (LOCAL, ("planted-person", "secret-project")))
KEPT = (BIDI, MARKUP, LONG)
BENIGN = "kept-name"
ONE_RANK = ("kind", "scalar name", "not_checked reason", "reference", "non-finite names", "run end", "writers", "slices",
            "pause phase")
FIELDS = (*ONE_RANK, *(f"all ranks: {where}" for where in ("kind", "not_checked reason", "reference", "non-finite names")))


def planted(value, where):
    """A document in which `value` stands in a field that a line of the summary prints."""
    if where.startswith("all ranks: "):
        return {**combine_rank_evidence({0: planted(value, where.removeprefix("all ranks: "))}), "view": "all_ranks"}
    if where in ("kind", "scalar name", "not_checked reason", "reference"):
        return hostile_evidence(value, where)
    if where == "non-finite names":
        evidence = cases.COMPLETE["non_finite"]()
        (incident,) = evidence["incidents"]
        incident["layers"], incident["gradients"] = [value], [value]
        return evidence
    evidence = cases.COMPLETE["grad_spike"]()
    if where == "run end":
        evidence["run_end"] = {"state": "closed", "outcome": "raised", "exception": value}
    elif where == "writers":
        evidence["writers"] = {"detail": value}
    elif where == "slices":
        evidence["slices"] = {"words": value}
    elif where == "pause phase":
        evidence["watchdog"] = {"pauses": {value: {"max_seconds": 5.0, "count": 1}}, "recommended_silent_seconds": 10.0}
    else:
        raise AssertionError(where)
    return evidence


def summary_lines(evidence):
    before = copy.deepcopy(evidence)
    lines = incident_summary(evidence).split("\n")
    assert evidence == before
    return lines


@pytest.mark.parametrize("where", FIELDS)
def test_a_private_value_in_a_field_a_summary_line_prints_never_reaches_it_and_the_line_still_names_the_incident(where):
    benign = summary_lines(planted(BENIGN, where))
    assert any(BENIGN in line for line in benign), where
    for value, secrets in PRIVATE:
        lines = summary_lines(planted(value, where))
        for line in lines:
            assert line.isprintable(), (where, line)
            for secret in secrets:
                assert secret not in line, (where, secret, line)
        assert lines == summary_lines(planted(manifest._safe_text(value, ()), where)), where
        assert len(lines) == len(benign), where
        for at, line in enumerate(benign):
            if BENIGN in line:
                assert lines[at].startswith(line[:line.index(BENIGN)]), (where, lines[at])


@pytest.mark.parametrize("where", FIELDS)
def test_a_value_the_sanitizer_keeps_is_printed_as_before_whole_and_on_one_line(where):
    for value in KEPT:
        assert manifest.sanitize_text(value) == value
        lines = summary_lines(planted(value, where))
        assert all(line.isprintable() for line in lines), where
        if not where.endswith("reference"):
            assert any(one_line(value) in line for line in lines), where


def test_the_order_is_the_sanitizer_then_the_one_line_formatting():
    hidden = "loss\n/home/planted-person/x"
    assert manifest.sanitize_text(one_line(hidden)) == one_line(hidden), "one_line first would hide the path"
    for where in ("kind", "writers", "all ranks: not_checked reason"):
        lines = summary_lines(planted(hidden, where))
        assert not any("planted-person" in line for line in lines), where


def test_two_keys_that_become_the_same_mark_keep_both_entries():
    evidence = planted(LOCAL, "pause phase")
    evidence["watchdog"]["pauses"]["/home/planted-person/other"] = {"max_seconds": 7.0, "count": 2}
    (line,) = [line for line in summary_lines(evidence) if line.startswith("Pauses the job reported: ")]
    assert "<redacted:private_path> up to 5 s (1x), <redacted:private_path> #2 up to 7 s (2x)." in line
    assert "planted-person" not in line


def test_two_private_frames_stay_two_places_and_one_frame_stays_one_place():
    evidence = COMPLETE["job_stalled"]()
    (incident,) = [hit for hit in evidence["incidents"] if hit["kind"] == "job_stalled"]
    frame = {"function": "all_reduce", "line": 12}
    incident["stuck_at"] = [{"rank": 1, **frame, "file": LOCAL}, {"rank": 2, **frame, "file": "/home/planted-person/b.py"},
                            {"rank": 3, **frame, "file": LOCAL}]
    (line,) = [line for line in summary_lines(evidence) if "Last stack: " in line]
    assert ("Last stack: ranks 1, 3: main thread in `all_reduce` (<redacted:private_path>:12); rank 2: main thread in"
            " `all_reduce` (<redacted:private_path> #2:12).") in line
    assert "planted-person" not in line


def test_the_run_state_line_cleans_its_reasons_and_keeps_a_clean_one_as_it_was():
    def state(detail):
        return {"run_state": {"state": "degraded", "reasons": [{"state": "degraded", "code": "planted", "detail": detail}]}}

    assert evidence_status.run_state_line(state("rank 1 stopped")) == "Run state: degraded (rank 1 stopped)"
    assert evidence_status.run_state_line(state(BIDI)) == one_line(f"Run state: degraded ({BIDI})")
    for value, secrets in PRIVATE:
        line = evidence_status.run_state_line(state(value))
        assert line == f"Run state: degraded ({manifest._safe_text(value, ())})"
        assert not any(secret in line for secret in secrets)


def test_lines_with_nothing_private_are_byte_for_byte_those_made_without_the_sanitizer(monkeypatch):
    examples = [make() for made in (COMPLETE, INCOMPLETE) for make in made.values()]
    examples += [{**combine_rank_evidence({0: make()}), "view": "all_ranks"} for make in COMPLETE.values()]
    assert len(examples) == 141
    made = [incident_summary(evidence) for evidence in examples]
    states = [evidence_status.run_state_line(evidence) for evidence in examples]
    planted_by_the_cases = cases.future_evidence()
    private = incident_summary(planted_by_the_cases)
    monkeypatch.setattr(evidence_common, "_sanitized_copy", lambda value, own=(): (value, {}))
    assert made == [incident_summary(evidence) for evidence in examples]
    assert states == [evidence_status.run_state_line(evidence) for evidence in examples]
    assert private != incident_summary(planted_by_the_cases) and "sk-PLANTED" not in private


def planted_records(layer=LOCAL):
    """Records whose layer output is not finite at step 7, the layer named by a private path."""
    rows = cases.no_batch_records()
    for row in rows:
        if "layers" in row:
            row["layers"] = {layer if name == "blocks.0" else name: stats for name, stats in row["layers"].items()}
    return "".join(json.dumps(row) + "\n" for row in rows)


def assert_told_without_the_path(lines):
    assert not any("planted-person" in line or "secret-project" in line for line in lines), lines
    assert any(line.startswith("NaN or Inf at step 7 in <redacted:private_path>") or
               line.startswith("  - NaN or Inf at step 7 in <redacted:private_path>") for line in lines), lines


def test_one_look_and_every_rank_print_the_layer_s_private_path_as_the_mark_and_write_the_document_as_before(tmp_path):
    records, out = tmp_path / "run.rank0.jsonl", tmp_path / "out.json"
    records.write_text(planted_records())
    lines = command(tmp_path, str(records), "-o", str(out))
    assert_told_without_the_path(lines)
    assert LOCAL in out.read_text()
    folder = tmp_path / "tensorquill-out"
    folder.mkdir()
    for rank in (0, 1):
        (folder / f"guide.rank{rank}.jsonl").write_text(
            "".join(json.dumps({**json.loads(row), "rank": rank}) + "\n" for row in planted_records().splitlines()))
    every = command(tmp_path, str(folder), "--rank", "all", "-o", str(tmp_path / "all.json"))
    assert_told_without_the_path(every)
    assert LOCAL in (tmp_path / "all.json").read_text()


def test_watching_prints_the_layer_s_private_path_as_the_mark(tmp_path, monkeypatch, capsys):
    from tensorquill import evidence as command_module, evidence_watch

    records, out = tmp_path / "run.rank0.jsonl", tmp_path / "evidence.json"
    records.write_text(planted_records())
    watch = evidence_watch.watch

    class Clock:
        def __getattr__(self, name):
            return getattr(time, name)

        def sleep(self, seconds):
            pass

    monkeypatch.setattr(evidence_watch, "time", Clock())
    monkeypatch.setattr(evidence_watch, "watch",
                        lambda *given, **options: watch(*given, **{**options, "polls": 2, "trigger": Handed()}))
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(records), "-o", str(out), "--watch", "--interval", "0"])
    command_module.main()
    lines = capsys.readouterr().out.split("\n")
    assert_told_without_the_path(lines)
    assert any(line.startswith("Run state: ") for line in lines)
    assert LOCAL in out.read_text()


def test_a_sentence_is_kept_up_to_its_first_private_path_and_a_name_is_replaced_whole():
    evidence = planted("loaded /home/planted-person/x.pt at step 3", "writers")
    assert "Writers: loaded <redacted:private_path>." in summary_lines(evidence)
    assert "Logged at step 30: <redacted:private_path> 1" in "\n".join(summary_lines(planted(LOCAL, "scalar name")))


def test_the_paths_the_command_was_called_with_are_kept_and_a_path_under_them_is_not(tmp_path):
    typed = str(tmp_path / "typed")
    said = f"read {typed} and {typed}/under/x.json"
    evidence = planted(said, "writers")
    kept = evidence_summary._summary(evidence, None, (typed,)).split("\n")
    assert f"Writers: read {typed} and <redacted:private_path>." in kept
    assert "Writers: read <redacted:private_path>." in summary_lines(evidence)
    state = {"run_state": {"state": "degraded", "reasons": [{"state": "degraded", "code": "planted", "detail": said}]}}
    assert evidence_status.run_state_line(state, (typed,)) == f"Run state: degraded (read {typed} and <redacted:private_path>)"
    records, missing = tmp_path / "run.rank0.jsonl", tmp_path / "no-such-traincheck" / "summary.json"
    records.write_text(planted_records())
    lines = command(tmp_path, str(records), "-o", str(tmp_path / "out.json"), "--traincheck", str(missing))
    (line,) = [line for line in lines if line.startswith("Not checked (traincheck): ")]
    assert str(missing) in line and "<redacted:private_path>" not in line, line
    assert_told_without_the_path(lines)


def test_watching_one_rank_and_every_rank_keep_the_paths_the_command_was_called_with(tmp_path, monkeypatch, capsys):
    """The two other places the summary is printed from, `--watch` on one rank and `--rank all` (watched or not), keep
    a path the command was called with where it stands whole, as the one look does: here a layer named by the path of
    the records the command reads."""
    from tensorquill import evidence as command_module, evidence_watch

    records = tmp_path / "run.rank0.jsonl"
    records.write_text(planted_records(str(records)))
    watch = evidence_watch.watch

    class Clock:
        def __getattr__(self, name):
            return getattr(time, name)

        def sleep(self, seconds):
            pass

    monkeypatch.setattr(evidence_watch, "time", Clock())
    monkeypatch.setattr(evidence_watch, "watch",
                        lambda *given, **options: watch(*given, **{**options, "polls": 2, "trigger": Handed()}))
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(records), "-o", str(tmp_path / "evidence.json"), "--watch",
                                      "--interval", "0"])
    command_module.main()
    watched = capsys.readouterr().out.split("\n")
    folder = tmp_path / "tensorquill-out"
    folder.mkdir()
    for rank in (0, 1):
        (folder / f"guide.rank{rank}.jsonl").write_text("".join(
            json.dumps({**json.loads(row), "rank": rank}) + "\n" for row in planted_records(str(folder)).splitlines()))
    every = command(tmp_path, str(folder), "--rank", "all", "-o", str(tmp_path / "all.json"))
    for lines, typed in ((watched, records), (every, folder)):
        assert not any("<redacted:private_path>" in line for line in lines), lines
        assert any(line.startswith(f"NaN or Inf at step 7 in {typed}") or
                   line.startswith(f"  - NaN or Inf at step 7 in {typed}") for line in lines), lines


def test_a_document_nested_a_thousand_levels_or_holding_itself_does_not_raise():
    deep = []
    for _ in range(1000):
        deep = [deep]
    looped = {"incidents": [], "writers": {"detail": "kept"}}
    looped["loop"] = looped
    for evidence in ({"incidents": [], "extra": deep}, looped, {"incidents": [], "writers": {"detail": deep}}):
        assert incident_summary(evidence).startswith("No incidents detected.")
        assert evidence_status.run_state_line({"run_state": {"state": "healthy", "extra": deep}}) == "Run state: healthy"
    copied, _ = evidence_common._sanitized_copy(looped)
    assert copied["loop"] == evidence_common._TOO_DEEP and copied["writers"] == {"detail": "kept"}
    level, depth = evidence_common._sanitized_copy({"extra": deep})[0]["extra"], 2
    while isinstance(level, list):
        level, depth = level[0], depth + 1
    assert level == evidence_common._TOO_DEEP and depth == 101
