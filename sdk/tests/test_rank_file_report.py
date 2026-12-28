"""The report of one rank's records file, plain or gzip, read offline by the one Python judge.

Every expected value below is worked out from the timeline each case plants, never from the code. The rollback
(`_rollback`): attempt 101 writes steps 11,995 to 12,490; attempt 202 resumes from the save after step 11,999, so it
writes 12,000 to 12,485, and its update at 12,480 has a training loss that is not finite while the logged trainer loss
there is finite. A scalar-only evaluation is logged at step 20,000 by attempt 202. So: attempt 101 is superseded from
step 12,000, its 491 rows 12,000..12,490 rolled back; attempt 202 is active through 12,485 and, recording no resume of
its own, reads `resume_source` "not_recorded"; the stored and judged place is (202, 12,485); the non-finite update is
(rank 0, attempt 202, step 12,480), written once there; the evaluation is at 20,000, attached to nothing, and moves
nothing. The files are written by capture's own writer (`sink.JsonlSink`), one session a write per attempt, as a
resumed job appends to its file.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
from _report_names import names, tied

from tensorquill import evidence_records as _ev_records
from tensorquill import evidence_report as _ev_report
from tensorquill import manifest as _manifest
from tensorquill import sink

SRC = Path(__file__).resolve().parents[1] / "src"
RUN = "rb"
FIRST, SECOND = 101, 202
RESUMED_AT, ROLLED, FIRST_LAST, SECOND_LAST, LATE = 12000, 12480, 12490, 12485, 20000
AT = "2026-12-25T00:00:00Z"


def _row(step: int, attempt: int, ts: float, rank: int = 0, **fields) -> dict:
    return {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": attempt, "step": step, "ts": ts,
            "microbatches": 1, "grad_norm": 1.0, "step_skipped": False,
            "training_loss": {"name": "objective", "value": 2.0, "contributions": 1},
            "scalars": {"loss": 2.0}, **fields}


def _scalar(step: int, attempt: int, seq: int, ts: float, names=("eval/loss",)) -> dict:
    return {"schema_version": 2, "record": "scalars", "run_id": RUN, "rank": 0, "attempt": attempt, "step": step,
            "seq": seq, "ts": ts, "scalars": {name: 1.5 for name in names}}


def _rollback(late: bool = True) -> list[dict]:
    rows, ts = [], 1_700_000_000.0
    for step in range(11995, FIRST_LAST + 1):
        rows.append(_row(step, FIRST, ts))
        ts += 1
    for step in range(RESUMED_AT, SECOND_LAST + 1):
        bad = {"training_loss": {"name": "objective", "value": "nan", "contributions": 1}} if step == ROLLED else {}
        rows.append(_row(step, SECOND, ts, **bad))
        ts += 1
    if late:
        rows.append(_scalar(LATE, SECOND, 0, ts))
    return rows


def _write(folder: Path, rows: list[dict], form: str = "plain", name: str = f"{RUN}.rank0") -> Path:
    """The rows through capture's own writer, in the form the file's name gives, one session a write per attempt."""
    path = folder / (f"{name}.jsonl.gz" if form == "gzip" else f"{name}.jsonl")
    for attempt in dict.fromkeys(r["attempt"] for r in rows):
        writer = sink.JsonlSink(path)
        writer.write([r for r in rows if r["attempt"] == attempt])
        writer.close()
    return path


def _cli(folder: Path, *args: str) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-B", "-m", "tensorquill", "report", *args], cwd=folder, env=env,
                          capture_output=True, text=True, timeout=120)


def _folder(tmp_path: Path) -> Path:
    folder = tmp_path / "out"
    folder.mkdir()
    return folder


def _report(path: Path) -> dict:
    report, _ = _ev_report._rank_file_report(path, generated_at_utc=AT)
    assert _ev_report._verify(report, _ev_report._markdown(report)) == []
    return report


@pytest.fixture(params=["plain", "gzip"])
def rolled(request, tmp_path):
    folder = _folder(tmp_path)
    path = _write(folder, _rollback(), request.param)
    done = _cli(folder, str(path), "-o", str(tmp_path / "rep"))
    assert done.returncode == 0, done.stderr
    report = json.loads((tmp_path / "rep.report.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "rep.report.md").read_bytes()
    assert _ev_report._check_published((tmp_path / "rep.report.json").read_bytes(), markdown) == []
    return report, markdown.decode("utf-8")


# --- The rollback to 12,480, clean and stopped ------------------------------------------------------------------


def test_a_rollback_to_12480_names_the_second_attempt_and_keeps_the_first_as_superseded(rolled):
    report, markdown = rolled
    assert report["snapshot"]["source_kind"] == "rank_file"
    [found] = [i for i in report["incidents"] if i["kind"] == "non_finite"]
    assert (found["id"], found["rank"], found["attempt"], found["step"], found["occurrences"]) == (
        f"non_finite@{ROLLED}", 0, SECOND, ROLLED, 1)
    assert "occurrences_note" not in found
    assert report["attempts"] == [
        {"attempt": FIRST, "first_step": 11995, "last_step": FIRST_LAST, "status": "superseded_from_step",
         "superseded_from_step": RESUMED_AT, "superseded_rows": FIRST_LAST - RESUMED_AT + 1},
        {"attempt": SECOND, "first_step": RESUMED_AT, "last_step": SECOND_LAST, "status": "active",
         "resume_source": "not_recorded"},
    ]
    loss = report["learning_and_numerics"]["carried"]["training_loss"]["first_non_finite"]
    assert (loss["attempt"], loss["step"], loss["value"]) == (SECOND, ROLLED, "nan")
    assert found["record"]["scalars"]["loss"]["value"] == 2.0
    assert "superseded_rows" not in json.dumps({k: v for k, v in report.items() if k != "attempts"})
    assert "- **Source:** one rank's records file, judged here by the Python detectors with the default" in markdown
    assert f"- **Attempt** `{FIRST}`: steps `11995` to `{FIRST_LAST}` · superseded from step `{RESUMED_AT}`, `491` rows" \
           in markdown


def test_the_guidance_of_the_12480_incident_names_its_attempt(rolled):
    report, _ = rolled
    [found] = [i for i in report["incidents"] if i["kind"] == "non_finite"]
    place = found["guidance"]["location"]
    assert (place["attempt"], place["attempt_known"]) == (SECOND, True)
    said = json.dumps(found["guidance"]).lower()
    assert "names no attempt" not in said and "attempt is not known" not in said


def test_a_late_scalar_at_20000_moves_no_training_place_and_is_attached_to_nothing(rolled):
    report, markdown = rolled
    assert report["progress"]["stored_place"] == {"attempt": SECOND, "step": SECOND_LAST}
    assert report["progress"]["judged_place"] == {"attempt": SECOND, "step": SECOND_LAST}
    assert report["progress"]["freshness"]["unjudged_steps"] == 0
    assert report["checkpoints_and_evaluations"]["evaluations"] == [
        {"attempt": SECOND, "step": LATE, "seq": 0, "names": ["eval/loss"], "superseded": False,
         "association": "unassociated_no_verified_checkpoint_match"}]
    assert not [x for x in report["source_limitations"] if x["field"] in ("attempts", "evaluations")]
    assert f'  - `1` of attempt `{SECOND}` at step `{LATE}`: `["eval/loss"]` · attached to no checkpoint' in markdown


def test_a_clean_rank_file_says_its_run_closed_and_no_stop(tmp_path):
    path = _write(_folder(tmp_path), _rollback())
    sink.write_end_marker(path, run_id=RUN, rank=0, attempt=SECOND, last_step=SECOND_LAST)
    report = _report(path)
    assert report["snapshot"]["run_closed_at_snapshot"] is True
    assert report["progress"]["capture_stopped"] == []
    assert report["progress"]["stored_place"] == {"attempt": SECOND, "step": SECOND_LAST}


def test_a_stopped_rank_file_says_where_its_capture_stopped(tmp_path):
    path = _write(_folder(tmp_path), _rollback())
    assert sink.write_stop_notice(path, run_id=RUN, rank=0, attempt=SECOND, reason="sink_error", step=SECOND_LAST)
    report = _report(path)
    assert report["snapshot"]["run_closed_at_snapshot"] is False
    assert [(s["rank"], s["reason"], s["step"]) for s in report["progress"]["capture_stopped"]] == [
        (0, "sink_error", SECOND_LAST)]
    assert report["progress"]["stored_place"] == {"attempt": SECOND, "step": SECOND_LAST}


# --- What each incident says of itself -------------------------------------------------------------------------


def _judge_said(records: list[dict], attempt: int, last_step: int) -> dict:
    """(proven, sentence) of each incident, by kind and step, in the report the judge makes of the same records."""
    from tensorquill import judge as _judge
    from tensorquill.evidence_rank import RankJudge

    judge = RankJudge(rank=0)
    judge.feed(records)
    made = _judge.report_from_evidence(judge.evidence(), attempt=attempt, last_step=last_step, steps=len(records))
    return {(i["kind"], i["step"]): (i.get("proven"), i.get("sentence")) for i in made["incidents"]}


def test_each_incident_of_a_rank_file_carries_its_proven_tier_and_the_judge_s_sentence(tmp_path):
    """Steps 5 and 6 written twice in one attempt: `repeated_steps`, which the table holds as proven on a GPU run;
    the training loss not finite at step 10: `non_finite` by its training-loss branch, proven on CPU only. Each
    sentence is the one the judge's report of the same records gives, in the JSON and the Markdown."""
    nan = {"training_loss": {"name": "objective", "value": "nan", "contributions": 1}}
    rows = ([_row(s, FIRST, float(s)) for s in range(7)] + [_row(5, FIRST, 7.5), _row(6, FIRST, 7.6)]
            + [_row(s, FIRST, float(s) + 1, **(nan if s == 10 else {})) for s in range(7, 14)])
    path = _write(_folder(tmp_path), rows)
    report = _report(path)
    said = _judge_said(rows, FIRST, 13)
    assert sorted(said) == [("non_finite", 10), ("repeated_steps", 5)]
    assert {(e["kind"], e["step"]): e["proven"] for e in report["incidents"]} == {
        ("non_finite", 10): "cpu", ("repeated_steps", 5): "gpu"}
    markdown = _ev_report._markdown(report)
    for entry in report["incidents"]:
        proven, sentence = said[(entry["kind"], entry["step"])]
        assert (entry["proven"], entry["sentence"]) == (proven, sentence)
        assert isinstance(sentence, str) and f"step {entry['step']}" in sentence
        assert f"- **Sentence:** {_ev_report._md(sentence)}" in markdown
    assert "**Sentence:** `null`" not in markdown


@pytest.mark.parametrize("name,private", [
    ("../zqmadeup-secret/blk", "zqmadeup"), ("x\t/home/zqmadeup/a", "zqmadeup"), ("x\n/home/zqmadeup/b", "zqmadeup"),
    ("x\r~/zqmadeup/f", "zqmadeup"), ("/home/zqmadeup/e", "zqmadeup"),
    ("https://bucket.example.com/zq/b.bin?sv=2020&sig=zqfakesig&se=1", "zqfakesig"),
    ("blk <script>x</script>", None), ("blk\x00tail", None)],
    ids=["relative", "after_tab", "after_newline", "after_return", "absolute", "signed_url", "markup", "nul"])
def test_the_sentence_of_a_private_name_is_the_evidence_command_s_line(tmp_path, name, private):
    """A layer and the loss term named `name`, not finite at step 20: the sentence, in the JSON and the Markdown, is
    the evidence command's line of that incident character for character, each name cleaned as its own value before
    the line is made, and the private part of the name is nowhere in the report or its Markdown."""
    from tensorquill import evidence_summary as _ev_summary
    from tensorquill.evidence_rank import build_evidence

    rows = [_row(s, FIRST, float(s), layers={name: {"mean": "nan" if s == 20 else 0.1, "std": 1.0, "abs_max": 2.0}},
                 training_loss={"name": name, "value": "nan" if s == 20 else 2.0, "contributions": 1})
            for s in range(30)]
    path = _write(_folder(tmp_path), rows)
    report = _report(path)
    [line] = [x for x in _ev_summary.incident_summary(build_evidence(str(path))).split("\n")
              if x.startswith("NaN or Inf at step 20")]
    [entry] = report["incidents"]
    assert entry["sentence"] == line
    markdown = _ev_report._markdown(report)
    assert f"- **Sentence:** {_ev_report._md(line)}" in markdown
    if private is not None:
        assert (json.dumps(report, ensure_ascii=False) + markdown).count(private) == 0


# --- The kind of input, by name --------------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["plain", "gzip"])
def test_a_rank_file_of_one_record_is_read_as_records(tmp_path, form):
    folder = _folder(tmp_path)
    path = _write(folder, [_row(7, FIRST, 1.0)], form)
    done = _cli(folder, str(path), "-o", str(tmp_path / "one"))
    assert done.returncode == 0, done.stderr
    report = json.loads((tmp_path / "one.report.json").read_text(encoding="utf-8"))
    assert report["snapshot"]["source_kind"] == "rank_file"
    assert report["progress"]["stored_place"] == {"attempt": FIRST, "step": 7}
    assert report["attempts"] == [{"attempt": FIRST, "first_step": 7, "last_step": 7, "status": "active"}]


def test_two_ranks_reports_lie_side_by_side_and_the_same_rank_again_needs_overwrite(tmp_path):
    folder = _folder(tmp_path)
    zero = _write(folder, _rollback())
    one = _write(folder, [_row(s, FIRST, float(s), rank=1) for s in range(5)], name=f"{RUN}.rank1")
    assert _cli(folder, str(zero)).returncode == 0
    done = _cli(folder, str(one))
    assert done.returncode == 0, done.stderr
    assert tied(folder) == [f"{RUN}.rank{n}.report.{kind}" for n in (0, 1) for kind in ("json", "md")]
    written = {name: (folder / name).read_bytes() for name in names(folder)}
    again = _cli(folder, str(one))
    assert again.returncode == 2 and "--overwrite" in again.stderr, again.stderr
    assert {name: (folder / name).read_bytes() for name in names(folder)} == written
    assert _cli(folder, str(one), "--overwrite").returncode == 0
    assert (folder / f"{RUN}.rank0.report.json").read_bytes() == written[f"{RUN}.rank0.report.json"]


@pytest.mark.parametrize("world, ranks, reported, form, stem", [
    (4, (2,), 2, "plain", f"{RUN}.rank2"), (None, (0,), 0, "gzip", f"{RUN}.rank0"), (1, (0,), 0, "plain", RUN),
    (1, (0, 1), 0, "gzip", f"{RUN}.rank0")], ids=["four_ranks", "size_unknown", "one_rank", "one_rank_and_a_peer"])
@pytest.mark.parametrize("where", ["default", "folder", "prefix", "one_file"])
def test_a_rank_file_s_report_carries_the_rank_in_its_name_where_it_says_it_covers_that_rank_alone(
        tmp_path, world, ranks, reported, form, stem, where):
    """The name follows the report's own sentence, never the input's name: a job the manifest says has one rank,
    with no other rank's file beside it, is reported as the run, from the file `rb.rank0.jsonl`. `-o` names the
    files as given; a folder given with `-o` takes the default name."""
    folder, out = _folder(tmp_path), tmp_path / "reports"
    out.mkdir()
    for n in ranks:
        path = _write(folder, [_row(s, FIRST, float(s), rank=n) for s in range(5)], form, name=f"{RUN}.rank{n}")
        if n == reported:
            given = path
    if world is not None:
        _manifest_of(folder, world)
    done = _cli(out, str(given), *{"default": [], "folder": ["-o", str(out)], "prefix": ["-o", str(out / "x")],
                                   "one_file": ["-o", str(out / "y.report.md")]}[where])
    assert done.returncode == 0, done.stderr
    expected = {"prefix": "x", "one_file": "y"}.get(where, stem)
    assert names(out) == [f"{expected}.report.json", f"{expected}.report.md"]
    assert [Path(line).name for line in done.stdout.splitlines()] == names(out)
    if where in ("default", "folder"):
        tied(out)


# --- One rank never speaks for its peers -----------------------------------------------------------------------


def _manifest_of(folder: Path, world_size: int | None) -> None:
    document = {"run_id": RUN, "project": "p", "name": RUN}
    if world_size is not None:
        document["world_size"] = world_size
    assert _manifest.write_manifest(_manifest.local_manifest_path(folder / f"{RUN}.rank0.jsonl", RUN), document)


@pytest.mark.parametrize("world, peer, said", [(1, False, False), (2, False, True), (None, False, True),
                                               (1, True, True)])
def test_one_rank_file_never_speaks_for_its_peers(tmp_path, world, peer, said):
    folder = _folder(tmp_path)
    path = _write(folder, _rollback())
    _manifest_of(folder, world)
    if peer:
        _write(folder, [_row(0, FIRST, 1.0, rank=1)], name=f"{RUN}.rank1")
    report = _report(path)
    assert report["scope"]["ranks_covered"] == [0]
    assert report["scope"]["world_size_expected"] == world
    assert bool(report["scope"]["single_rank_disclaimer"]) is said


# --- Changes during the read ------------------------------------------------------------------------------------


def _changing(monkeypatch, change, times):
    load = _ev_records._load_counted
    calls = []

    def reading(source, rank, **kw):
        found = load(source, rank, **kw)
        calls.append(1)
        if len(calls) <= times:
            change(len(calls))
        return found

    monkeypatch.setattr(_ev_records, "_load_counted", reading)
    return calls


def test_a_rank_file_that_changes_while_read_is_read_again_and_said_when_it_keeps_changing(tmp_path, monkeypatch):
    path = _write(_folder(tmp_path), _rollback())

    def grow(n):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(_row(SECOND_LAST + n, SECOND, 2e9 + n)) + "\n")

    calls = _changing(monkeypatch, grow, 1)
    report, changed = _ev_report._rank_file_report(path, generated_at_utc=AT)
    assert len(calls) == 2 and changed == []
    assert report["snapshot"]["concurrent_modification_detected"] is False
    assert report["progress"]["stored_place"] == {"attempt": SECOND, "step": SECOND_LAST + 1}
    calls = _changing(monkeypatch, grow, 2)
    report, changed = _ev_report._rank_file_report(path, generated_at_utc=AT)
    assert len(calls) == 2 and changed == [path.name]
    assert report["snapshot"]["concurrent_modification_detected"] is True
    assert report["snapshot"]["changed_sources"] == [path.name]


def test_a_stop_notice_written_while_the_records_are_read_is_read_on_the_second_reading(tmp_path, monkeypatch):
    """The end is read before the records; a notice that appears during the first reading changes a stamped
    sidecar, so the file is read again and the second reading's end names the stop."""
    path = _write(_folder(tmp_path), _rollback())
    calls = _changing(monkeypatch, lambda n: sink.write_stop_notice(
        path, run_id=RUN, rank=0, attempt=SECOND, reason="sink_error", step=SECOND_LAST), 1)
    report, changed = _ev_report._rank_file_report(path, generated_at_utc=AT)
    assert len(calls) == 2 and changed == []
    assert [(s["rank"], s["reason"], s["step"]) for s in report["progress"]["capture_stopped"]] == [
        (0, "sink_error", SECOND_LAST)]


@pytest.mark.parametrize("which", ["manifest", "settings"])
def test_a_manifest_or_settings_file_changed_during_the_read_is_named_when_it_keeps_changing(tmp_path, monkeypatch,
                                                                                               which):
    folder = _folder(tmp_path)
    path = _write(folder, _rollback())
    _manifest_of(folder, 1)
    target = (_manifest.local_manifest_path(path, RUN) if which == "manifest"
              else _manifest.rank_settings_path(path, RUN, 0))

    def touch(n):
        target.write_text(json.dumps({"run_id": RUN, "project": "p", "name": RUN, "world_size": 1, "pad": "x" * n}))

    calls = _changing(monkeypatch, touch, 1)
    report, changed = _ev_report._rank_file_report(path, generated_at_utc=AT)
    assert len(calls) == 2 and changed == [] and report["snapshot"]["concurrent_modification_detected"] is False
    calls = _changing(monkeypatch, touch, 2)
    report, changed = _ev_report._rank_file_report(path, generated_at_utc=AT)
    assert len(calls) == 2 and changed == [target.name]
    assert report["snapshot"]["changed_sources"] == [target.name]


# --- Probes, evaluations, duplicate writes, torn and older records, other writers -----------------------------


def test_a_probe_at_12000_stays_at_12000_with_its_lag(tmp_path):
    rows = _rollback()
    for row in rows:
        if row.get("attempt") == SECOND and row.get("step") == RESUMED_AT and row.get("schema_version") == 1:
            row["probe"] = {"heads": {}}
    report = _report(_write(_folder(tmp_path), rows))
    assert report["learning_and_numerics"]["last_probe"] == {"probe_step": RESUMED_AT,
                                                             "steps_behind_latest": SECOND_LAST - RESUMED_AT}


def test_a_probe_of_the_rolled_back_attempt_is_never_borrowed(tmp_path):
    rows = _rollback()
    for row in rows:
        if row.get("attempt") == FIRST and row.get("step") == 12100:
            row["probe"] = {"heads": {}}
    report = _report(_write(_folder(tmp_path), rows))
    assert report["learning_and_numerics"]["last_probe"] is None


def test_evaluations_are_all_in_the_json_and_grouped_in_the_markdown(tmp_path):
    rows, seq = _rollback(late=False), 0
    ts = 3e9
    extra = []
    for step in range(12010, 12100, 10):
        extra.append(_scalar(step, FIRST, seq, ts))
        seq, ts = seq + 1, ts + 1
    for step in range(12100, 12400, 100):
        extra.append(_scalar(step, SECOND, seq, ts))
        seq, ts = seq + 1, ts + 1
    extra.append(_scalar(LATE, SECOND, seq, ts))
    extra.append(_scalar(LATE + 5, SECOND, seq + 1, ts + 1, names=("eval/acc",)))
    report = _report(_write(_folder(tmp_path), rows + extra))
    listed = report["checkpoints_and_evaluations"]["evaluations"]
    assert [(e["attempt"], e["step"], e["superseded"]) for e in listed] == (
        [(FIRST, s, True) for s in range(12010, 12100, 10)] + [(SECOND, s, False) for s in (12100, 12200, 12300)]
        + [(SECOND, LATE, False), (SECOND, LATE + 5, False)])
    markdown = _ev_report._markdown(report)
    assert "- **Logged evaluations:** `14`; every one is in the JSON file under " \
           "checkpoints_and_evaluations.evaluations. None moves the training step." in markdown
    assert (f'  - `9` of attempt `{FIRST}` at steps `12010` to `12090`: `["eval/loss"]` · superseded by a later attempt'
            in markdown)
    assert f'  - `4` of attempt `{SECOND}` at steps `12100` to `{LATE}`: `["eval/loss"]` · attached to' in markdown
    assert f'  - `1` of attempt `{SECOND}` at step `{LATE + 5}`: `["eval/acc"]` · attached to' in markdown
    assert report["progress"]["stored_place"] == {"attempt": SECOND, "step": SECOND_LAST}


def test_a_step_written_twice_in_one_attempt_is_said_and_no_write_is_picked(tmp_path):
    rows = _rollback(late=False)
    at = next(n for n, r in enumerate(rows) if r["attempt"] == SECOND and r["step"] == ROLLED)
    rows.insert(at, _row(ROLLED, SECOND, rows[at]["ts"] - 0.5))
    report = _report(_write(_folder(tmp_path), rows))
    [found] = [i for i in report["incidents"] if i["kind"] == "non_finite"]
    assert (found["step"], found["attempt"], found["occurrences"]) == (ROLLED, SECOND, 2)
    assert found["occurrences_note"] == (f"Step {ROLLED} was written 2 times in attempt {SECOND}; this finding is of "
                                         "one of those writes, and which one is not said.")
    assert "repeated_steps" in {i["kind"] for i in report["incidents"]}


def test_torn_and_older_records_are_read_as_the_evidence_verb_reads_them(tmp_path):
    folder = _folder(tmp_path)
    path = folder / f"{RUN}.rank0.jsonl"
    older = [{k: v for k, v in _row(s, 0, float(s)).items() if k != "attempt"} for s in range(6)]
    path.write_text("".join(json.dumps(r) + "\n" for r in older[:3]) + '{"schema_version": 1, "run_id"\n'
                    + "".join(json.dumps(r) + "\n" for r in older[3:]))
    report = _report(path)
    assert report["attempts"] == [{"attempt": 0, "first_step": 0, "last_step": 5, "status": "active"}]
    assert report["progress"]["stored_place"] == {"attempt": 0, "step": 5}
    assert report["progress"]["lines_left_out"] == 1
    assert "Lines left out: 1 line of the capture is not a whole JSON record" in _ev_report._markdown(report)


def test_a_second_writer_beside_the_file_is_reported_not_refused(tmp_path):
    folder = _folder(tmp_path)
    path = _write(folder, _rollback())
    (folder / f"{RUN}.rank0.4242.jsonl").write_text(json.dumps(_row(3, 303, 9e9)) + "\n")
    report = _report(path)
    assert report["scope"]["writers"]["state"] == "several"
    assert f"{RUN}.rank0.4242.jsonl" in json.dumps(report["scope"]["writers"]["files"])
    assert "- **Other writers:**" in _ev_report._markdown(report)


TORN = ['{"schema_version": 1, "run_id"', '{"step": 4, "gr']


def _torn_text(rank: int = 0) -> str:
    """Eight whole rows of one attempt with the fragments of TORN between them, each on a line of its own."""
    whole = [json.dumps(_row(step, FIRST, float(step), rank=rank)) for step in range(8)]
    return "\n".join(whole[:3] + TORN[:1] + whole[3:6] + TORN[1:] + whole[6:]) + "\n"


def _saved_report(folder: Path, records: str, *extra: str) -> tuple[dict, dict, str]:
    """The evidence command's file of `records` (with `extra`), and the report of that saved file, JSON and Markdown,
    as the two commands write them."""
    made = _evidence_cli(folder, records, *extra, "-o", "saved.evidence.json")
    assert made.returncode == 0, made.stderr
    done = _cli(folder, "saved.evidence.json", "-o", "rep")
    assert done.returncode == 0, done.stderr
    return (json.loads((folder / "saved.evidence.json").read_text(encoding="utf-8")),
            json.loads((folder / "rep.report.json").read_text(encoding="utf-8")),
            (folder / "rep.report.md").read_text(encoding="utf-8"))


@pytest.mark.parametrize("form", ["plain", "gzip"])
def test_a_torn_rank_file_s_saved_evidence_names_its_lines_left_out_in_the_report(tmp_path, form):
    """Until Dec 25, 2026 the count was carried from a records file alone, so the report of its saved evidence read
    as if every line had been whole."""
    import gzip

    folder = _folder(tmp_path)
    name = f"{RUN}.rank0.jsonl" + (".gz" if form == "gzip" else "")
    with (gzip.open(folder / name, "wt", encoding="utf-8") if form == "gzip"
          else open(folder / name, "w", encoding="utf-8")) as handle:
        handle.write(_torn_text())
    saved, report, markdown = _saved_report(folder, name)
    assert saved["lines_left_out"] == len(TORN)
    assert report["progress"]["lines_left_out"] == len(TORN)
    assert (f"- `Lines left out: {len(TORN)} lines of the capture are not a whole JSON record (torn by a killed process,"
            " or still being written) and were skipped; the steps after them are read.`") in markdown.splitlines()
    assert "writers" not in report["scope"]


def test_a_saved_evidence_file_with_a_second_writer_keeps_the_writers_in_the_report(tmp_path):
    """Until Dec 25, 2026 `scope.writers` was given from a records file alone; the second writer of saved evidence
    was named only among the run state's reasons."""
    folder = _folder(tmp_path)
    path = _write(folder, _rollback())
    (folder / f"{RUN}.rank0.4242.jsonl").write_text(json.dumps(_row(3, 303, 9e9)) + "\n")
    saved, report, markdown = _saved_report(folder, path.name)
    assert saved["writers"]["files"] == [path.name, f"{RUN}.rank0.4242.jsonl"]
    assert report["scope"]["writers"] == saved["writers"]
    assert (f"- **Other writers:** `{saved['writers']['detail']}` · **Files:** "
            f"`{json.dumps(saved['writers']['files'])}`") in markdown.splitlines()
    assert "lines_left_out" not in report["progress"]


@pytest.mark.parametrize("where", ["relative", "absolute"])
def test_the_all_ranks_view_s_saved_evidence_names_the_files_with_lines_left_out_in_the_report(tmp_path, where):
    """The all-ranks view of a records folder names the files that held lines that are not whole (`read_from`), with
    no count; its report carries them under the view's own names, each file by its name alone, given the folder
    relative or absolute, and gives no count; no part of the folder is anywhere in the report."""
    folder = _folder(tmp_path)
    (folder / f"{RUN}.rank0.jsonl").write_text(_torn_text(), encoding="utf-8")
    (folder / f"{RUN}.rank1.jsonl").write_text(
        "".join(json.dumps(_row(step, FIRST, float(step), rank=1)) + "\n" for step in range(8)), encoding="utf-8")
    saved, report, markdown = _saved_report(folder, "." if where == "relative" else str(folder), "--rank", "all")
    assert "lines_left_out" not in saved
    assert [Path(p).name for p in saved["read_from"]["unfinished_in"]] == [f"{RUN}.rank0.jsonl"]
    assert report["progress"]["unfinished_lines_left_out"] is True
    assert report["progress"]["unfinished_in"] == [f"{RUN}.rank0.jsonl"]
    assert "lines_left_out" not in report["progress"]
    assert (f"- `Lines left out: lines of {RUN}.rank0.jsonl are not a whole JSON record (torn by a killed process, or"
            " still being written) and were skipped; how many is not said.`") in markdown.splitlines()
    whole = json.dumps(report) + markdown
    assert tmp_path.name not in whole and "redacted" not in whole


def test_an_incident_confirmed_later_keeps_its_first_affected_step(tmp_path):
    """The shared case of a router's token entropy that collapsed: three records in a row at steps 12, 13 and 14 meet
    the rule, so the incident is dated at step 12 and confirmed at step 14 (the case's own words)."""
    case = json.loads((Path(__file__).parent / "fixtures/token_entropy/cases.json").read_text())[
        "entropy_collapse_sustained_three"]
    folder = _folder(tmp_path)
    path = folder / "entropy.rank0.jsonl"
    writer = sink.JsonlSink(path)
    writer.write(case["records"])
    writer.close()
    report = _report(path)
    [found] = [i for i in report["incidents"] if i["record"].get("confirmed_step") is not None]
    assert (found["step"], found["id"].rsplit("@", 1)[1], found["record"]["confirmed_step"]) == (12, "12", 14)
    assert found["guidance"]["timing"]["first_affected_step"] == 12


def test_the_guidance_of_an_incident_with_no_batch_names_the_attempt_given_before_it_was_made(tmp_path):
    """A router's incident carries no batch, so the attempt its guidance names can only be the one the judge's rule
    gave the incident: the shared token-entropy case, every record of attempt 1."""
    case = json.loads((Path(__file__).parent / "fixtures/token_entropy/cases.json").read_text())[
        "entropy_collapse_sustained_three"]
    path = _folder(tmp_path) / "entropy.rank0.jsonl"
    writer = sink.JsonlSink(path)
    writer.write(case["records"])
    writer.close()
    report = _report(path)
    [found] = [i for i in report["incidents"] if i["record"].get("confirmed_step") is not None]
    assert "batch" not in found["record"] and found["attempt"] == 1
    place = found["guidance"]["location"]
    assert (place["attempt"], place["attempt_known"]) == (1, True)
    assert "names no attempt" not in json.dumps(found["guidance"])


def _shifted() -> list[dict]:
    """The rollback with its save and load recorded: attempt 101 took the save after step 11,999 and its record of
    step 12,003 carries it (the save was logged four steps after the step it followed); attempt 202 loaded that save
    and resumed at 12,000, as its first record says."""
    rows = _rollback(late=False)
    for row in rows:
        if row["attempt"] == FIRST and row["step"] == 12003:
            row["checkpoint"] = {"save": {"after_step": RESUMED_AT - 1, "components": {"model": {}, "optimizer": {}}}}
        if row["attempt"] == SECOND and row["step"] == RESUMED_AT:
            row["checkpoint"] = {"load": {"saved_after_step": RESUMED_AT - 1, "components": {"model": {}}}}
            row["resume_position"] = {"source": "tensorquill", "next_step": RESUMED_AT, "saved_next_step": RESUMED_AT}
    return rows


def test_a_shifted_save_keeps_the_step_it_followed_apart_from_the_step_that_logged_it(tmp_path):
    report = _report(_write(_folder(tmp_path), _shifted()))
    assert report["attempts"][1] == {"attempt": SECOND, "first_step": RESUMED_AT, "last_step": SECOND_LAST,
                                     "status": "active", "resume_source": "tensorquill",
                                     "resumed_from_saved_after_step": RESUMED_AT - 1}
    assert "resume_source" not in report["attempts"][0]
    events = report["provenance"]["checkpoints"]["value"]
    assert [(e["event"], e["attempt"], e["step"], e["saved_after_step"]) for e in events] == [
        ("save", FIRST, 12003, RESUMED_AT - 1), ("load", SECOND, RESUMED_AT, RESUMED_AT - 1)]
    assert [e["identity"]["state"] for e in events] == ["unavailable", "unavailable"]


def _sections(report: dict) -> dict:
    """What the two loops must give alike: the place, the attempts and evaluations with each attempt's identity (a
    start time, which differs between two processes) left out, the incidents, the training loss and the keys each
    carried section holds."""
    return {"place": report["progress"]["stored_place"]["step"],
            "attempts": [{k: v for k, v in a.items() if k != "attempt"} for a in report["attempts"]],
            "evaluations": [{k: v for k, v in e.items() if k != "attempt"}
                            for e in report["checkpoints_and_evaluations"]["evaluations"]],
            "incidents": [(i["kind"], i["step"], i.get("occurrences")) for i in report["incidents"]],
            "training_loss": {k: ({n: x for n, x in v.items() if n != "attempt"} if isinstance(v, dict) else v)
                              for k, v in report["learning_and_numerics"]["carried"]["training_loss"].items()},
            "carried": {s: sorted(report[s]["carried"]) for s in ("learning_and_numerics", "data_and_batch",
                                                                 "performance_and_system",
                                                                 "checkpoints_and_evaluations")}}


def test_the_plain_loop_and_the_trainer_twin_give_the_same_report_sections(tmp_path):
    """The integration twins' worker trains the same model in a plain PyTorch loop and under the Hugging Face Trainer
    (whose logged `trainer/loss` is the Trainer's filtered loss, beside the identified training loss each record
    carries), each writing its own rank file; their reports agree on everything but each attempt's start time."""
    if any(find_spec(name) is None for name in ("torch", "transformers", "accelerate")):
        pytest.skip("Trainer needs Transformers and Accelerate")
    worker = Path(__file__).with_name("_integration_training.py").resolve()
    actual, plain = tmp_path / "integration" / "twins.rank0.jsonl", tmp_path / "plain" / "twins.rank0.jsonl"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    subprocess.run([sys.executable, str(worker), "trainer", str(actual), str(plain), str(tmp_path / "save")],
                   cwd=tmp_path, env=env, check=True, timeout=300)
    found, reference = _report(actual), _report(plain)
    names = [e["names"] for e in found["checkpoints_and_evaluations"]["evaluations"]]
    assert "eval/loss" in names[0] and "eval/loss" in names[-1] and all("trainer/loss" in n for n in names[1:-1])
    assert _sections(found) == _sections(reference)


def test_the_evidence_s_count_of_late_rows_is_not_carried_under_the_attempts_key(tmp_path):
    """A row of attempt 101 written after attempt 202's first row is a late row of a superseded attempt, the thing
    the evidence's own `superseded_rows` counts (1 here); the report's `superseded_rows` of attempt 101 counts the
    rows rolled back, 12,000..12,491: 492, and the evidence's count appears under that name nowhere else."""
    path = _folder(tmp_path) / f"{RUN}.rank0.jsonl"
    rows = _rollback(late=False)
    for part in ([r for r in rows if r["attempt"] == FIRST], [r for r in rows if r["attempt"] == SECOND],
                 [_row(FIRST_LAST + 1, FIRST, 5e9)]):
        writer = sink.JsonlSink(path)
        writer.write(part)
        writer.close()
    report = _report(path)
    assert report["attempts"][0]["superseded_rows"] == FIRST_LAST + 1 - RESUMED_AT + 1
    assert report["attempts"][0]["last_step"] == FIRST_LAST + 1
    assert "superseded_rows" not in json.dumps({k: v for k, v in report.items() if k != "attempts"})


def _doubled_then_rolled_back() -> list[dict]:
    """Attempt 1 writes steps 0 to 10, step 7 twice and a non-finite loss at step 3; attempt 2 resumes at step 5 and
    writes 5 to 11: the doubled write lies in the stretch attempt 2 rolled back, the non-finite loss below it."""
    rows, ts = [], 1_700_000_000.0
    for step in range(11):
        bad = {"training_loss": {"name": "objective", "value": "nan", "contributions": 1}} if step == 3 else {}
        rows.append(_row(step, 1, ts, **bad))
        ts += 1
        if step == 7:
            rows.append(_row(step, 1, ts))
            ts += 1
    for step in range(5, 12):
        rows.append(_row(step, 2, ts))
        ts += 1
    return rows


def test_a_step_doubled_in_a_rolled_back_stretch_names_the_attempt_that_wrote_it_twice_and_no_note(tmp_path):
    """The repeated step names the attempt that wrote it twice, which a later attempt rolled back, and carries its rows
    as any incident with an attempt does; the note that the finding is of one of those writes is untrue of a repeated
    step, whose finding is those writes, and is left out for it."""
    report = _report(_write(_folder(tmp_path), _doubled_then_rolled_back()))
    found = {i["kind"]: i for i in report["incidents"]}
    repeated, nan = found["repeated_steps"], found["non_finite"]
    assert (repeated["step"], repeated["attempt"], repeated["occurrences"]) == (7, 1, 2)
    assert "occurrences_note" not in repeated
    assert (repeated["guidance"]["location"]["attempt"], repeated["guidance"]["location"]["attempt_known"]) == (1, True)
    assert (nan["step"], nan["attempt"], nan["occurrences"]) == (3, 1, 1)
    assert (nan["guidance"]["location"]["attempt"], nan["guidance"]["location"]["attempt_known"]) == (1, True)


def test_superseded_rows_counts_rows_not_steps(tmp_path):
    report = _report(_write(_folder(tmp_path), _doubled_then_rolled_back()))
    first = report["attempts"][0]
    assert (first["attempt"], first["superseded_from_step"], first["superseded_rows"]) == (1, 5, 7)


def test_an_evaluation_logged_at_an_incident_s_step_is_not_counted_as_a_write_of_it(tmp_path):
    rows = _rollback(late=False) + [_scalar(ROLLED, SECOND, 0, 1_800_000_000.0)]
    report = _report(_write(_folder(tmp_path), rows))
    [nan] = [i for i in report["incidents"] if i["kind"] == "non_finite"]
    assert (nan["step"], nan["attempt"], nan["occurrences"]) == (ROLLED, SECOND, 1)
    assert "occurrences_note" not in nan


@pytest.mark.parametrize("recorded, keys", [
    ("load", {"resume_source": "not_recorded", "resumed_from_saved_after_step": RESUMED_AT - 1}),
    ("position", {"resume_source": "tensorquill", "resumed_from_saved_after_step": "absent"}),
])
def test_an_attempt_that_recorded_one_of_load_and_position_says_the_other_is_not_recorded(tmp_path, recorded, keys):
    rows = _rollback(late=False)
    for row in rows:
        if row["attempt"] == SECOND and row["step"] == RESUMED_AT:
            if recorded == "load":
                row["checkpoint"] = {"load": {"saved_after_step": RESUMED_AT - 1, "components": {"model": {}}}}
            else:
                row["resume_position"] = {"source": "tensorquill", "next_step": RESUMED_AT, "saved_next_step": RESUMED_AT}
    second = _report(_write(_folder(tmp_path), rows))["attempts"][1]
    assert {key: second.get(key, "absent") for key in keys} == keys


def test_a_file_of_several_ranks_without_a_rank_is_refused_by_its_own_sentence_and_nothing_is_written(tmp_path):
    folder = _folder(tmp_path)
    path = _write(folder, [_row(0, 1, 1.0), _row(0, 1, 1.0, rank=1)], name=f"{RUN}.rank0")
    done = _cli(folder, str(path), "-o", str(tmp_path / "rep"))
    assert done.returncode == 2
    assert done.stderr.strip().splitlines()[-1].endswith(f"error: {path.name} holds ranks [0, 1]: choose one with --rank N")
    assert not list(tmp_path.glob("rep*")) and sorted(p.name for p in folder.iterdir()) == [path.name]


def _evidence_cli(folder: Path, *args: str) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-B", "-m", "tensorquill", *args], cwd=folder, env=env,
                          capture_output=True, text=True, timeout=120)


def test_a_rank_the_file_does_not_hold_is_refused_with_the_evidence_command_s_sentence(tmp_path):
    folder = _folder(tmp_path)
    path = _write(folder, _rollback())
    done = _cli(folder, str(path), "--rank", "5", "-o", str(tmp_path / "rep"))
    evidence = _evidence_cli(folder, str(path), "--rank", "5", "-o", str(tmp_path / "ev.json"))
    assert done.returncode == evidence.returncode == 2
    said = done.stderr.strip().splitlines()[-1]
    assert said.split("error: ", 1)[1] == evidence.stderr.strip().splitlines()[-1].split("error: ", 1)[1]
    assert "not of rank 5" in said
    assert not list(tmp_path.glob("rep*")) and not (tmp_path / "ev.json").exists()


def test_a_file_of_scalar_records_alone_names_the_rank_as_the_evidence_command_does(tmp_path):
    folder = _folder(tmp_path)
    path = _write(folder, [_scalar(1, 1, 0, 1.0), _scalar(2, 1, 1, 2.0)])
    report = _report(path)
    evidence = _evidence_cli(folder, str(path), "-o", str(tmp_path / "ev.json"))
    assert evidence.returncode == 0, evidence.stderr
    assert report["scope"]["rank"] == json.loads((tmp_path / "ev.json").read_text())["rank"] is None
    assert report["scope"]["ranks_in_source"] == [0]


def test_a_file_with_no_training_row_never_reads_current(tmp_path):
    for rows in ([], [_scalar(1, 1, 0, 1.0)]):
        folder = tmp_path / f"f{len(rows)}"
        folder.mkdir()
        path = folder / f"{RUN}.rank0.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        report = _report(path)
        fresh = report["progress"]["freshness"]
        assert fresh["current"] is False and fresh["judged_to_step"] is None
        assert fresh["why"] == "The file holds no training row, so no step was judged."
        markdown = _ev_report._markdown(report)
        assert "Current" not in markdown.replace("Not current", "")
        assert "- **Freshness:** Not current (`The file holds no training row, so no step was judged.`)" in markdown


@pytest.mark.parametrize("flag", [["--rank", "0"], ["--flight-recorder", "fr"], ["--flight-recorder-prefix", "p"],
                                  ["--traincheck", "tc.json"]])
def test_a_flag_of_records_files_alone_is_refused_with_a_saved_evidence_file(tmp_path, flag):
    folder = _folder(tmp_path)
    path = _write(folder, _rollback())
    made = _evidence_cli(folder, str(path), "-o", str(folder / "ev.json"))
    assert made.returncode == 0, made.stderr
    done = _cli(folder, str(folder / "ev.json"), *flag, "-o", str(tmp_path / "rep"))
    assert done.returncode == 2
    assert done.stderr.strip().splitlines()[-1].endswith(
        f"error: {flag[0]} is read with a rank's records file alone; {folder / 'ev.json'} is a saved evidence file,"
        " judged when it was written")
    assert not list(tmp_path.glob("rep*"))


def test_a_rank_file_s_report_never_names_saved_evidence_as_its_source(tmp_path):
    report = _report(_write(_folder(tmp_path), [_row(step, 1, float(step)) for step in range(5)]))
    markdown = _ev_report._markdown(report)
    assert "saved evidence" not in json.dumps(report["progress"]) and "of the saved evidence" not in markdown
    assert report["progress"]["compute_at_risk"]["detail"] == (
        "No incident judged from the rank's records starts a span of compute at risk.")


def test_a_scalar_record_whose_scalars_is_not_a_mapping_is_listed_with_no_names(tmp_path):
    folder = _folder(tmp_path)
    rows = [_row(step, 1, float(step)) for step in range(5)] + [{**_scalar(4, 1, 0, 9.0), "scalars": 23}]
    path = folder / f"{RUN}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    done = _cli(folder, str(path), "-o", str(tmp_path / "rep"))
    assert done.returncode == 0, done.stderr
    report = json.loads((tmp_path / "rep.report.json").read_text(encoding="utf-8"))
    [evaluation] = report["checkpoints_and_evaluations"]["evaluations"]
    assert (evaluation["attempt"], evaluation["step"], evaluation["names"]) == (1, 4, [])


_FIELDS = ("scalars", "seq", "step", "attempt", "rank", "resume_position", "checkpoint", "probe", "record",
           "schema_version", "run_id", "training_loss", "grad_norm", "step_skipped")


def _any_json():
    from hypothesis import strategies as st

    leaf = st.one_of(st.none(), st.booleans(), st.integers(-3, 3), st.integers(10**18, 10**30),
                     st.floats(allow_nan=False, allow_infinity=False), st.text(max_size=4))
    return st.recursive(leaf, lambda inner: st.one_of(st.lists(inner, max_size=3),
                                                      st.dictionaries(st.text(max_size=4), inner, max_size=3)),
                        max_leaves=6)


def test_no_value_of_a_field_the_report_reads_makes_it_raise():
    """Any value of any field the report reads, in a training record or a scalar-only one, plain or gzip, ends in a
    report (exit 0) or one refusal (exit 2), never a traceback."""
    import gzip
    import tempfile

    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(derandomize=True, database=None, max_examples=150, deadline=None)
    @given(st.booleans(), st.sampled_from(_FIELDS), _any_json(), st.booleans())
    def check(scalar, field, value, packed):
        rows = [_row(step, 1, float(step)) for step in range(4)] + [_scalar(3, 1, 0, 9.0)]
        rows[4 if scalar else 2][field] = value
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"{RUN}.rank0.jsonl{'.gz' if packed else ''}"
            text = "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")
            path.write_bytes(gzip.compress(text) if packed else text)
            try:
                code = _ev_report._main([str(path), "-o", str(Path(folder) / "rep")])
            except SystemExit as stop:
                code = stop.code
            assert code in (0, 2)

    check()


def test_a_block_the_records_hold_fields_for_is_never_said_not_recorded(tmp_path):
    """Rows that hold a gradient norm and a skipped flag on every step, too few for the judge's trends: what the
    evidence judged from them does not give is said as that, and the blocks a records file never holds (the server's
    watchdog, the dumps given by their own flags) as not read from records."""
    report = _report(_write(_folder(tmp_path), [_row(step, 1, float(step)) for step in range(5)]))
    learning, system = report["learning_and_numerics"], report["performance_and_system"]
    assert "gradient_trend" not in learning["not_recorded"] and "skipped_updates" not in learning["not_recorded"]
    assert system["not_recorded"] == ["memory"]
    assert {"gradient_trend", "skipped_updates"} <= set(learning["not_in_judged_evidence"])
    assert sorted(system["not_from_records"]) == ["flight_recorder", "traincheck", "watchdog"]
    assert not {"flight_recorder", "traincheck", "watchdog"} & set(system["not_in_judged_evidence"])
    markdown = _ev_report._markdown(report)
    assert "Not recorded in the rank's records" in markdown
    assert "- **Not in the evidence judged from the rank's records:**" in markdown
    assert "- **Not read from a rank's records (the server's watchdog; dumps given by their own flags):**" in markdown


def test_a_probe_only_in_a_rolled_back_stretch_is_named_and_not_borrowed(tmp_path):
    rows = _rollback(late=False)
    for row in rows:
        if row["attempt"] == FIRST and row["step"] == 12100:
            row["probe"] = {"loss": 1.0}
    report = _report(_write(_folder(tmp_path), rows))
    learning = report["learning_and_numerics"]
    assert learning["last_probe"] is None
    assert learning["last_probe_rolled_back"] == {"probe_step": 12100, "attempt": FIRST}
    assert ("- **Last probe:** none in the attempts that count; the last one recorded, at step `12100` of attempt "
            "`101`, was rolled back") in _ev_report._markdown(report)


def test_no_null_step_is_printed_in_the_markdown_when_no_step_was_judged(tmp_path):
    for rows in ([], [_scalar(1, 1, 0, 1.0)]):
        folder = tmp_path / f"n{len(rows)}"
        folder.mkdir()
        path = folder / f"{RUN}.rank0.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        report = _report(path)
        assert report["progress"]["freshness"]["judged_to_step"] is None
        markdown = _ev_report._markdown(report)
        assert "step `null`" not in markdown and "steps `null`" not in markdown
        assert "· no step judged · records reach no training step · unjudged steps none counted" in markdown


def test_a_stop_without_a_step_in_a_rank_file_names_the_rank_s_records(tmp_path):
    path = _write(_folder(tmp_path), _rollback())
    assert sink.write_stop_notice(path, run_id=RUN, rank=0, attempt=SECOND, reason="sink_error", step=None)
    report = _report(path)
    [stop] = report["progress"]["capture_stopped"]
    assert stop["step"] is None
    markdown = _ev_report._markdown(report)
    assert "saved evidence" not in markdown.split("## ")[1]
    assert "at a step the rank's records do not give" in markdown
    assert any(check["action"].endswith("stopped at a step the rank's records do not give")
               for check in report["next_checks"])


def _lines(folder: Path, rows: list[dict]) -> Path:
    path = folder / f"{RUN}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.mark.parametrize("rows", [
    [_row(step, 1, float(step)) for step in range(20)] + [{**_scalar(5, 1, 0, 1.0), "run_id": "zz"}],
    [_scalar(1, 1, 0, 1.0), {**_scalar(2, 1, 1, 2.0), "run_id": "zz"}],
    [_row(step, 1, float(step)) for step in range(10)] + [{**_scalar(5, 1, 0, 1.0), "run_id": "zz"}]
    + [_row(step, 1, float(step)) for step in range(10, 20)],
], ids=["a_logged_row_of_another_run", "logged_rows_of_two_runs", "a_row_of_another_run_between_the_first_and_last"])
def test_a_file_whose_rows_name_two_runs_is_refused_with_the_evidence_command_s_sentence(tmp_path, rows):
    folder = _folder(tmp_path)
    path = _lines(folder, rows)
    done = _cli(folder, str(path), "-o", str(tmp_path / "rep"))
    evidence = _evidence_cli(folder, str(path), "-o", str(tmp_path / "ev.json"))
    assert done.returncode == evidence.returncode == 2
    said = done.stderr.strip().splitlines()[-1].split("error: ", 1)[1]
    assert said == evidence.stderr.strip().splitlines()[-1].split("error: ", 1)[1]
    assert said.startswith("these records come from more than one run")
    assert not list(tmp_path.glob("rep*")) and sorted(p.name for p in folder.iterdir()) == [path.name]


@pytest.mark.parametrize("run_id, listed", [
    ("job password=hunter2", "'<redacted:credential>', 'ok'"),
    ("exp-X-Amz-Signature=abcd1234", "'<redacted:credential>', 'ok'"),
    ("plain-run", "'ok', 'plain-run'"),
], ids=["password", "signed_query", "kept"])
def test_the_refusal_of_a_file_of_two_runs_names_each_run_through_the_sanitizer(tmp_path, run_id, listed):
    """`init` refuses a run ID of a credential's shape, but a file written by hand or by an older TensorQuill can hold
    one, and the sanitizer replaces it whole: the refusal of a file that holds two runs names it so, in the report, in the evidence command and for every other caller of
    `check_one_run`. An ID the sanitizer keeps is named as before."""
    folder = _folder(tmp_path)
    path = _lines(folder, [{**_row(0, 1, 0.0), "run_id": run_id}, {**_row(1, 1, 1.0), "run_id": "ok"}])
    expected = (f"these records come from more than one run ({listed}): evidence is of one rank of one run, so read"
                " each run's records on their own. A record with no run_id (written before it existed) is of no"
                " named run, and joins only records that have none either")
    done = _cli(folder, str(path), "-o", str(tmp_path / "rep"))
    evidence = _evidence_cli(folder, str(path), "-o", str(tmp_path / "ev.json"))
    assert done.returncode == evidence.returncode == 2
    for said in (done.stderr, evidence.stderr):
        assert said.strip().splitlines()[-1].split("error: ", 1)[1] == expected
        assert not any(planted in said for planted in ("hunter2", "password=", "abcd1234", "Signature="))
    with pytest.raises(ValueError) as refused:
        _ev_records.check_one_run([{"run_id": run_id}, {"run_id": "ok"}])
    assert str(refused.value) == expected


def test_logged_rows_of_one_run_alone_still_give_a_report(tmp_path):
    folder = _folder(tmp_path)
    path = _lines(folder, [_scalar(1, 1, 0, 1.0), _scalar(2, 1, 1, 2.0)])
    done = _cli(folder, str(path), "-o", str(tmp_path / "rep"))
    assert done.returncode == 0, done.stderr
    report = json.loads((tmp_path / "rep.report.json").read_text(encoding="utf-8"))
    evidence = _evidence_cli(folder, str(path), "-o", str(tmp_path / "ev.json"))
    assert evidence.returncode == 0, evidence.stderr
    assert report["scope"]["run_id"] == json.loads((tmp_path / "ev.json").read_text())["run_id"]
    assert [e["names"] for e in report["checkpoints_and_evaluations"]["evaluations"]] == [["eval/loss"], ["eval/loss"]]


# Every top-level key of the judged evidence is carried in the report under its own name, read by a named section,
# or left out on purpose for a stated reason: a key in none of the three fails the test below.
READ_BY = {
    "incidents": "incidents", "incident_groups": "incidents",
    "not_checked": "coverage", "kind_checks": "coverage",
    "compute_at_risk": "progress", "run_state": "progress", "run_end": "progress", "freshness": "progress",
    "capture_stopped": "progress", "capture_stopped_ranks": "scope", "lines_left_out": "progress",
    "run_id": "scope", "rank": "scope", "ranks_in_source": "scope", "run": "scope", "world_size": "scope",
    "rank_count": "scope", "judged_ranks": "scope", "judged_to_stop_ranks": "scope", "unknown_ranks": "scope",
    "writers": "scope",
}
LEFT_OUT = {
    "schema_version": "the evidence's own format number; the report states its own (report_schema_version)",
    "expert_count": "a mixture-of-experts setting the report is not asked to show",
    "layer_count": "a mixture-of-experts setting the report is not asked to show",
    "router_names": "a mixture-of-experts setting the report is not asked to show",
    "top_k": "a mixture-of-experts setting the report is not asked to show",
    "overload_threshold": "a mixture-of-experts threshold the report is not asked to show",
    "starve_ratio": "a mixture-of-experts threshold the report is not asked to show",
    "starve_window": "a mixture-of-experts threshold the report is not asked to show",
    "samples": "the mixture-of-experts samples the router detectors read, which the report is not asked to show",
}


def _full_feature_rows() -> list[dict]:
    """Every feature the record generator writes, two attempts: the second resumes at 150, below the first's last
    step (199), and writes to 259."""
    import random

    import record_generator as gen

    rng = random.Random(7)
    shape = {"params": ["p0.weight", "p1.weight"], "blocks": ["blk0", "blk1"], "routers": [("r0", (8, 2))]}
    first = gen._healthy(rng, RUN, 0, 1, list(range(200)), list(gen.FEATURES), shape)
    second = gen._healthy(rng, RUN, 0, 2, list(range(150, 260)), list(gen.FEATURES), shape)
    for row in second:
        row["ts"] += 1000.0
    return first + second


def _unseen(evidence: dict, report: dict) -> list[str]:
    carried = {key: block["carried"][key] for section in _ev_report._CARRIED
               for block in [report[section]] for key in block["carried"]}
    unseen = []
    for key, value in evidence.items():
        if key in carried:
            assert carried[key] == _ev_report._plain(value, None), key
        elif key not in READ_BY and key not in LEFT_OUT:
            unseen.append(key)
    return unseen


def _not_read_where_named(evidence: dict, **given) -> tuple[list[str], list[str]]:
    """The keys of READ_BY that `evidence` holds with something in them (an empty list reads as none), and those of
    them whose named section of the report stays the same when the key is taken out of the evidence."""
    whole = _ev_report._summary(evidence, generated_at_utc=AT, **given)
    held = [key for key in READ_BY if evidence.get(key) not in (None, [], {}, "")]
    return held, [key for key in held if _ev_report._summary(
        {k: v for k, v in evidence.items() if k != key}, generated_at_utc=AT, **given)[READ_BY[key]] == whole[READ_BY[key]]]


# The rows of READ_BY that none of the three inputs below holds with something in it, and so are not checked.
NOT_HELD_BY_ANY_INPUT = ("incidents", "incident_groups", "not_checked", "compute_at_risk", "freshness", "capture_stopped",
                         "capture_stopped_ranks", "ranks_in_source", "world_size", "judged_ranks",
                         "judged_to_stop_ranks")


def test_no_key_of_the_judged_evidence_vanishes_from_the_report(tmp_path):
    """The file has a torn line after its first and a second writer beside it, so that the records file and its saved
    evidence hold `lines_left_out` and `writers`; the all-ranks view of its folder is the third input. READ_BY is
    checked for each row whose key an input holds with something in it, and the rows no input holds are named."""
    folder = _folder(tmp_path)
    path = _write(folder, _full_feature_rows())
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:1] + [TORN[0] + "\n"] + lines[1:]), encoding="utf-8")
    (folder / f"{RUN}.rank0.4242.jsonl").write_text(json.dumps(_row(3, 303, 9e9)) + "\n")
    evidence, view = _ev_report._rank_file_read(path, None, {})
    report = _report(path)
    assert {"update_trends", "attention_trends", "weight_jumps", "expert_load"} <= set(evidence)
    assert _unseen(evidence, report) == []
    made = _evidence_cli(folder, str(path), "-o", str(tmp_path / "ev.json"))
    assert made.returncode == 0, made.stderr
    done = _cli(folder, str(tmp_path / "ev.json"), "-o", str(tmp_path / "saved"))
    assert done.returncode == 0, done.stderr
    saved = json.loads((tmp_path / "ev.json").read_text(encoding="utf-8"))
    assert _unseen(saved, json.loads((tmp_path / "saved.report.json").read_text(encoding="utf-8"))) == []
    assert {"lines_left_out", "writers"} <= set(evidence) & set(saved)
    made = _evidence_cli(folder, str(folder), "--rank", "all", "-o", str(tmp_path / "all.json"))
    assert made.returncode == 0, made.stderr
    every = json.loads((tmp_path / "all.json").read_text(encoding="utf-8"))
    checked = set()
    for doc, given in ((evidence, {"manifest": view["manifest"], "rank_file": {**view, "peers": []}}), (saved, {}),
                       (every, {})):
        held, unread = _not_read_where_named(doc, **given)
        assert unread == []
        checked |= set(held)
    assert {"lines_left_out", "writers"} <= checked
    assert tuple(key for key in READ_BY if key not in checked) == NOT_HELD_BY_ANY_INPUT
    markdown = _ev_report._markdown(report)
    for key in ("update_trends", "attention_trends", "weight_jumps", "expert_load"):
        assert f"- `{key}`:" in markdown


def test_a_load_in_a_rolled_back_stretch_names_the_attempt_that_recorded_it(tmp_path):
    """An incomplete load at step 20 inside attempt 1, which writes steps 0 to 29; attempt 2 resumes at 10 and records
    no load. The incident's change names attempt 1, so the report names attempt 1 and counts its rows at step 20."""
    import copy

    pytest.importorskip("torch")
    from test_checkpoint_load_inside_an_attempt import owner_records

    base = owner_records()

    def attempt(lowest: int, highest: int, number: int, load: bool) -> list[dict]:
        rows = []
        for row in base:
            if lowest <= row["step"] <= highest:
                row = {**copy.deepcopy(row), "attempt": number, "run_id": RUN, "rank": 0}
                if not load:
                    row.pop("checkpoint", None)
                rows.append(row)
        return rows

    rows = attempt(0, 29, 1, True) + attempt(10, 25, 2, False)
    report = _report(_write(_folder(tmp_path), rows))
    [found] = [i for i in report["incidents"] if i["kind"] == "resume_incomplete"]
    written = sum(1 for row in rows if row["attempt"] == 1 and row["step"] == 20)
    assert (found["step"], found["attempt"], found["occurrences"]) == (20, 1, written)
    assert (found["guidance"]["location"]["attempt"], found["guidance"]["location"]["attempt_known"]) == (1, True)
    markdown = _ev_report._markdown(report)
    assert "- **Kind:** `resume_incomplete` · **Class:** " in markdown
    assert "**Attempt:** `1` · **Step:** `20`" in markdown
    assert f"- **Rows written at this step in its attempt:** `{written}`" in markdown


def test_invalid_resume_metadata_is_distinct_from_a_missing_position(tmp_path):
    rows = [_row(0, FIRST, 0, resume_position={"source": "private-marker"}),
            _row(1, SECOND, 1, resume_position={"source": "checkpoint", "step": 1},
                 checkpoint={"load": {"saved_after_step": 0}})]
    report = _report(_write(_folder(tmp_path), rows))
    assert [a["resume_source"] for a in report["attempts"]] == ["invalid", "invalid"]
    assert report["attempts"][1]["resumed_from_saved_after_step"] == 0
    assert "private-marker" not in json.dumps(report)


def test_only_a_known_save_step_is_printed_on_the_attempt(tmp_path):
    rows = [_row(0, FIRST, 0, checkpoint={"load": {}}),
            _row(1, SECOND, 1, checkpoint={"load": {"saved_after_step": 0}})]
    report = _report(_write(_folder(tmp_path), rows))
    assert [a["resumed_from_saved_after_step"] for a in report["attempts"]] == [None, 0]
    markdown = _ev_report._markdown(report)
    assert markdown.count("resumed from the save after step") == 1
    assert "resumed from the save after step `0`" in markdown


def test_an_attempt_with_only_scalars_is_never_the_active_training_attempt(tmp_path):
    folder = _folder(tmp_path)
    path = _write(folder, [_scalar(9, 1, 0, 0), _row(5, 2, 1), _scalar(40, 3, 0, 2), _scalar(60, 4, 0, 3)])
    report = _report(path)
    done = _cli(folder, str(folder), "-o", str(tmp_path / "run"))
    assert done.returncode == 0, done.stderr
    aggregate = json.loads((tmp_path / "run.report.json").read_text())
    for item in (report, aggregate):
        attempts = item["attempts"]
        assert [a["status"] for a in attempts] == ["superseded_from_step", "active", "scalar_only", "scalar_only"]
        assert attempts[0]["superseded_from_step"] == 5 and attempts[0]["superseded_rows"] == 0
        for span in attempts[2:]:
            assert span["first_step"] is span["last_step"] is None
            assert not {"superseded_from_step", "superseded_rows"}.intersection(span)
        assert item["progress"]["stored_place"] == item["progress"]["judged_place"] == {"attempt": 2, "step": 5}
        assert _ev_report._markdown(item).count(" · scalar-only") == 2


def test_the_rank_file_names_only_blocks_whose_inputs_are_absent_as_not_recorded(tmp_path):
    folder = _folder(tmp_path)
    row = {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": 0}
    report = _report(_write(folder, [row, {**_scalar(1, 1, 0, 1), "grad_norm": 4.0}]))
    assert report["learning_and_numerics"]["not_recorded"] == [
        "training_loss", "skipped_updates", "gradient_trend", "update_trends", "weight_trends", "weight_jumps",
        "head_trends", "attention_trends", "expert_load", "replica", "activation_across_ranks"]
    assert report["data_and_batch"]["not_recorded"] == ["batch_plan", "loss_weighting", "microbatches", "slices"]
    assert report["performance_and_system"]["not_recorded"] == ["memory"]
    assert report["checkpoints_and_evaluations"]["not_recorded"] == [
        "checkpoint_tensors", "resume_config", "resume_position"]
    assert "Not recorded in the rank's records" in _ev_report._markdown(report)


def test_a_rolled_back_or_unusable_input_still_counts_as_recorded(tmp_path):
    first = _row(3, FIRST, 1, weight_norms={}, update_rms=None, probe={"attention": {}, "head": {}},
                 moe={}, replica_probe=None, replica_spread=None, batch_units=None, loss_weighting=None,
                 slices=None, system={"cuda": None}, checkpoint={"load": {"tensors": None},
                 "more_saves": [{"resume_config": {}}]}, resume_position=None)
    del first["grad_norm"]
    first["clip_grad_norm"] = None
    later = {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": SECOND, "step": 2}
    report = _report(_write(_folder(tmp_path), [first, later]))
    for section in ("learning_and_numerics", "data_and_batch", "performance_and_system", "checkpoints_and_evaluations"):
        assert not report[section].get("not_recorded"), section
    assert "gradient_trend" in report["learning_and_numerics"]["not_in_judged_evidence"]
    assert "memory" in report["performance_and_system"]["not_in_judged_evidence"]


def test_independent_inputs_to_related_blocks_are_kept_separate(tmp_path):
    row = {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": 3}
    later = {**row, "attempt": 2, "step": 2}
    cases = [
        ({"probe": {"head": None}, "system": {"nvml": {}}, "checkpoint": {"load": {"tensors": {}}}},
         {"head_trends", "checkpoint_tensors"}),
        ({"probe": {"attention": {}}, "system": {"cuda": {}}, "checkpoint": {"save": {"resume_config": {}}}},
         {"attention_trends", "memory", "resume_config"}),
        ({"replica": {}, "microbatches_noted": 0, "step_skipped_by": None},
         {"replica", "microbatches", "skipped_updates"}),
        ({"replica_probe": {}, "batch_plan": None, "weights_not_read": {"w": "unavailable"}},
         {"activation_across_ranks", "batch_plan", "weight_trends", "weight_jumps"}),
    ]
    for n, (fields, expected) in enumerate(cases):
        report = _report(_write(tmp_path, [{**row, **fields}, later], name=f"case{n}.rank0"))
        present = {name for section in _ev_report._CARRIED
                   for name in (*report[section]["not_in_judged_evidence"], *report[section]["carried"])}
        assert present == expected


def test_the_folder_keeps_checkpoint_tensor_evidence_for_the_rank_that_recorded_it(tmp_path):
    folder = _folder(tmp_path)
    _write(folder, [_row(0, 1, 0), _row(1, 2, 1, checkpoint={"load": {"tensors": {"state": "compared"}}})])
    _write(folder, [_row(0, 1, 0, rank=1), _row(1, 2, 1, rank=1)], name=f"{RUN}.rank1")
    done = _cli(folder, str(folder), "-o", str(tmp_path / "run"))
    assert done.returncode == 0, done.stderr
    block = json.loads((tmp_path / "run.report.json").read_text())["checkpoints_and_evaluations"]
    assert block["carried"]["checkpoint_tensors_by_rank"] == [
        {"rank": 0, "checkpoint_tensors": {"resumes": 1, "entries": [
            {"rank": 0, "step": 1, "attempt": 2, "state": "compared"}]}}]
    assert "checkpoint_tensors" not in block["not_in_judged_evidence"]
