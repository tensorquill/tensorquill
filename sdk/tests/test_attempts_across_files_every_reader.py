"""A rank's attempts read alike by every reader of a records folder, whichever of the rank's files holds which attempt.

A resumed job may write a session to a file whose name names no rank (`more_files`), so a rank's attempts can lie in
several files of one folder and interleave across them: attempts 1 and 3 in `j.rank0.jsonl`, attempt 2 in a file of
its own. The attempts are put in order across the files by one reading (`compare._rank_reading`), and every reader
takes the rank's records, its lines left out and its end from it: the report of the folder and of one rank, the
evidence of one rank and of every rank, the comparison, the watch of the folder and the MCP server's status of it. So
they all name the attempts 1, 2, 3, attempt 3 the active one, whatever the files are called and however they sort.

Every file is written by capture's own writer (`sink.JsonlSink`), one session a write, as a resumed job writes them.
Each attempt's `ts` is later than the one before, so the attempts' order across the files is 1, 2, 3. The expected
values are worked out from the timeline each case plants: in `interleave`, attempt 1 writes steps 0..3, attempt 2
resumes at 4 and writes 4..6, attempt 3 resumes at 5 and writes 5..8; so attempt 1 is superseded from step 4 with no
row rolled back, attempt 2 is superseded from step 5 with its rows 5 and 6 rolled back, and attempt 3 is active to 8.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tensorquill import evidence as ev
from tensorquill import manifest as _manifest
from tensorquill import mcp_server
from tensorquill import sink

SRC = Path(__file__).resolve().parents[1] / "src"
RUN = "j"
A1, A2, A3 = 1_700_000_000_000, 1_800_000_000_000, 1_900_000_000_000
RANK_FILE = "j.rank0.jsonl"

INTERLEAVE = [(A1, range(0, 4), "rank"), (A2, range(4, 7), "further"), (A3, range(5, 9), "rank")]
ROLLBACK = [(A1, range(0, 8), "rank"), (A2, range(3, 7), "further"), (A3, range(5, 10), "rank")]
EXPECTED = {
    "interleave": [(A1, "superseded_from_step", 4, 0), (A2, "superseded_from_step", 5, 2), (A3, "active", None, None)],
    "rollback": [(A1, "superseded_from_step", 3, 5), (A2, "superseded_from_step", 5, 2), (A3, "active", None, None)],
}


def _row(step: int, attempt: int, rank: int = 0) -> dict[str, Any]:
    return {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": attempt, "step": step,
            "ts": attempt / 1000 + step, "microbatches": 1, "grad_norm": 1.0, "step_skipped": False, "lr": [0.001],
            "training_loss": {"name": "objective", "value": 2.0 + step / 100, "contributions": 1}}


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    """One session: its rows written and the file closed, with the end marker its close leaves."""
    writer = sink.JsonlSink(path)
    writer.write(rows)
    writer.close()
    assert sink.write_end_marker(path, run_id=RUN, rank=rows[-1]["rank"], attempt=rows[-1]["attempt"],
                                 last_step=rows[-1]["step"])


def _folder(where: Path, sessions: list[tuple[int, range, str]], further: str, *, second_rank: bool = False) -> Path:
    """The sessions written in turn, each to the rank's file or to the further file `further`."""
    folder = where / "f"
    folder.mkdir(parents=True)
    for attempt, steps, place in sessions:
        _write(folder / (RANK_FILE if place == "rank" else further), [_row(s, attempt) for s in steps])
    if second_rank:
        _write(folder / "j.rank1.jsonl", [_row(s, A1, rank=1) for s in range(0, 9)])
    _manifest.write_manifest(folder / "j.run.json", {"run_id": RUN, "world_size": 2 if second_rank else 1})
    return folder


def _cli(cwd: Path, *args: str) -> None:
    done = subprocess.run([sys.executable, "-B", "-m", "tensorquill", *args], cwd=cwd,
                          env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]


def _last_attempts(view: dict[str, Any]) -> dict[int, Any]:
    return {entry["rank"]: entry["training_loss"]["last"]["attempt"] for entry in view.get("training_loss_by_rank") or ()}


def _spans(attempts: list[dict[str, Any]], rank: int = 0) -> list[dict[str, Any]]:
    return [{k: v for k, v in span.items() if k != "rank"} for span in attempts if span.get("rank", rank) == rank]


def _answers(folder: Path, out: Path) -> dict[str, Any]:
    """What every reader of the folder says of the rank's attempts, with nothing that names a file."""
    out.mkdir()
    copy = out / "copy"
    shutil.copytree(folder, copy)
    _cli(out, "report", str(folder), "-o", str(out / "rep"))
    _cli(out, "report", str(folder), "--rank", "0", "-o", str(out / "rep0"))
    _cli(out, str(folder), "--rank", "0", "-o", str(out / "one.json"))
    _cli(out, str(folder), "--rank", "all", "-o", str(out / "all.json"))
    _cli(out, "compare", str(folder), str(copy), "-o", str(out / "compare.json"))
    report = json.loads((out / "rep.report.json").read_text())
    rank0 = json.loads((out / "rep0.report.json").read_text())
    one = json.loads((out / "one.json").read_text())
    every = json.loads((out / "all.json").read_text())
    compared = json.loads((out / "compare.json").read_text())
    ev.watch_all_ranks(folder, out / "watch.json", polls=1, interval=0.01)
    watched = json.loads((out / "watch.json").read_text())
    status = mcp_server.get_all_ranks_status(mcp_server.Source(folder), {})
    listed = subprocess.run([sys.executable, "-B", "-m", "tensorquill", "runs", str(folder), "--json"], cwd=out,
                            env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
                            timeout=300)
    assert listed.returncode == 0, listed.stderr[-2000:]
    row = json.loads(listed.stdout)[0]
    return {
        "report": {"attempts": _spans(report["attempts"]), "place": report["progress"]["stored_place"],
                   "judged": report["progress"]["judged_place"], "state": report["progress"]["run_state"]["state"]},
        "report_rank": {"attempts": _spans(rank0["attempts"]), "place": rank0["progress"]["stored_place"],
                        "judged": rank0["progress"]["judged_place"], "state": rank0["progress"]["run_state"]["state"]},
        "evidence_rank": {"last": {0: one["training_loss"]["last"]["attempt"]}, "state": one["run_state"]["state"]},
        "evidence_all": {"last": _last_attempts(every), "state": every["run_state"]["state"]},
        "compare": {"runs": [{k: run.get(k) for k in ("last_step", "run_state")} for run in compared["runs"]],
                    "same": compared["checked"]["same"], "differs": compared["checked"]["differs"]},
        "watch": {"last": _last_attempts(watched), "state": watched["run_state"]["state"]},
        "mcp_status": {"last": _last_attempts(status), "state": (status.get("run_state") or {}).get("state")},
        "runs": {"end": {k: row["end"].get(k) for k in ("state", "closed_ranks", "capture_stopped_ranks")},
                 "last_step": row.get("last_step")},
    }


def _said(spans: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [(s["attempt"], s["status"], s.get("superseded_from_step"), s.get("superseded_rows")) for s in spans]


@pytest.mark.parametrize("further", ["again.jsonl", "zz.jsonl"], ids=["sorts_first", "sorts_last"])
@pytest.mark.parametrize("case", ["interleave", "rollback"])
def test_every_reader_names_the_attempts_one_two_three_with_three_active(tmp_path, case, further):
    folder = _folder(tmp_path, INTERLEAVE if case == "interleave" else ROLLBACK, further)
    said = _answers(folder, tmp_path / "out")
    assert _said(said["report"]["attempts"]) == EXPECTED[case]
    assert said["report"] == said["report_rank"], "the report of the folder and of the rank say the same"
    assert said["report"]["place"]["attempt"] == A3 and said["report"]["judged"]["attempt"] == A3
    for reader in ("evidence_rank", "evidence_all", "watch", "mcp_status"):
        assert said[reader]["last"] == {0: A3}, reader
    states = {reader: said[reader]["state"] for reader in ("report", "evidence_rank", "evidence_all", "watch")}
    assert len(set(states.values())) == 1, states


@pytest.mark.parametrize("further", ["again.jsonl", "zz.jsonl"], ids=["sorts_first", "sorts_last"])
def test_a_second_rank_in_one_file_beside_a_rank_whose_attempts_interleave(tmp_path, further):
    folder = _folder(tmp_path, INTERLEAVE, further, second_rank=True)
    said = _answers(folder, tmp_path / "out")
    assert _said(said["report"]["attempts"]) == EXPECTED["interleave"]
    assert said["report"]["attempts"] == said["report_rank"]["attempts"]
    for reader in ("evidence_all", "watch", "mcp_status"):
        assert said[reader]["last"] == {0: A3, 1: A1}, reader
    assert said["evidence_rank"]["last"] == {0: A3}


def test_every_reader_says_the_same_whichever_file_holds_which_attempt(tmp_path):
    """The same records, the three sessions written to the rank's file and the further file in every way that keeps
    the rank's file first: each reader's answer is one answer for them all."""
    places = {"rank_rank_rank": ("rank", "rank", "rank"), "rank_further_rank": ("rank", "further", "rank"),
              "rank_rank_further": ("rank", "rank", "further"), "rank_further_further": ("rank", "further", "further")}
    answers = {}
    for name, where in places.items():
        for further in ("again.jsonl", "zz.jsonl"):
            sessions = [(attempt, steps, place) for (attempt, steps, _), place in zip(INTERLEAVE, where)]
            folder = _folder(tmp_path / f"{name}_{further[:2]}", sessions, further)
            answers[f"{name}_{further[:2]}"] = _answers(folder, tmp_path / f"{name}_{further[:2]}" / "out")
    first = next(iter(answers.values()))
    assert _said(first["report"]["attempts"]) == EXPECTED["interleave"]
    for name, said in answers.items():
        for reader, answer in said.items():
            assert answer == first[reader], (name, reader)


@pytest.mark.parametrize("where", [("rank", "rank", "further"), ("rank", "further", "rank")],
                         ids=["newest_further", "newest_in_rank_file"])
def test_the_rank_s_end_is_the_end_of_the_file_that_holds_its_newest_record(tmp_path, where):
    """The session of attempt 3 stops capture (a stop notice in place of its end marker) and the other file was
    closed: every reader says the rank's capture stopped, as it says of the same records in one file."""
    sessions = [(attempt, steps, place) for (attempt, steps, _), place in zip(INTERLEAVE, where)]
    folder = _folder(tmp_path / "two", sessions, "again.jsonl")
    alone = _folder(tmp_path / "one", [(attempt, steps, "rank") for attempt, steps, _ in INTERLEAVE], "again.jsonl")
    for newest in (folder / ("again.jsonl" if where[2] == "further" else RANK_FILE), alone / RANK_FILE):
        sink.end_marker_path(newest).unlink()
        assert sink.write_stop_notice(newest, run_id=RUN, rank=0, attempt=A3, reason="sink_error", step=8)
    said, reference = _answers(folder, tmp_path / "two" / "out"), _answers(alone, tmp_path / "one" / "out")
    assert {said[reader]["state"] for reader in ("report", "evidence_rank", "evidence_all", "watch")} == {"unknown"}
    assert said == reference


def _scalar(step: int, attempt: int) -> dict[str, Any]:
    return {"schema_version": 2, "record": "scalars", "run_id": RUN, "rank": 0, "attempt": attempt, "step": step,
            "seq": 0, "ts": attempt / 1000 + step + 0.5, "scalars": {"eval/loss": 3.0}}


def _stopped_session(path: Path, rows: list[dict[str, Any]], step: int | None) -> None:
    """A session of attempt 2 on `path` that writes `rows` (none, or a scalar-only record) and whose capture stops."""
    writer = sink.JsonlSink(path)
    if rows:
        writer.write(rows)
    writer.close()
    sink.end_marker_path(path).unlink(missing_ok=True)
    assert sink.write_stop_notice(path, run_id=RUN, rank=0, attempt=A2, reason="sink_error", step=step)


@pytest.mark.parametrize("further", ["again.jsonl", "zz.jsonl"], ids=["sorts_first", "sorts_last"])
@pytest.mark.parametrize("written", ["a_scalar_only_record", "nothing"])
def test_a_resumed_session_that_stops_in_a_file_of_its_own_reads_as_in_one_file(tmp_path, written, further):
    """Attempt 1 writes steps 0..4 to the rank's file and closes it; attempt 2 resumes in a file of its own, writes a
    scalar-only record at step 5 or nothing, and its capture stops. Every reader, the runs listing among them, says
    of the rank what it says of the same sessions in one file: its capture stopped, so the run is unknown, both
    reports list the same attempts, and the listing's end is the stop."""
    rows = [_scalar(5, A2)] if written == "a_scalar_only_record" else []
    step = 5 if rows else None
    two = tmp_path / "two" / "f"
    two.mkdir(parents=True)
    _write(two / RANK_FILE, [_row(s, A1) for s in range(5)])
    _stopped_session(two / further, rows, step)
    _manifest.write_manifest(two / "j.run.json", {"run_id": RUN, "world_size": 1})
    one = tmp_path / "one" / "f"
    one.mkdir(parents=True)
    _write(one / RANK_FILE, [_row(s, A1) for s in range(5)])
    _stopped_session(one / RANK_FILE, rows, step)
    _manifest.write_manifest(one / "j.run.json", {"run_id": RUN, "world_size": 1})
    said, reference = _answers(two, tmp_path / "two" / "out"), _answers(one, tmp_path / "one" / "out")
    assert {said[reader]["state"] for reader in ("report", "report_rank", "evidence_rank", "evidence_all", "watch",
                                                  "mcp_status")} == {"unknown"}
    assert said["runs"]["end"]["capture_stopped_ranks"] == [0]
    assert [span["attempt"] for span in said["report"]["attempts"]] == ([A1, A2] if rows else [A1])
    assert said == reference


def _stop(path: Path, attempt: int, step: int) -> None:
    """The session that wrote `path` stopped capture after `step`: a stop notice in place of its end marker."""
    sink.end_marker_path(path).unlink(missing_ok=True)
    assert sink.write_stop_notice(path, run_id=RUN, rank=0, attempt=attempt, reason="sink_error", step=step)


def _alone(where: Path, end: str | None) -> Path:
    """Attempt 1's steps 0..8 in the rank's file alone, its session closed, closed by an exception (`raised`),
    stopped (`stopped`) or never closed, its end marker unreadable (`unreadable`), or step 9 written to the file
    after its close (`written_after_close`)."""
    folder = where / "f"
    folder.mkdir(parents=True)
    _write(folder / RANK_FILE, [_row(s, A1) for s in range(9)])
    if end == "stopped":
        _stop(folder / RANK_FILE, A1, 8)
    elif end is None:
        sink.end_marker_path(folder / RANK_FILE).unlink()
    elif end == "raised":
        assert sink.write_end_marker(folder / RANK_FILE, run_id=RUN, rank=0, attempt=A1, last_step=8,
                                     exception=RuntimeError("the step raised"))
    elif end == "unreadable":
        sink.end_marker_path(folder / RANK_FILE).write_text("not a marker", encoding="utf-8")
    elif end == "written_after_close":
        with open(folder / RANK_FILE, "a", encoding="utf-8") as late:
            late.write(json.dumps(_row(9, A1)) + "\n")
    _manifest.write_manifest(folder / "j.run.json", {"run_id": RUN, "world_size": 1})
    return folder


@pytest.mark.parametrize("marker", ["of_the_attempt", "naming_no_attempt"])
@pytest.mark.parametrize("further_end", ["stopped", None], ids=["further_stopped", "further_not_closed"])
def test_an_end_beside_a_file_without_the_newest_record_tells_nothing(tmp_path, marker, further_end):
    """Attempt 1 writes steps 0..5 to the rank's file and closes it (its marker names the attempt, or none), then
    steps 6..8 to a file of its own, which stops capture or never closes. The rank's newest record is only in the
    second file, so the first file's marker tells nothing: every reader says what it says of steps 0..8 in one file
    ending as the second file ends."""
    folder = tmp_path / "two" / "f"
    folder.mkdir(parents=True)
    rows = [_row(s, A1) for s in range(6)]
    writer = sink.JsonlSink(folder / RANK_FILE)
    writer.write(rows)
    writer.close()
    assert sink.write_end_marker(folder / RANK_FILE, run_id=RUN, rank=0, attempt=A1 if marker == "of_the_attempt" else None,
                                 last_step=5)
    _write(folder / "zz.jsonl", [_row(s, A1) for s in range(6, 9)])
    if further_end == "stopped":
        _stop(folder / "zz.jsonl", A1, 8)
    else:
        sink.end_marker_path(folder / "zz.jsonl").unlink()
    _manifest.write_manifest(folder / "j.run.json", {"run_id": RUN, "world_size": 1})
    said, reference = _answers(folder, tmp_path / "two" / "out"), _answers(_alone(tmp_path / "one", further_end),
                                                                            tmp_path / "one" / "out")
    if further_end == "stopped":
        assert said["evidence_all"]["state"] == "unknown" and said["runs"]["end"]["capture_stopped_ranks"] == [0]
    else:
        assert said["runs"]["end"]["state"] == "not_closed" and not said["runs"]["end"]["closed_ranks"]
    assert said == reference


def _ends(out: Path, folder: Path) -> dict[str, Any]:
    """How the rank ended, in the readers that say it: the report of the rank, the evidence of the rank and the runs
    listing, read from what `_answers` wrote to `out`."""
    rank0 = json.loads((out / "rep0.report.json").read_text())["progress"]["run_end"]
    one = json.loads((out / "one.json").read_text())["run_end"]
    listed = subprocess.run([sys.executable, "-B", "-m", "tensorquill", "runs", str(folder), "--json"], cwd=out,
                            env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
                            timeout=300)
    assert listed.returncode == 0, listed.stderr[-2000:]
    end = json.loads(listed.stdout)[0]["end"]
    return {"report_rank": {k: rank0.get(k) for k in ("state", "outcome")},
            "evidence_rank": {k: one.get(k) for k in ("state", "outcome")},
            "runs": {k: end.get(k) for k in ("state", "closed_ranks", "raised_ranks")}}


def _copy(original: Path, copy: Path, kind: str) -> None:
    if kind == "bytes":
        copy.write_bytes(original.read_bytes())
    else:
        lines = original.read_text(encoding="utf-8").splitlines()
        copy.write_text("".join(json.dumps(dict(reversed(list(json.loads(line).items())))) + "\n" for line in lines),
                        encoding="utf-8")


@pytest.mark.parametrize("original_end, kind, name, copy_end", [
    ("stopped", "bytes", "x.bak.jsonl", "closed"),
    ("stopped", "key_order", "x.bak.jsonl", "closed"),
    ("stopped", "key_order", "x.bak.jsonl", None),
    ("stopped", "key_order", "a.bak.jsonl", None),
    ("stopped", "bytes", "a.bak.jsonl", None),
    ("stopped", "bytes", "a.bak.jsonl", "closed"),
    ("closed", "bytes", "a.bak.jsonl", None),
    ("closed", "key_order", "a.bak.jsonl", None),
    ("unreadable", "bytes", "a.bak.jsonl", "closed"),
    ("unreadable", "bytes", "x.bak.jsonl", "closed"),
    ("written_after_close", "bytes", "a.bak.jsonl", "closed"),
    ("written_after_close", "bytes", "x.bak.jsonl", "closed"),
    ("raised", "bytes", "a.bak.jsonl", "closed"),
    ("raised", "bytes", "x.bak.jsonl", "closed"),
    ("closed", "bytes", "a.bak.jsonl", "raised"),
    ("closed", "bytes", "x.bak.jsonl", "raised"),
])
def test_a_whole_copy_of_the_rank_s_file_changes_nothing(tmp_path, original_end, kind, name, copy_end):
    """A whole copy of the rank's file beside it, byte for byte or with each record's keys in another order, its name
    sorting first or last, with no end marker or with a clean one of its own: every reader, the listing among them,
    says what it says of the rank's file alone. A stop of the original, a marker of it that cannot be read or one
    written before more records is not outweighed by the copy's clean marker, and a copy read first does not hide the
    original's end. A marker of a session that raised, on the original or on the copy, outweighs a clean one: every
    reader says what it says of the file alone closed by that exception."""
    raised = "raised" in (original_end, copy_end)
    alone = _alone(tmp_path / "one", "raised" if raised else original_end)
    folder = _alone(tmp_path / "two", original_end)
    _copy(folder / RANK_FILE, folder / name, kind)
    if copy_end is not None:
        assert sink.write_end_marker(folder / name, run_id=RUN, rank=0, attempt=A1,
                                     last_step=9 if original_end == "written_after_close" else 8,
                                     exception=RuntimeError("the step raised") if copy_end == "raised" else None)
    said, reference = _answers(folder, tmp_path / "two" / "out"), _answers(alone, tmp_path / "one" / "out")
    assert said["runs"]["end"]["state"] == ("closed" if original_end in ("closed", "raised") else "not_closed")
    assert said == reference
    if raised:
        ends = _ends(tmp_path / "two" / "out", folder)
        assert ends["evidence_rank"]["outcome"] == ends["report_rank"]["outcome"] == "raised"
        assert ends["runs"]["raised_ranks"] == [0]
        assert ends == _ends(tmp_path / "one" / "out", alone)
