"""A records folder served by `python -m tensorquill serve --records` that holds files ending as records files the server
does not read: a rank's second session written to a file of its own (`sink=tensorquill.JsonlSink(<folder>/again-0.jsonl)`,
the same run ID and rank, its own attempt), which is named as no rank's records file, and a rank's file whose run ID the
server refuses. The server stores nothing of either, so its surfaces show the run without them; each is listed under
`/v1/status`'s `records` (`listed`, `listed_first`) with why, and the command says each once on its own output, the name
written as text on one line whatever it holds. Hidden files and files of other endings are not listed."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import pytest

from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
from tensorquill import judge as jd
from tensorquill import manifest

NOT_NAMED = ("not named <run_id>.rank<N>.jsonl (or .jsonl.gz), the one name of a rank's records file this server "
             "reads, so nothing of it is stored; tensorquill <folder> and tensorquill report <folder> read such a file")
RUN_ID_REFUSED = "its run ID holds a character other than letters, digits, '-', '_' and '.'; nothing of it is stored"
SAID = "python -m tensorquill serve: the records folder's file "

needs_binary = pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
needs_pyarrow = pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")


def _lines(run: str, attempt: int, steps: range) -> str:
    return "".join(json.dumps({"schema_version": 1, "run_id": run, "rank": 0, "attempt": attempt, "step": step,
                               "ts": float(step), "grad_norm": 1.0, "loss": 1.0}) + "\n" for step in steps)


def _served(tmp_path: Path, records: Path, run: str, last: int) -> tuple[dict, list[str]]:
    """The status's `records` once the run's rank 0 is judged through `last` and the command said a file's line, and
    the command's lines of standard error after 3 s more (the judge looks every 0.3 s, so it has passed again)."""
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, run, {0: last}), "rank 0 judged")
        served.wait_for(lambda: any(line.startswith(SAID) for line in served.err), "a file of the folder said")
        time.sleep(3)
        progress = served.get("/v1/status")[1]["records"]
    finally:
        assert served.stop() == 0, served.said()
    return progress, list(served.err)


@needs_binary
@needs_pyarrow
def test_a_second_session_s_own_file_is_listed_with_why_and_said_once(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    (records / "known-update.rank0.jsonl").write_text(_lines("known-update", 1, range(10)))
    (records / "again-0.jsonl").write_text(_lines("known-update", 2, range(5, 15)))
    (records / "again-1.jsonl.gz").write_bytes(gzip.compress(_lines("known-update", 2, range(5, 15)).encode()))
    (records / ".hidden.jsonl").write_text(_lines("known-update", 3, range(1)))
    (records / "notes.md").write_text("not records\n")
    (records / "kept.jsonl").mkdir()
    progress, err = _served(tmp_path, records, "known-update", 9)
    named = {entry["file"]: entry["reason"] for entry in progress["listed_first"]}
    assert named == {"again-0.jsonl": NOT_NAMED, "again-1.jsonl.gz": NOT_NAMED}, progress
    assert progress["listed"] == 2, progress
    said = [line for line in err if line.startswith(SAID)]
    assert said == [f"{SAID}'again-0.jsonl' is not read: {NOT_NAMED}",
                    f"{SAID}'again-1.jsonl.gz' is not read: {NOT_NAMED}"], "\n".join(err)


@needs_binary
@needs_pyarrow
def test_a_refused_run_id_and_names_that_hold_markup_or_a_newline_are_listed_and_said_as_text(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    (records / "cmd.rank0.jsonl").write_text(_lines("cmd", 1, range(10)))
    markup = "<img src=x onerror=alert(1)>"
    (records / f"{markup}.rank0.jsonl").write_text(_lines(markup, 1, range(10)))
    forged = "two\npython -m tensorquill serve: forged.jsonl"
    (records / forged).write_text(_lines("cmd", 2, range(10, 12)))
    wiped = "\x1b[2Jwiped.jsonl"
    (records / wiped).write_text(_lines("cmd", 2, range(10, 12)))
    progress, err = _served(tmp_path, records, "cmd", 9)
    named = {entry["file"]: entry["reason"] for entry in progress["listed_first"]}
    assert named == {f"{markup}.rank0.jsonl": RUN_ID_REFUSED, forged: NOT_NAMED, wiped: NOT_NAMED}, progress
    assert progress["listed"] == 3, progress
    said = sorted(line for line in err if line.startswith(SAID))
    assert said == sorted([
        f"{SAID}'{markup}.rank0.jsonl' is not read: {RUN_ID_REFUSED}",
        f"{SAID}'two\\npython -m tensorquill serve: forged.jsonl' is not read: {NOT_NAMED}",
        f"{SAID}'\\x1b[2Jwiped.jsonl' is not read: {NOT_NAMED}",
    ]), "\n".join(err)
    assert not any(line.startswith("python -m tensorquill serve: forged") for line in err), "\n".join(err)
    assert not any("\x1b" in line for line in err), "\n".join(err)


PRIVATE_NAMES = ("C:\\Users\\alice\\notes.jsonl", "api_key=planted-value-123.jsonl", "password=notreal-1234.jsonl")
PRIVATE_PARTS = ("notes.jsonl", "api_key", "planted-value", "password", "notreal")


@needs_binary
@needs_pyarrow
def test_a_name_that_holds_a_credential_or_a_private_path_is_served_and_said_as_the_shared_cleaner_gives_it(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    (records / "cmd.rank0.jsonl").write_text(_lines("cmd", 1, range(10)))
    for name in PRIVATE_NAMES:
        (records / name).write_text(_lines("cmd", 2, range(10, 12)))
    served = Served(tmp_path, records, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, "cmd", {0: 9}), "rank 0 judged")
        served.wait_for(lambda: sum(line.startswith(SAID) for line in served.err) == 3, "the folder's files said")
        time.sleep(3)
        status = served.get("/v1/status")[1]
    finally:
        assert served.stop() == 0, served.said()
    cleaned = ["<redacted:private_path>", "<redacted:credential>", "<redacted:credential>"]
    assert [manifest.sanitize_text(name) for name in PRIVATE_NAMES] == cleaned
    progress = status["records"]
    assert progress["listed_first"] == [{"file": name, "reason": NOT_NAMED} for name in cleaned], progress
    assert progress["listed"] == 3, progress
    said = sorted(line for line in served.err if line.startswith(SAID))
    assert said == sorted(f"{SAID}'{name}' is not read: {NOT_NAMED}" for name in cleaned), served.said()
    answer = json.dumps(status, ensure_ascii=False)
    output = served.said()
    for part in PRIVATE_PARTS:
        assert part not in answer, answer
        assert part not in output, output


def test_the_command_says_a_name_as_the_shared_cleaner_gives_it_and_two_names_cleaned_alike_twice():
    raw = [{"file": name, "reason": "why"} for name in PRIVATE_NAMES]
    expected = ["the records folder's file '<redacted:private_path>' is not read: why",
                "the records folder's file '<redacted:credential>' is not read: why",
                "the records folder's file '<redacted:credential>' is not read: why"]
    for first in (raw, [{**entry, "file": manifest.sanitize_text(entry["file"])} for entry in raw]):
        said: set = set()
        assert jd._not_read_lines({"listed": 3, "listed_first": first}, said, 0) == (expected, 0)
        assert jd._not_read_lines({"listed": 3, "listed_first": first}, said, 0) == ([], 0)
        assert not any(part in str(said) for part in PRIVATE_PARTS), said
    said = set()
    jd._not_read_lines({"listed": 2, "listed_first": raw[:2]}, said, 0)
    assert jd._not_read_lines({"listed": 3, "listed_first": raw}, said, 0) == ([expected[2]], 0)


def test_the_command_says_each_file_once_and_counts_those_the_status_does_not_name():
    said: set[str] = set()
    first = [{"file": f"own-{n:04}.jsonl", "reason": "why"} for n in range(50)]
    lines, more = jd._not_read_lines({"listed": 3000, "listed_first": first}, said, 0)
    assert lines[:2] == ["the records folder's file 'own-0000.jsonl' is not read: why",
                         "the records folder's file 'own-0001.jsonl' is not read: why"]
    assert len(lines) == 51 and more == 2950
    assert lines[-1] == ("2950 more files of the records folder are not read: /v1/status counts them (records.listed) "
                         "and names the first 50")
    assert jd._not_read_lines({"listed": 3000, "listed_first": first}, said, more) == ([], 2950)
    assert jd._not_read_lines({"listed": 2999, "listed_first": first}, said, more) == ([], 2950)
    later = [*first[1:], {"file": "own-3000.jsonl", "reason": "a\nb"}]
    assert jd._not_read_lines({"listed": 3001, "listed_first": later}, said, more) == (
        ["the records folder's file 'own-3000.jsonl' is not read: a\\nb",
         "2951 more files of the records folder are not read: /v1/status counts them (records.listed) and names the "
         "first 50"], 2951)
    assert jd._not_read_lines(None, said, 7) == ([], 7)
    assert jd._not_read_lines({"listed": 0, "listed_first": []}, set(), 0) == ([], 0)
