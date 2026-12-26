"""The report of a run chosen from a folder of records files: `tensorquill report <folder> [--run RUN_ID] [--rank N]`.

Every expected value is worked out from what each case plants. The records files are written by capture's own writer
(`sink.JsonlSink`, one session a write per attempt, as a resumed job appends to its file), the end markers and stop
notices by `sink.write_end_marker` and `sink.write_stop_notice`, the manifests by `manifest.write_manifest`, as
`tensorquill.init` writes them. A run's `attempt` is the Unix time in milliseconds its session started.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from _report_names import names, tied

from tensorquill import manifest as _manifest
from tensorquill import sink

SRC = Path(__file__).resolve().parents[1] / "src"
AT = "2026-12-25T00:00:00Z"
FIRST, SECOND = 1_700_000_000_000, 1_800_000_000_000


def _row(run_id: str, rank: int, step: int, attempt: int = FIRST, loss: object = 2.0) -> dict:
    return {"schema_version": 1, "run_id": run_id, "rank": rank, "attempt": attempt, "step": step,
            "ts": 1_700_000_000.0 + step, "microbatches": 1, "grad_norm": 1.0, "step_skipped": False,
            "training_loss": {"name": "objective", "value": loss, "contributions": 1}, "scalars": {"loss": 2.0}}


def _write(path: Path, rows: list[dict]) -> Path:
    for attempt in dict.fromkeys(r["attempt"] for r in rows):
        writer = sink.JsonlSink(path)
        writer.write([r for r in rows if r["attempt"] == attempt])
        writer.close()
    return path


def _manifest_of(folder: Path, run_id: str, *, world: int | None, name: str = "same", project: str = "shared",
                 created_at: str = "2026-12-01T00:00:00Z", **more) -> None:
    document = {"run_id": run_id, "project": project, "name": name, "created_at": created_at, **more}
    if world is not None:
        document["world_size"] = world
    assert _manifest.write_manifest(_manifest.local_manifest_path(folder / f"{run_id}.rank0.jsonl", run_id), document)


def _plant(folder: Path, run_id: str, ranks, *, world: int | None, attempt: int = FIRST, steps: int = 3,
           **labels) -> None:
    for rank in ranks:
        _write(folder / f"{run_id}.rank{rank}.jsonl", [_row(run_id, rank, step, attempt) for step in range(steps)])
    _manifest_of(folder, run_id, world=world, **labels)


def _cli(cwd: Path, *args: str, text: bool = True) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-B", "-m", "tensorquill", "report", *args], cwd=cwd, env=env,
                          capture_output=True, text=text, timeout=120)


def _listed(stderr: str) -> list[str]:
    """The lines of the runs listed, after the refusal's own line."""
    lines = stderr.splitlines()
    head = next(n for n, line in enumerate(lines) if "tensorquill report: error:" in line)
    return lines[head + 1:]


def _written(out: Path) -> dict:
    return json.loads(next(out.glob("*.report.json")).read_text(encoding="utf-8"))


def _report(folder: Path, wanted: str | None = None) -> dict:
    """The report made in this process, checked against its own Markdown."""
    from tensorquill import evidence_report as _ev_report
    from tensorquill import evidence_report_runs as _runs_report

    run, runs = _runs_report._choose(folder, wanted)
    report, _ = _runs_report._folder_report(folder, run, runs, generated_at_utc=AT)
    assert _ev_report._verify(report, _ev_report._markdown(report)) == []
    return report


@pytest.fixture
def places(tmp_path):
    folder, out = tmp_path / "tensorquill-out", tmp_path / "reports"
    folder.mkdir()
    out.mkdir()
    return folder, out


# --- Choosing the run ----------------------------------------------------------------------------------------------


def test_a_folder_of_one_run_is_reported_without_naming_it(places):
    folder, out = places
    _plant(folder, "solo", [0, 1], world=2)
    done = _cli(out, str(folder))
    assert done.returncode == 0, done.stderr
    report = _written(out)
    assert report["snapshot"]["source_kind"] == "records_folder"
    scope = report["scope"]
    assert (scope["run_id"], scope["all_ranks"], scope["ranks_covered"], scope["ranks_missing"]) == (
        "solo", True, [0, 1], [])
    assert scope["single_rank_disclaimer"] is None and "file_name_disagreements" not in scope
    assert sorted(p.name for p in out.iterdir()) == ["solo.report.json", "solo.report.md"]
    markdown = (out / "solo.report.md").read_text(encoding="utf-8")
    assert ("- **Source:** a folder of records files, every rank of run `solo` judged here by the Python detectors"
            " with the default thresholds") in markdown


def test_a_folder_of_several_runs_is_refused_and_lists_them_until_one_is_named(places):
    """Two runs share a name and a project; `newer` started last and was written to last. Neither is picked."""
    folder, out = places
    _plant(folder, "older", [0], world=1, created_at="2026-12-01T00:00:00Z", attempt=FIRST)
    _plant(folder, "newer", [0], world=1, created_at="2026-12-02T00:00:00Z", attempt=SECOND)
    done = _cli(out, str(folder))
    assert done.returncode == 2, done.stdout
    assert list(out.iterdir()) == []
    assert "holds 2 runs; choose one with --run RUN_ID (its whole ID):" in done.stderr
    assert _listed(done.stderr) == [
        "  newer · name same · project shared · created 2026-12-02T00:00:00Z · last attempt started 2027-01-15T08:00:00Z",
        "  older · name same · project shared · created 2026-12-01T00:00:00Z · last attempt started 2023-11-14T22:13:20Z",
    ]


def test_an_explicit_run_is_reported_and_borrows_nothing_from_the_other(places):
    """Run `newer` has a stop notice and an end marker; run `older` has neither: none of them reaches `older`."""
    folder, out = places
    _plant(folder, "older", [0], world=1, name="first", created_at="2026-12-01T00:00:00Z")
    _plant(folder, "newer", [0], world=1, name="second", created_at="2026-12-02T00:00:00Z", attempt=SECOND)
    newer = folder / "newer.rank0.jsonl"
    assert sink.write_stop_notice(newer, run_id="newer", rank=0, attempt=SECOND, reason="sink_error", step=2)
    sink.write_end_marker(newer, run_id="newer", rank=0, attempt=SECOND, last_step=2)
    done = _cli(out, str(folder), "--run", "older")
    assert done.returncode == 0, done.stderr
    report = _written(out)
    assert (report["scope"]["run_id"], report["scope"]["name"]) == ("older", "first")
    assert report["progress"]["capture_stopped"] == [] and report["scope"]["ranks_stopped"] == []
    assert report["snapshot"]["run_closed_at_snapshot"] is not True
    text = next(out.glob("*.report.json")).read_text(encoding="utf-8")
    assert "second" not in text and "2026-12-02" not in text and "sink_error" not in text


@pytest.mark.parametrize("given", ["absent", "olde", "OLDER", "first"], ids=["absent", "prefix", "case", "name"])
def test_a_run_the_folder_does_not_hold_by_that_exact_id_is_refused(places, given):
    folder, out = places
    _plant(folder, "older", [0], world=1, name="first")
    _plant(folder, "newer", [0], world=1, name="second")
    done = _cli(out, str(folder), "--run", given)
    assert done.returncode == 2, done.stdout
    assert f"holds no run with the ID {given!r}; the run IDs there:" in done.stderr
    assert [line.split(" · ")[0] for line in _listed(done.stderr)] == ["  newer", "  older"]
    assert list(out.iterdir()) == []


def test_run_with_a_file_is_refused(places):
    folder, out = places
    _plant(folder, "solo", [0], world=1)
    done = _cli(out, str(folder / "solo.rank0.jsonl"), "--run", "solo")
    assert done.returncode == 2 and "--run is read with a folder of records files alone" in done.stderr
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("odd, shown", [
    ("a\rb\x1b[31m<b>x</b>\u202e", "a\\rb\\x1b[31m<b>x</b>\\u202e"),
    ("see /Users/someone/secret", None),
], ids=["controls-and-markup", "private-path"])
def test_the_listed_text_of_a_run_is_sanitized_and_runs_are_told_apart_by_id(places, odd, shown):
    """Read as bytes: a text read with universal newlines would turn a carriage return into a line break itself."""
    folder, out = places
    _plant(folder, "one", [0], world=1, name=odd, created_at=odd)
    _plant(folder, "two", [0], world=1, name=odd, created_at=odd)
    done = _cli(out, str(folder), text=False)
    assert done.returncode == 2
    assert b"\r" not in done.stderr and b"\x1b" not in done.stderr and "\u202e".encode() not in done.stderr
    assert b"/Users/someone" not in done.stderr
    listed = _listed(done.stderr.decode("utf-8"))
    assert [line.split(" · ")[0] for line in listed] == ["  one", "  two"]
    if shown is not None:
        assert all(f"name {shown} ·" in line and f"created {shown} ·" in line for line in listed)


def test_the_runs_are_the_run_ids_the_records_hold_not_the_files_names(places):
    """`x.rank0.jsonl` holds run `y`'s records: the folder holds run `y` alone, reported with the disagreement."""
    folder, out = places
    _write(folder / "x.rank0.jsonl", [_row("y", 0, step) for step in range(3)])
    done = _cli(out, str(folder))
    assert done.returncode == 0, done.stderr
    scope = _written(out)["scope"]
    assert (scope["run_id"], scope["ranks_covered"]) == ("y", [0])
    assert scope["file_name_disagreements"] == [{"file": "x.rank0.jsonl", "named_run_id": "x", "named_rank": 0,
                                                 "recorded_run_ids": ["y"], "recorded_ranks": [0]}]
    assert sorted(p.name for p in out.iterdir()) == ["y.report.json", "y.report.md"]
    refused = _cli(out, str(folder), "--run", "x")
    assert refused.returncode == 2 and "holds no run with the ID 'x'" in refused.stderr


# --- One rank of the run -------------------------------------------------------------------------------------------


def test_rank_narrows_the_report_to_one_rank_with_the_disclaimer(places):
    folder, out = places
    _plant(folder, "pair", [0, 1], world=2)
    _plant(folder, "other", [0], world=1)
    done = _cli(out, str(folder), "--run", "pair", "--rank", "1")
    assert done.returncode == 0, done.stderr
    report = _written(out)
    scope = report["scope"]
    assert (report["snapshot"]["source_kind"], scope["run_id"], scope["rank"], scope["all_ranks"]) == (
        "rank_file", "pair", 1, False)
    assert scope["single_rank_disclaimer"] == (
        "This report covers rank 1 alone; the run has 2 ranks, and no other rank's evidence is in it.")
    absent = _cli(out, str(folder), "--run", "pair", "--rank", "5", "--overwrite")
    assert absent.returncode == 2
    assert "has no records file of rank 5; its records files are of ranks 0-1" in absent.stderr


@pytest.mark.parametrize("world, ranks, rank, stem", [
    (4, (0, 1, 2, 3), 2, "job.rank2"), (None, (0, 1), 1, "job.rank1"), (1, (0,), 0, "job")],
    ids=["four_ranks", "size_unknown", "one_rank"])
@pytest.mark.parametrize("where", ["default", "folder", "prefix", "one_file"])
def test_rank_of_a_folder_carries_the_rank_in_the_name_where_the_report_says_it_covers_that_rank_alone(
        places, world, ranks, rank, stem, where):
    """A job the manifest says has one rank, with no other rank's file, is reported as the run under `--rank 0`.
    `-o` names the files as given; a folder given with `-o` takes the default name."""
    folder, out = places
    _plant(folder, "job", ranks, world=world)
    given = {"default": [], "folder": ["-o", str(out)], "prefix": ["-o", str(out / "x")],
             "one_file": ["-o", str(out / "y.report.json")]}[where]
    done = _cli(out, str(folder), "--rank", str(rank), *given)
    assert done.returncode == 0, done.stderr
    expected = {"prefix": "x", "one_file": "y"}.get(where, stem)
    assert names(out) == [f"{expected}.report.json", f"{expected}.report.md"]
    assert [Path(line).name for line in done.stdout.splitlines()] == names(out)
    if where in ("default", "folder"):
        tied(out)


@pytest.mark.parametrize("run_id, stem", [("job password=hunter2", "redacted-credential-5b675aa8"),
                                          ("exp-X-Amz-Signature=abcd1234", "redacted-credential-5b675aa8"),
                                          ("plain-run", "plain-run")], ids=["password", "signed_query", "kept"])
def test_one_run_gets_one_default_name_from_its_records_file_its_saved_evidence_and_its_folder(
        tmp_path, run_id, stem):
    """A run of one rank reported from its records file, from its evidence saved beside it and from its folder, with
    and without `--rank 0`, and again once the resumed job wrote a file of its own name for the rank: the two files
    are named from the report's own run ID through `manifest.conform_run_id`. For an ID of a credential's shape,
    which `init` refuses and a file written by hand or by an older TensorQuill can hold, the report's ID is the
    sanitizer's mark, so the name is the mark written so a file may hold it and 8 hex digits of the mark's SHA-256.
    An ID the sanitizer keeps names them as before. `-o` names them as given."""
    folder = tmp_path / "tensorquill-out"
    folder.mkdir()
    records = _write(folder / f"{run_id}.rank0.jsonl", [_row(run_id, 0, s) for s in range(4)])
    _manifest_of(folder, run_id, world=1)
    saved = folder / "saved.evidence.json"
    assert _evidence_cli(tmp_path, SRC, str(records), "-o", str(saved)).returncode == 0
    ways = {"records": [records], "records_rank": [records, "--rank", "0"], "saved": [saved], "folder": [folder],
            "folder_rank": [folder, "--rank", "0"], "saved_prefix": [saved, "-o", "x"],
            "folder_one_file": [folder, "-o", "x.report.json"]}
    for resumed in (False, True):
        if resumed:
            _write(folder / "again.jsonl", [_row(run_id, 0, s, SECOND) for s in range(4, 6)])
            ways = {"resumed_folder": [folder], "resumed_folder_rank": [folder, "--rank", "0"]}
        for way, args in ways.items():
            out = tmp_path / way
            out.mkdir()
            done = _cli(out, *map(str, args))
            assert done.returncode == 0, (way, done.stderr)
            expected = "x" if "-o" in args else stem
            assert names(out) == [f"{expected}.report.json", f"{expected}.report.md"], way
            assert [Path(line).name for line in done.stdout.splitlines()] == names(out)
            assert _written(out)["scope"]["run_id"] == ("<redacted:credential>" if "redacted" in stem else run_id)
            assert not any(planted in name for planted in ("hunter2", "password=", "abcd1234", "Signature=")
                           for name in names(out))


def test_a_rank_of_logged_rows_alone_in_two_files_keeps_the_run_s_name(tmp_path):
    """Rank 0 of run `r` holds logged rows alone, in its own file and in the resumed job's: the report of the rank
    names no run of its own, and the files keep the name of the run the folder holds, not the folder's."""
    folder = tmp_path / "logged-only"
    folder.mkdir()
    for name, attempt in (("r.rank0.jsonl", FIRST), ("again.jsonl", SECOND)):
        _write(folder / name, [{"schema_version": 2, "record": "scalars", "run_id": "r", "rank": 0,
                                "attempt": attempt, "step": 5, "seq": 0, "ts": 1.0, "scalars": {"eval/loss": 1.5}}])
    for given, stem in (([], "r"), (["--rank", "0"], "r.rank0")):
        out = tmp_path / f"out{len(given)}"
        out.mkdir()
        done = _cli(out, str(folder), *given)
        assert done.returncode == 0, done.stderr
        assert names(out) == [f"{stem}.report.json", f"{stem}.report.md"]


def test_the_reports_of_two_ranks_and_of_every_rank_lie_side_by_side_in_one_folder(places):
    folder, out = places
    _plant(folder, "pair", [0, 1], world=2)
    for args in (["--rank", "0"], ["--rank", "1"], []):
        done = _cli(out, str(folder), *args)
        assert done.returncode == 0, done.stderr
    assert tied(out) == sorted(f"pair{rank}.report.{kind}" for rank in ("", ".rank0", ".rank1")
                               for kind in ("json", "md"))
    written = {name: (out / name).read_bytes() for name in names(out)}
    again = _cli(out, str(folder), "--rank", "1")
    assert again.returncode == 2 and "--overwrite" in again.stderr, again.stderr
    assert {name: (out / name).read_bytes() for name in names(out)} == written


# --- What each incident says of itself ----------------------------------------------------------------------------


def test_each_incident_of_a_folder_of_two_ranks_carries_its_proven_tier_and_the_judge_s_sentence(places):
    """Rank 0's training loss is not finite at step 2: `non_finite` by its training-loss branch, which the table
    holds as proven on CPU only; rank 1 writes step 2 twice: `repeated_steps`, proven on a GPU run. Each sentence is
    the one the judge's report of that rank's records gives, in the JSON and the Markdown."""
    from tensorquill import evidence_report as _ev_report
    from tensorquill import judge as _judge
    from tensorquill.evidence_rank import RankJudge

    folder, out = places
    by_rank = {0: [_row("two", 0, s, loss="nan" if s == 2 else 2.0) for s in range(5)],
               1: [_row("two", 1, s) for s in (0, 1, 2, 2, 3, 4)]}
    for rank, records in by_rank.items():
        _write(folder / f"two.rank{rank}.jsonl", records)
    _manifest_of(folder, "two", world=2)
    done = _cli(out, str(folder))
    assert done.returncode == 0, done.stderr
    report = _written(out)
    said = {}
    for rank, records in by_rank.items():
        judge = RankJudge(rank=rank)
        judge.feed(records)
        made = _judge.report_from_evidence(judge.evidence(), attempt=FIRST, last_step=4, steps=len(records))
        said.update({(rank, i["kind"], i["step"]): (i.get("proven"), i.get("sentence")) for i in made["incidents"]})
    assert sorted(said) == [(0, "non_finite", 2), (1, "repeated_steps", 2)]
    assert {(e["rank"], e["kind"], e["step"]): e["proven"] for e in report["incidents"]} == {
        (0, "non_finite", 2): "cpu", (1, "repeated_steps", 2): "gpu"}
    markdown = next(out.glob("*.report.md")).read_text(encoding="utf-8")
    for entry in report["incidents"]:
        proven, sentence = said[(entry["rank"], entry["kind"], entry["step"])]
        assert (entry["proven"], entry["sentence"]) == (proven, sentence)
        assert isinstance(sentence, str) and f"step {entry['step']}" in sentence
        assert f"- **Sentence:** {_ev_report._md(sentence)}" in markdown
    assert "**Sentence:** `null`" not in markdown


# --- Ranks, attempts, places, collisions ---------------------------------------------------------------------------


def test_a_missing_rank_keeps_its_reason(places):
    folder, out = places
    _plant(folder, "pair", [0], world=2)
    done = _cli(out, str(folder))
    assert done.returncode == 0, done.stderr
    scope = _written(out)["scope"]
    assert (scope["ranks_covered"], scope["ranks_missing"]) == ([0], [1])
    assert scope["rank_states"] == [
        {"rank": 0, "state": "current", "reason": None},
        {"rank": 1, "state": "nothing_stored",
         "reason": "the run manifest says world size 2, and no file holds a record of this rank"},
    ]
    report = _written(out)
    assert all(x["check"] != "rank 1" for x in report["coverage"]["degraded_required_checks"])
    assert report["progress"]["run_state"]["state"] == "unknown"
    assert report["coverage"]["optional_not_configured"]
    progress = report["progress"]
    assert (progress["freshness"]["current"], progress["freshness"]["unjudged_steps"]) == (True, 0)
    assert progress["stored_place"] == {"attempt": FIRST, "step": 2}
    markdown = (out / "pair.report.md").read_text(encoding="utf-8")
    assert ("- **Rank** `1`: `nothing_stored` · `the run manifest says world size 2, and no file holds a record of"
            " this rank`") in markdown
    assert "`rank 1`" not in markdown
    assert f"- **Optional measurements not configured:** `{len(report['coverage']['optional_not_configured'])}`" in markdown


def test_a_resumed_job_s_file_of_its_own_name_is_read_with_its_rank(places):
    """`r.rank0.jsonl` holds attempt FIRST, steps 0..4; `again.jsonl`, written by the resumed job, holds attempt
    SECOND, steps 5..7, of the same run and rank: one rank, read from both files, at (SECOND, 7); no collision."""
    folder, _ = places
    _write(folder / "r.rank0.jsonl", [_row("r", 0, s) for s in range(5)])
    _write(folder / "again.jsonl", [_row("r", 0, s, SECOND) for s in range(5, 8)])
    report = _report(folder)
    assert report["scope"]["rank_states"] == [{"rank": 0, "state": "current", "reason": None}]
    assert report["progress"]["ranks"][0]["stored_place"] == {"attempt": SECOND, "step": 7}
    assert [(a["attempt"], a["first_step"], a["last_step"]) for a in report["attempts"]] == [(FIRST, 0, 4),
                                                                                            (SECOND, 5, 7)]


def test_a_rollback_on_rank_one_alone_is_laid_out_for_that_rank(places):
    """Rank 0: attempt FIRST, steps 0..9. Rank 1: attempt FIRST, steps 0..9, then attempt SECOND from step 5 to 9.
    So rank 1's FIRST is superseded from step 5 with its 5 rows 5..9; the ranks stand at (FIRST, 9) and (SECOND, 9),
    and the run has no one place."""
    folder, _ = places
    _write(folder / "roll.rank0.jsonl", [_row("roll", 0, s) for s in range(10)])
    _write(folder / "roll.rank1.jsonl", [_row("roll", 1, s) for s in range(10)]
           + [_row("roll", 1, s, SECOND) for s in range(5, 10)])
    _manifest_of(folder, "roll", world=2)
    report = _report(folder)
    assert report["attempts"] == [
        {"rank": 0, "attempt": FIRST, "first_step": 0, "last_step": 9, "status": "active"},
        {"rank": 1, "attempt": FIRST, "first_step": 0, "last_step": 9, "status": "superseded_from_step",
         "superseded_from_step": 5, "superseded_rows": 5},
        {"rank": 1, "attempt": SECOND, "first_step": 5, "last_step": 9, "status": "active",
         "resume_source": "not_recorded"},
    ]
    assert report["progress"]["ranks"] == [
        {"rank": 0, "stored_place": {"attempt": FIRST, "step": 9}, "judged_place": {"attempt": FIRST, "step": 9},
         "current": True, "why": None},
        {"rank": 1, "stored_place": {"attempt": SECOND, "step": 9}, "judged_place": {"attempt": SECOND, "step": 9},
         "current": True, "why": None},
    ]
    assert report["progress"]["stored_place"] == {"attempt": None, "step": None}
    assert [x["field"] for x in report["source_limitations"]].count("stored_place.attempt") == 1


def test_a_non_finite_update_names_its_rank_attempt_and_rows(places):
    """Rank 1's second attempt writes step 7 with a training loss that is not finite, once."""
    folder, _ = places
    _write(folder / "nan.rank0.jsonl", [_row("nan", 0, s) for s in range(10)])
    _write(folder / "nan.rank1.jsonl", [_row("nan", 1, s) for s in range(10)]
           + [_row("nan", 1, s, SECOND, loss="nan" if s == 7 else 2.0) for s in range(5, 10)])
    _manifest_of(folder, "nan", world=2)
    report = _report(folder)
    [found] = [i for i in report["incidents"] if i["kind"] == "non_finite"]
    assert (found["rank"], found["attempt"], found["step"], found["occurrences"]) == (1, SECOND, 7, 1)
    assert found["guidance"]["location"]["attempt"] == SECOND


def test_a_second_writer_of_a_rank_holds_it_out_as_a_collision(places):
    folder, _ = places
    _plant(folder, "two", [0, 1], world=2)
    _write(folder / "two.rank0.4242.jsonl", [_row("two", 0, s) for s in range(3)])
    report = _report(folder)
    [state] = [s for s in report["scope"]["rank_states"] if s["rank"] == 0]
    assert state["state"] == "rank_collision"
    assert "(two.rank0.jsonl, two.rank0.4242.jsonl)" in state["reason"]
    assert report["scope"]["ranks_covered"] == [1] and 0 in report["scope"]["ranks_missing"]


def test_two_files_whose_records_claim_one_rank_hold_it_out_as_a_collision(places):
    """`c.rank1.jsonl` holds rank 0's records: rank 0 has two files and is held out; rank 1 has none; rank 2 is
    read."""
    folder, _ = places
    _write(folder / "c.rank0.jsonl", [_row("c", 0, s) for s in range(3)])
    _write(folder / "c.rank1.jsonl", [_row("c", 0, s) for s in range(3, 6)])
    _write(folder / "c.rank2.jsonl", [_row("c", 2, s) for s in range(3)])
    _manifest_of(folder, "c", world=3)
    report = _report(folder)
    states = {s["rank"]: s for s in report["scope"]["rank_states"]}
    assert states[0]["state"] == "rank_collision" and "(c.rank0.jsonl, c.rank1.jsonl)" in states[0]["reason"]
    assert states[1] == {"rank": 1, "state": "nothing_stored",
                         "reason": "the run manifest says world size 3, and no file holds a record of this rank"}
    assert states[2] == {"rank": 2, "state": "current", "reason": None}
    assert report["scope"]["file_name_disagreements"] == [
        {"file": "c.rank1.jsonl", "named_run_id": "c", "named_rank": 1, "recorded_run_ids": ["c"],
         "recorded_ranks": [0]}]
    assert report["scope"]["ranks_covered"] == [2]


def test_a_file_that_cannot_be_read_now_is_a_rank_not_read(places, monkeypatch):
    from tensorquill import compare

    folder, _ = places
    _plant(folder, "pair", [0, 1], world=2)
    real = compare._read_local

    def refusing(path, **options):
        if Path(path).name == "pair.rank1.jsonl":
            raise PermissionError(13, "Permission denied")
        return real(path, **options)

    monkeypatch.setattr(compare, "_read_local", refusing)
    report = _report(folder)
    states = {s["rank"]: s for s in report["scope"]["rank_states"]}
    assert states[1]["state"] == "not_read" and "pair.rank1.jsonl" in states[1]["reason"]
    assert report["scope"]["ranks_covered"] == [0]


def test_a_torn_last_line_is_left_out_and_counted_for_its_rank(places):
    folder, _ = places
    _plant(folder, "torn", [0, 1], world=2, steps=4)
    with (folder / "torn.rank1.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"schema_version": 1, "run_id": "torn", "ra')
    report = _report(folder)
    ranks = {r["rank"]: r for r in report["progress"]["ranks"]}
    assert ranks[1]["lines_left_out"] == 1 and "lines_left_out" not in ranks[0]
    assert ranks[1]["stored_place"] == {"attempt": FIRST, "step": 3}


def test_a_rank_whose_settings_contradict_rank_zeros_is_named_with_the_setting(places):
    """Rank 0's manifest records cudnn.benchmark False; rank 1's settings file records it True and agrees on the
    other setting. So rank 1 is compared and differs in that one setting, and nothing of rank 0 stands for it."""
    def settings(benchmark: bool) -> dict:
        return {"read_at": "init", "settings": {"torch.backends.cudnn.benchmark": {"value": benchmark},
                                                "torch.backends.cudnn.deterministic": {"value": False}}}

    folder, out = places
    _plant(folder, "pair", [0, 1], world=2, numerical_settings=settings(False))
    (folder / "pair.rank1.settings.json").write_text(json.dumps(
        {"schema_version": 1, "run_id": "pair", "rank": 1, "numerical_settings": {**settings(True), "starts": 1}}),
        encoding="utf-8")
    done = _cli(out, str(folder))
    assert done.returncode == 0, done.stderr
    divergence = _written(out)["provenance"]["numerical_settings"]["rank_divergence"]
    assert divergence["value"]["compared_with_rank_0"] == [1]
    assert divergence["value"]["differ"] == [{"rank": 1, "settings": ["torch.backends.cudnn.benchmark"]}]


# --- The readers agree, and the evidence command is unchanged ------------------------------------------------------


def _evidence_cli(cwd: Path, src: Path, *args: str) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": str(src), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-B", "-m", "tensorquill", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)


def test_the_report_and_the_all_ranks_evidence_name_the_same_incidents(places):
    """A rollback on rank 1 with a non-finite update in its second attempt, and rank 0's capture stopped at step 4:
    the run chosen is also the folder's only run, so `--rank all` reads it too."""
    folder, out = places
    _write(folder / "agree.rank0.jsonl", [_row("agree", 0, s, loss="nan" if s == 3 else 2.0) for s in range(5)])
    assert sink.write_stop_notice(folder / "agree.rank0.jsonl", run_id="agree", rank=0, attempt=FIRST,
                                  reason="sink_error", step=4)
    _write(folder / "agree.rank1.jsonl", [_row("agree", 1, s) for s in range(10)]
           + [_row("agree", 1, s, SECOND, loss="nan" if s == 7 else 2.0) for s in range(5, 10)])
    _manifest_of(folder, "agree", world=2)
    report = _report(folder)
    done = _evidence_cli(out, SRC, str(folder), "--rank", "all", "-o", str(out / "all.json"))
    assert done.returncode == 0, done.stderr
    evidence = json.loads((out / "all.json").read_text(encoding="utf-8"))
    seen = sorted((g["incident"]["kind"], g["incident"].get("step"), g.get("incident_rank"))
                  for g in evidence["incident_groups"])
    assert seen and sorted((i["kind"], i["step"], i["rank"]) for i in report["incidents"]) == seen
    assert ("non_finite", 7, 1) in seen and ("non_finite", 3, 0) in seen
    assert report["scope"]["ranks_stopped"] == evidence["capture_stopped_ranks"] == [0]


def test_two_readings_of_a_folder_by_the_evidence_command_write_the_same_bytes(places):
    """The evidence command's files of a folder of two runs, of rank 0 and with `--rank all`, written twice: the same
    bytes but for the time each was written. It holds that the command's reading of a folder is settled by the
    folder; that its files are those an earlier package writes is not held here."""
    import re

    folder, out = places
    _plant(folder, "older", [0, 1], world=2)
    _plant(folder, "newer", [0, 1], world=2, attempt=SECOND)
    for name in ("first", "second"):
        for args, kind in (([], "rank0"), (["--rank", "all"], "all")):
            done = _evidence_cli(out, SRC, str(folder), *args, "-o", str(out / f"{name}.{kind}.json"))
            assert done.returncode == 0, done.stderr
    for kind in ("rank0", "all"):
        first, second = ((out / f"{name}.{kind}.json").read_bytes() for name in ("first", "second"))
        timeless = [re.sub(rb'"written_at_ms": *[0-9]+', b'"written_at_ms": 0', data) for data in (first, second)]
        assert timeless[0] == timeless[1]


# --- A change during the reading -----------------------------------------------------------------------------------


@pytest.mark.parametrize("change", ["grows", "appears", "sidecar", "stop", "settings"])
@pytest.mark.parametrize("reads", [1, 2])
def test_a_change_during_a_reading_is_read_once_more_and_named_when_it_comes_again(places, monkeypatch, change, reads):
    """The change is made inside the reading itself (the all-ranks reading is wrapped), so no clock decides when it
    lands: rank 0's file grows by one row, rank 1's file appears, rank 0's end marker or stop notice appears, or rank
    0's settings file is written (just before the settings are compared). Changed in the first reading alone, the
    second reading is clean and nothing is said; changed in both, the report names the file and says the reading was
    not one atomic read."""
    from tensorquill import compare as _compare
    from tensorquill import evidence_all_ranks as _ev_all_ranks

    folder, _ = places
    _plant(folder, "live", [0], world=2)
    real, done = _ev_all_ranks._records_read, []
    named = {"grows": "live.rank0.jsonl", "appears": "live.rank1.jsonl", "sidecar": "live.rank0.end.json",
             "stop": sink.stop_notice_path(folder / "live.rank0.jsonl").name,
             "settings": _manifest.rank_settings_path(folder / "live.rank0.jsonl", "live", 0).name}[change]
    real_compare = _compare._compare_rank_settings

    def comparing(runs, ids):
        if change == "settings" and len(done) < reads:
            done.append(1)
            (folder / named).write_text(json.dumps({"schema_version": 1, "run_id": "live", "rank": 0,
                                                    "numerical_settings": {"starts": len(done)}}), encoding="utf-8")
        return real_compare(runs, ids)

    monkeypatch.setattr(_compare, "_compare_rank_settings", comparing)

    def reading(source, chosen=None, judge_rank=None):
        read = real(source, chosen, judge_rank=judge_rank)
        if change != "settings" and len(done) < reads:
            done.append(1)
            if change == "grows":
                _write(folder / "live.rank0.jsonl", [_row("live", 0, 10 + len(done))])
            elif change == "appears":
                _write(folder / "live.rank1.jsonl", [_row("live", 1, 10 + len(done))])
            elif change == "stop":
                sink.write_stop_notice(folder / "live.rank0.jsonl", run_id="live", rank=0, attempt=FIRST,
                                       reason="sink_error", step=len(done))
            else:
                sink.write_end_marker(folder / "live.rank0.jsonl", run_id="live", rank=0, attempt=FIRST,
                                      last_step=2 + len(done))
        return read

    monkeypatch.setattr(_ev_all_ranks, "_records_read", reading)
    from tensorquill import evidence_report_runs as _runs_report

    run, runs = _runs_report._choose(folder, "live")
    report, changed = _runs_report._folder_report(folder, run, runs, generated_at_utc=AT)
    assert len(done) == reads
    if reads == 1:
        assert (changed, report["snapshot"]["concurrent_modification_detected"]) == ([], False)
    else:
        assert named in changed and report["snapshot"]["concurrent_modification_detected"] is True
        assert named in report["snapshot"]["changed_sources"]


# --- The plain loop and the integration give the same report -------------------------------------------------------


def _sections(report: dict) -> dict:
    """What the two loops must give alike: each rank's place, the attempts and evaluations with each attempt's
    identity (a start time, which differs between two processes) left out, the incidents, the rank states, the
    training loss and the keys each carried section holds."""
    return {"ranks": [(r["rank"], r["stored_place"]["step"], r["current"]) for r in report["progress"]["ranks"]],
            "states": report["scope"]["rank_states"],
            "attempts": [{k: v for k, v in a.items() if k != "attempt"} for a in report["attempts"]],
            "evaluations": [{k: v for k, v in e.items() if k != "attempt"}
                            for e in report["checkpoints_and_evaluations"]["evaluations"]],
            "incidents": [(i["kind"], i["step"], i["rank"], i.get("occurrences")) for i in report["incidents"]],
            "carried": {s: sorted(report[s]["carried"]) for s in ("learning_and_numerics", "data_and_batch",
                                                                 "performance_and_system",
                                                                 "checkpoints_and_evaluations")}}


def test_the_plain_loop_and_the_trainer_twin_give_the_same_folder_report_sections(tmp_path):
    """The integration twins' worker trains the same model in a plain PyTorch loop and under the Hugging Face Trainer,
    each writing its rank file into a folder of its own; the reports of the two folders agree on everything but each
    attempt's start time."""
    import os
    from importlib.util import find_spec

    if any(find_spec(name) is None for name in ("torch", "transformers", "accelerate")):
        pytest.skip("Trainer needs Transformers and Accelerate")
    worker = Path(__file__).with_name("_integration_training.py").resolve()
    actual, plain = tmp_path / "integration" / "twins.rank0.jsonl", tmp_path / "plain" / "twins.rank0.jsonl"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    subprocess.run([sys.executable, str(worker), "trainer", str(actual), str(plain), str(tmp_path / "save")],
                   cwd=tmp_path, env=env, check=True, timeout=300)
    found, reference = _report(actual.parent), _report(plain.parent)
    assert found["snapshot"]["source_kind"] == reference["snapshot"]["source_kind"] == "records_folder"
    names = [e["names"] for e in found["checkpoints_and_evaluations"]["evaluations"]]
    assert "eval/loss" in names[0] and "eval/loss" in names[-1] and all("trainer/loss" in n for n in names[1:-1])
    assert _sections(found) == _sections(reference)


@pytest.mark.parametrize("ranks", [[0, 1], [0]], ids=["both", "rank-1-missing"])
def test_the_group_expert_load_is_carried_only_when_every_rank_gives_it(places, ranks):
    """Router `r0` assigns 30 tokens to each of its 4 experts at every one of 60 steps, top-1, on every rank written.
    With both ranks of a world of 2: one window of steps 0..59, 2 x 60 x 30 = 3,600 a expert, 14,400 in all. With
    rank 1 missing: no counts and no ratio, rank 1 named missing; nothing is worked out from rank 0 alone."""
    folder, _ = places
    for rank in ranks:
        rows = [{**_row("moe", rank, s), "moe": {"r0": [30, 30, 30, 30]}, "moe_top_k": {"r0": 1}} for s in range(60)]
        _write(folder / f"moe.rank{rank}.jsonl", rows)
    _manifest_of(folder, "moe", world=2)
    entry = _report(folder)["learning_and_numerics"]["carried"]["expert_load"]["routers"]["r0"]
    if ranks == [0]:
        assert entry == {"router": "r0", "ranks": [0], "missing_ranks": [1], "not_computed": {"group": "rank_missing"}}
    else:
        assert (entry["ranks"], entry["counts"], entry["assignments"], entry["complete"]) == (
            [0, 1], [3600, 3600, 3600, 3600], 14400, True)
        assert entry["window"] == {"first_step": 0, "last_step": 59, "steps": 60, "steps_without_counts": 0}


def test_a_layer_one_rank_does_not_watch_is_an_optional_measurement_not_configured(places):
    """Rank 0 writes the statistics of layer `a` at 40 steps; rank 1 writes no layer. The all-ranks view reads the
    activation checks not configured (checked on rank 0, not configured on rank 1), so the report lists them among
    the optional measurements not configured, in the JSON and the Markdown, and not as degraded required checks."""
    folder, out = places
    for rank in (0, 1):
        rows = [_row("gap", rank, s) for s in range(40)]
        if rank == 0:
            rows = [{**r, "layers": {"a": {"mean": 0.1, "std": 0.1, "abs_max": 0.5, "zero_frac": 0.0}}} for r in rows]
        _write(folder / f"gap.rank{rank}.jsonl", rows)
    _manifest_of(folder, "gap", world=2)
    assert _cli(out, str(folder)).returncode == 0
    report = _written(out)
    optional = {x["check"]: x for x in report["coverage"]["optional_not_configured"]}
    for check in ("activation_drift", "dead_activations"):
        assert optional[check] == {"check": check, "source": "kind_checks", "detail": "layers (full capture)"}
        assert check not in {x["check"] for x in report["coverage"]["degraded_required_checks"]}
    markdown = (out / "gap.report.md").read_text(encoding="utf-8")
    optional_part = markdown.split("- **Optional measurements not configured:**")[1].split("\n- ")[0]
    assert "  - `activation_drift`: `layers (full capture)`" in optional_part
    assert "  - `dead_activations`: `layers (full capture)`" in optional_part


# --- Files that were not read or not judged ------------------------------------------------------------------------


def _refuse_reading(monkeypatch, name: str, why: str = "Permission denied") -> None:
    """Every open of the file called `name` fails as a file of another user's permissions fails, also for a root
    user, who reads a file of mode 000."""
    import builtins
    import io

    real = builtins.open

    def guarded(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).name == name:
            raise PermissionError(13, why, str(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)


@pytest.mark.parametrize("world", [4, None], ids=["world-size", "no-world-size"])
def test_a_file_that_cannot_be_read_when_the_folder_is_listed_is_its_rank_not_read(places, monkeypatch, world):
    """`r4.rank2.jsonl` cannot be read at all: rank 2 is `not_read` with its file named, never `nothing_stored`, is
    missing, and the run is not whole, whether the manifest gives the world size or not."""
    folder, _ = places
    _plant(folder, "r4", [0, 1, 2, 3], world=world)
    _refuse_reading(monkeypatch, "r4.rank2.jsonl")
    report = _report(folder)
    states = {s["rank"]: s for s in report["scope"]["rank_states"]}
    assert states[2]["state"] == "not_read" and "r4.rank2.jsonl" in states[2]["reason"]
    assert (report["scope"]["ranks_covered"], report["scope"]["ranks_missing"]) == ([0, 1, 3], [2])
    assert report["progress"]["run_state"]["state"] != "healthy"
    assert report["progress"]["freshness"]["current"] is False and report["progress"]["stored_place"]["step"] is None


def test_a_folder_whose_only_file_cannot_be_read_is_refused_in_words_that_say_so(places, monkeypatch):
    from tensorquill import evidence_report as _ev_report
    from tensorquill import evidence_report_runs as _runs_report

    folder, _ = places
    _plant(folder, "lone", [0], world=1)
    _refuse_reading(monkeypatch, "lone.rank0.jsonl")
    with pytest.raises(_ev_report._Refused) as refused:
        _runs_report._choose(folder, None)
    assert str(refused.value).splitlines() == [
        f"{folder} holds no records file that can be read:",
        "  lone.rank0.jsonl · could not be read (PermissionError: Permission denied)"]


def test_a_file_that_cannot_be_read_whose_run_is_not_known_stops_the_automatic_choice(places, monkeypatch):
    """`again.jsonl` names no run and cannot be read: run `r` is not the folder's sole run; `--run r` chooses it."""
    from tensorquill import evidence_report as _ev_report
    from tensorquill import evidence_report_runs as _runs_report

    folder, _ = places
    _plant(folder, "r", [0], world=1)
    _write(folder / "again.jsonl", [_row("r", 0, s, SECOND) for s in range(3, 5)])
    _refuse_reading(monkeypatch, "again.jsonl")
    with pytest.raises(_ev_report._Refused) as refused:
        _runs_report._choose(folder, None)
    lines = str(refused.value).splitlines()
    assert lines[0] == (f"{folder} holds 1 run and 1 records file that could not be read, whose run is not known;"
                        " choose one with --run RUN_ID (its whole ID):")
    assert lines[-1] == "  again.jsonl · could not be read (PermissionError: Permission denied)"
    assert _runs_report._choose(folder, "r")[0]["run_id"] == "r"
    report = _report(folder, "r")
    assert [x for x in report["source_limitations"] if x["reason"] == "not_read"] == [
        {"section": "scope", "field": "rank_states", "reason": "not_read",
         "detail": "its file again.jsonl could not be read just now (PermissionError: Permission denied), so the run"
                   " its records hold is not known and none of them is in this report"}]


def test_the_line_of_a_file_that_cannot_be_read_goes_through_the_sanitizer(places, monkeypatch):
    """A file's name with a control character, and a reason that names a private path: both are made safe."""
    from tensorquill import evidence_report as _ev_report
    from tensorquill import evidence_report_runs as _runs_report

    folder, _ = places
    _plant(folder, "r", [0], world=1)
    _write(folder / "again\x07.jsonl", [_row("r", 0, s, SECOND) for s in range(3, 5)])
    _refuse_reading(monkeypatch, "again\x07.jsonl", "denied by /Users/someone/secret")
    with pytest.raises(_ev_report._Refused) as refused:
        _runs_report._choose(folder, None)
    assert str(refused.value).splitlines()[-1] == "  again\\x07.jsonl · could not be read (<redacted:private_path>)"


@pytest.mark.parametrize("other", ["a.rank0.jsonl", "s.rank0.jsonl"], ids=["sorts-first", "sorts-after"])
def test_a_collision_by_a_file_s_name_does_not_depend_on_the_order_of_names(places, other):
    """A file named for run `a` or `s`, rank 0, holds run `r`'s rank 1 steps 3..5: rank 1 has two files and is held
    out, whichever name sorts first, and the sentence says two files, not two processes."""
    folder, _ = places
    _plant(folder, "r", [0, 1], world=2, steps=6)
    _write(folder / other, [_row("r", 1, s, loss="nan" if s == 4 else 2.0) for s in range(3, 6)])
    report = _report(folder, "r")
    states = {s["rank"]: s for s in report["scope"]["rank_states"]}
    assert states[1]["state"] == "rank_collision"
    assert states[1]["reason"].startswith(f"rank 1's records are in two files (r.rank1.jsonl, {other}): ")
    assert "two processes" not in states[1]["reason"]
    assert (report["scope"]["ranks_covered"], report["scope"]["ranks_missing"]) == ([0], [1])
    assert [i for i in report["incidents"] if i["rank"] == 1] == []


def test_a_rank_held_out_leaves_the_run_s_place_and_unjudged_steps_unsaid(places):
    """Rank 0 stands at step 5; rank 1 was written by two processes (`g.rank1.jsonl`, `g.rank1.4242.jsonl`), both to
    step 99, and is not judged: not current, no unjudged-step count, no place of the run; what the judged rank
    reaches is said as the judged ranks'; rank 1's records are said to reach step 99."""
    folder, out = places
    _write(folder / "g.rank0.jsonl", [_row("g", 0, s) for s in range(6)])
    for name in ("g.rank1.jsonl", "g.rank1.4242.jsonl"):
        _write(folder / name, [_row("g", 1, s) for s in range(100)])
    _manifest_of(folder, "g", world=2)
    report = _report(folder)
    progress = report["progress"]
    assert progress["freshness"] == {
        "stated": True, "current": False, "judged_to_step": 5, "records_to_step": None, "unjudged_steps": None,
        "why": "The records of rank 1 of the run, held out as rank_collision, were not judged, so how many of the"
               " run's steps are unjudged is not known; the judged ranks' records reach step 5."}
    assert progress["stored_place"] == progress["judged_place"] == {"attempt": None, "step": None}
    assert {x["field"]: x["reason"] for x in report["source_limitations"]}["stored_place.attempt"] == "ranks_not_judged"
    assert [(r["rank"], r["stored_place"]["step"], r["why"]) for r in progress["ranks"]] == [
        (0, 5, None), (1, None, "The rank's records were not judged (rank_collision); they reach step 99.")]
    markdown = _md_of(report)
    assert "Current (" not in markdown and "unjudged steps `0`" not in markdown
    assert ("· judged through step `5` · the records of rank `[1]` were not judged, so how far the run's records reach"
            " is not counted · unjudged steps none counted") in markdown


def test_when_every_rank_is_held_out_the_report_says_no_rank_was_judged(places):
    folder, _ = places
    for name in ("g.rank0.jsonl", "g.rank0.4242.jsonl"):
        _write(folder / name, [_row("g", 0, s) for s in range(4)])
    _manifest_of(folder, "g", world=1)
    fresh = _report(folder)["progress"]["freshness"]
    assert (fresh["current"], fresh["judged_to_step"], fresh["unjudged_steps"]) == (False, None, None)
    assert fresh["why"] == "No rank of the run was judged: the records of rank 0 of the run, held out as rank_collision, were not judged."


def test_every_rank_below_the_world_size_is_named_when_every_rank_with_a_file_collides(places):
    folder, _ = places
    for rank in (0, 1):
        for name in (f"w.rank{rank}.jsonl", f"w.rank{rank}.4242.jsonl"):
            _write(folder / name, [_row("w", rank, s) for s in range(3)])
    _manifest_of(folder, "w", world=4)
    scope = _report(folder)["scope"]
    assert (scope["ranks_covered"], scope["ranks_missing"]) == ([], [0, 1, 2, 3])
    assert [(s["rank"], s["state"]) for s in scope["rank_states"]] == [
        (0, "rank_collision"), (1, "rank_collision"), (2, "nothing_stored"), (3, "nothing_stored")]
    assert scope["rank_states"][3]["reason"] == "the run manifest says world size 4, and no file holds a record of this rank"


def test_rank_with_a_folder_reads_every_file_of_the_rank_as_the_folder_report_does(places):
    """`j.rank0.jsonl` holds the first attempt, steps 0..5; `again.jsonl`, the resumed job's own file, the second,
    steps 6..8, with a non-finite loss at 7: `--rank 0` gives rank 0 the folder report's place, attempts and
    incidents, and names both files."""
    folder, out = places
    _write(folder / "j.rank0.jsonl", [_row("j", 0, s) for s in range(6)])
    _write(folder / "again.jsonl", [_row("j", 0, s, SECOND, loss="nan" if s == 7 else 2.0) for s in range(6, 9)])
    _manifest_of(folder, "j", world=1)
    whole = _report(folder)
    done = _cli(out, str(folder), "--rank", "0")
    assert done.returncode == 0, done.stderr
    one = _written(out)
    assert one["progress"]["stored_place"] == whole["progress"]["stored_place"] == {"attempt": SECOND, "step": 8}
    assert ([(a["attempt"], a["first_step"], a["last_step"]) for a in one["attempts"]]
            == [(a["attempt"], a["first_step"], a["last_step"]) for a in whole["attempts"]]
            == [(FIRST, 0, 5), (SECOND, 6, 8)])
    assert ([(i["kind"], i["step"], i.get("attempt")) for i in one["incidents"]]
            == [(i["kind"], i["step"], i.get("attempt")) for i in whole["incidents"]])
    assert ("non_finite", 7, SECOND) in [(i["kind"], i["step"], i.get("attempt")) for i in one["incidents"]]
    assert one["scope"]["rank_files"] == ["j.rank0.jsonl", "again.jsonl"]
    markdown = next(out.glob("*.report.md")).read_text(encoding="utf-8")
    assert "- **Records files of the rank:** `j.rank0.jsonl`, `again.jsonl`" in markdown


def test_occurrences_count_the_rows_of_the_incident_s_own_rank(places):
    """Four ranks share one attempt; rank 2 alone has a non-finite loss at step 6, written once: 1, not 4."""
    folder, _ = places
    for rank in range(4):
        _write(folder / f"o.rank{rank}.jsonl",
               [_row("o", rank, s, loss="nan" if (rank, s) == (2, 6) else 2.0) for s in range(10)])
    _manifest_of(folder, "o", world=4)
    found = [(i["kind"], i["rank"], i["step"], i.get("occurrences")) for i in _report(folder)["incidents"]
             if i["kind"] == "non_finite"]
    assert found == [("non_finite", 2, 6, 1)]


def test_the_report_of_saved_all_ranks_evidence_gives_the_rank_states_of_the_folder_s_report(places):
    """A rank two processes wrote, a missing rank and a current one: the report of the folder and the report of the
    evidence `--rank all` saved of the same folder give the same states and reasons."""
    folder, out = places
    _plant(folder, "s", [0, 1], world=3)
    _write(folder / "s.rank0.4242.jsonl", [_row("s", 0, x) for x in range(3)])
    done = _evidence_cli(out, SRC, str(folder), "--rank", "all", "-o", str(out / "s.evidence.json"))
    assert done.returncode == 0, done.stderr
    saved = _cli(out, str(out / "s.evidence.json"), "-o", str(out / "saved"))
    assert saved.returncode == 0, saved.stderr
    from_saved = json.loads((out / "saved.report.json").read_text(encoding="utf-8"))["scope"]["rank_states"]
    assert from_saved == _report(folder)["scope"]["rank_states"]
    assert [(s["rank"], s["state"]) for s in from_saved] == [(0, "rank_collision"), (1, "current"), (2, "nothing_stored")]


def _md_of(report: dict) -> str:
    from tensorquill import evidence_report as _ev_report

    return _ev_report._markdown(report)


def test_the_manifest_is_read_inside_the_reading(places):
    """The manifest is renamed after the run was chosen and before its report is made: the report gives the name
    the manifest holds when it is read, between the stamps."""
    from tensorquill import evidence_report_runs as _runs_report

    folder, _ = places
    _plant(folder, "m", [0], world=1, name="before")
    run, runs = _runs_report._choose(folder, None)
    _manifest_of(folder, "m", world=1, name="after")
    report, changed = _runs_report._folder_report(folder, run, runs, generated_at_utc=AT)
    assert (report["scope"]["name"], changed) == ("after", [])


def test_a_stopped_rank_s_detail_and_the_trends_the_ranks_hold_are_given(places):
    """Rank 1's capture stopped after step 5 (its stop notice): the report gives the stop's detail, as the report of
    rank 1's file does; the gradient trend the reading holds by rank is carried, and the probe it does not give is
    named a limitation."""
    folder, _ = places
    _plant(folder, "st", [0, 1], world=2, steps=6)
    assert sink.write_stop_notice(folder / "st.rank1.jsonl", run_id="st", rank=1, attempt=FIRST, reason="sink_error",
                                  step=5)
    report = _report(folder)
    [stop] = report["progress"]["capture_stopped"]
    assert (stop["rank"], stop["step"]) == (1, 5)
    assert stop["detail"] == ("capture stopped while training went on (sink_error, after step 5): st.rank1.jsonl holds"
                              " the steps before the stop, and the run is not known to have finished")
    numerics = report["learning_and_numerics"]
    assert "gradient_trend_by_rank" in numerics["carried"] and "gradient_trend" not in numerics["not_in_judged_evidence"]
    limits = {x["field"]: x["reason"] for x in report["source_limitations"]}
    assert limits["last_probe"] == limits["last_probe_rolled_back"] == "not_given_for_a_folder"
