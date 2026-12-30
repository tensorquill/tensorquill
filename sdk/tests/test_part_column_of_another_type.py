"""A stored part with a column of another type than the SDK writes, which only a sender other than the SDK's can send: `layers` as
text, a struct, a number or a map of numbers, `moe_stats` as text, `probe_json` as a number, or a column of its own whose time zone is
not known here or whose time is past the year 9999. The readers refuse the part in one sentence that names it and the column, as they
refuse a record whose identity is not valid; until Dec 22, 2026 the command line ended in a traceback ("not enough values to unpack")
that named neither.

A part file that cannot be read as Parquet at all (a text file under a part's name, a part cut short, one of no bytes, one
whose last 8 bytes were changed) is refused the same way, in one sentence that names the part: until Dec 26, 2026 the
command line ended in pyarrow's traceback (`ArrowInvalid`), `load_records` and `build_evidence` raised it, and the MCP tools
answered with pyarrow's words. The server creates a part whole, so such a part is damage, not a part still being written."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from _store_server import Server, cli, needs_server, put, stored, until
from tensorquill import evidence, mcp_server
from tensorquill.identity import MalformedRecordError

pa = pytest.importorskip("pyarrow")

COLUMNS = {
    "layers as text": ("layers", lambda count: pa.array(["x"] * count)),
    "layers as a struct": ("layers", lambda count: pa.array([{"a": 1}] * count)),
    "layers as a number": ("layers", lambda count: pa.array([7] * count)),
    "layers as a map of numbers": ("layers", lambda count: pa.array([[("a", 1)]] * count, pa.map_(pa.string(), pa.int64()))),
    "moe_stats as text": ("moe_stats", lambda count: pa.array(["x"] * count)),
    "scalars as text": ("scalars", lambda count: pa.array(["x"] * count)),
    "probe_maps as text": ("probe_maps", lambda count: pa.array(["x"] * count)),
    "probe_json as a number": ("probe_json", lambda count: pa.array([7] * count)),
    "probe_json as a struct": ("probe_json", lambda count: pa.array([{"module": "m"}] * count)),
    "probe_json as a boolean": ("probe_json", lambda count: pa.array([True] * count)),
    "a time zone not known": ("when", lambda count: pa.array([0] * count, pa.timestamp("us", tz="Mars/Olympus"))),
    "milliseconds sent as seconds": ("when", lambda count: pa.array([1_766_000_000_000] * count, pa.timestamp("s"))),
}


def retyped(batch, name, make):
    at = batch.schema.get_field_index(name)
    return batch.set_column(at, name, make(batch.num_rows)) if at >= 0 else batch.append_column(name, make(batch.num_rows))


def rows_of_a_part(steps=range(3), run="r"):
    from tensorquill import flight

    rows = [flight.record_to_row({"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": step, "grad_norm": 1.0,
                                  "probe": {"module": "m"}}) for step in steps]
    return pa.Table.from_pylist(rows, schema=flight.flight_schema())


@pytest.mark.parametrize("case", COLUMNS)
def test_a_part_with_a_column_of_another_type_is_refused_by_its_name_and_the_column(tmp_path, case):
    import pyarrow.parquet as pq

    name, make = COLUMNS[case]
    part = tmp_path / "part-00000000-00000002.parquet"
    pq.write_table(retyped(rows_of_a_part(), name, make), part)
    with pytest.raises(MalformedRecordError) as refused:
        evidence._read_part(part)
    said = str(refused.value)
    assert said.startswith(f"{name} is ") and str(part) in said, said


def test_a_part_without_an_identity_column_blames_no_other_column(tmp_path):
    import pyarrow.parquet as pq

    part = tmp_path / "part-00000000-00000002.parquet"
    pq.write_table(rows_of_a_part().drop_columns(["step"]), part)
    with pytest.raises(KeyError, match="step"):
        evidence._read_part(part)


@needs_server
@pytest.mark.parametrize("case", ["layers as text", "layers as a struct", "probe_json as a number"])
def test_the_command_line_names_the_part_and_the_column(tmp_path, case):
    name, make = COLUMNS[case]
    store = tmp_path / "store"
    with Server(store, tmp_path / "state") as server:
        put(server.endpoint, "r", 0, [1, 2, 3])
        put(server.endpoint, "r", 0, [4, 5], change=lambda batch: retyped(batch, name, make))
        assert until(lambda: len(stored(store, "r")) == 5), stored(store, "r")
    code, _, said = cli(store, "r", tmp_path / "out.json")
    assert "Traceback" not in said, f"the command line ends with exit {code}: {said.strip().splitlines()[-1]}"
    assert code == 2 and f"error: {name} is " in said and "part-00000004-00000005.parquet" in said, said


DAMAGE = {
    "a text file under a part's name": lambda whole: b"not a part\n",
    "a part cut to half its bytes": lambda whole: whole[: len(whole) // 2],
    "a part of zero bytes": lambda whole: b"",
    "a part whose last 8 bytes were changed": lambda whole: whole[:-8] + bytes(byte ^ 0x5A for byte in whole[-8:]),
}


def refusal(part):
    return f"part is not readable Parquet at {part}: it is damaged, cut short or another file under a part's name, so no row of it is read"


def write_part(folder, steps, run="r"):
    import pyarrow.parquet as pq

    folder.mkdir(parents=True, exist_ok=True)
    part = folder / f"part-{steps[0]:08d}-{steps[-1]:08d}.parquet"
    pq.write_table(rows_of_a_part(steps, run), part)
    return part


def damaged(part, case):
    part.write_bytes(DAMAGE[case](part.read_bytes()))
    return part


def damaged_store(tmp_path, case):
    """A store with run `r`, whose rank 0 holds a whole part of steps 0 to 2 and a part of steps 3 to 5 damaged as `case`
    says, and run `r2`, whole; and a folder of parts that holds the same two parts."""
    attempt = tmp_path / "store" / "runs" / "r" / "rank=0" / "attempt=1"
    write_part(attempt, range(3))
    bad = damaged(write_part(attempt, range(3, 6)), case)
    write_part(tmp_path / "store" / "runs" / "r2" / "rank=0" / "attempt=1", range(6), run="r2")
    write_part(tmp_path / "parts", range(3))
    damaged(write_part(tmp_path / "parts", range(3, 6)), case)
    return attempt.parent.parent, bad


@pytest.mark.parametrize("case", DAMAGE)
def test_a_part_that_is_not_readable_parquet_is_refused_by_its_name_by_every_library_reader(tmp_path, case):
    folder, bad = damaged_store(tmp_path, case)
    reads = {
        "_read_part": lambda: evidence._read_part(bad),
        "load_records of the part": lambda: evidence.load_records(bad),
        "load_records of the run": lambda: evidence.load_records(folder, rank=0),
        "load_records of a folder of parts": lambda: evidence.load_records(tmp_path / "parts"),
        "build_evidence of the run": lambda: evidence.build_evidence(folder, rank=0),
        "build_evidence of the rank's folder": lambda: evidence.build_evidence(folder / "rank=0"),
    }
    for name, read in reads.items():
        with pytest.raises(MalformedRecordError) as refused:
            read()
        assert not isinstance(refused.value, pa.ArrowException), name
        where = tmp_path / "parts" / bad.name if "folder of parts" in name else bad
        assert str(refused.value) == refusal(where), (name, str(refused.value))


INPUTS = {
    "a store's run folder with --rank 0": lambda folder, bad, out: [str(folder), "--rank", "0", "-o", str(out)],
    "a store's run folder": lambda folder, bad, out: [str(folder), "-o", str(out)],
    "a rank's folder": lambda folder, bad, out: [str(folder / "rank=0"), "-o", str(out)],
    "a folder of parts": lambda folder, bad, out: [str(folder.parents[2] / "parts"), "-o", str(out)],
    "a folder of parts with --rank 0": lambda folder, bad, out: [str(folder.parents[2] / "parts"), "--rank", "0", "-o", str(out)],
    "the part itself": lambda folder, bad, out: [str(bad), "-o", str(out)],
}
COMPARISONS = {
    "a comparison of two runs": lambda folder, bad, out: ["compare", "r", "r2", "--source", str(folder.parents[1]), "-o", str(out)],
    "a comparison of rank 0 of two runs": lambda folder, bad, out: ["compare", "r", "r2", "--source", str(folder.parents[1]),
                                                                   "--rank", "0", "-o", str(out)],
}


@pytest.mark.parametrize("case, given", [*((case, "a store's run folder with --rank 0") for case in DAMAGE),
                                         *(("a text file under a part's name", given) for given in INPUTS
                                           if given != "a store's run folder with --rank 0")])
def test_the_command_line_refuses_a_part_that_is_not_readable_parquet_in_one_line(tmp_path, case, given):
    folder, bad = damaged_store(tmp_path, case)
    out = tmp_path / "out.json"
    done = subprocess.run([sys.executable, "-m", "tensorquill", *INPUTS[given](folder, bad, out)], capture_output=True, text=True,
                          timeout=120, cwd=tmp_path)
    where = tmp_path / "parts" / bad.name if "folder of parts" in given else bad
    assert "Traceback" not in done.stderr, done.stderr.strip().splitlines()[-1]
    assert (done.returncode, done.stderr) == (2, f"tensorquill: error: {refusal(where)}\n"), (done.returncode, done.stderr)
    assert not out.exists()


@pytest.mark.parametrize("given", COMPARISONS)
def test_a_comparison_goes_on_past_a_part_that_is_not_readable_parquet_and_says_so_in_the_packages_words(tmp_path, given):
    """`compare` leaves a rank whose parts it cannot read as not judged and compares what is left, as it did: status 0,
    the comparison written, and that rank's reason holds the refusal's words where it held pyarrow's."""
    folder, bad = damaged_store(tmp_path, "a text file under a part's name")
    out = tmp_path / "out.json"
    done = subprocess.run([sys.executable, "-m", "tensorquill", *COMPARISONS[given](folder, bad, out)], capture_output=True,
                          text=True, timeout=120, cwd=tmp_path)
    assert "Traceback" not in done.stderr, done.stderr.strip().splitlines()[-1]
    assert (done.returncode, done.stderr) == (0, ""), (done.returncode, done.stderr)
    said = f"its parts could not be read here ({refusal(bad)})"
    written = json.loads(out.read_text(encoding="utf-8"))
    [read] = [r["read_from"] for r in written["runs"] if r["run_id"] == "r"]
    assert said in done.stdout and said in read["unknown_why"]["0"]
    assert (read["unknown_ranks"], read["judged_ranks"]) == ([0], [])
    assert [r["read_from"].get("unknown_ranks", []) for r in written["runs"] if r["run_id"] == "r2"] == [[]]
    assert not [word for word in ("ArrowInvalid", "pyarrow", "magic bytes") if word in done.stdout + out.read_text(encoding="utf-8")]


def test_a_watch_that_meets_such_a_part_after_its_first_write_says_nothing_from_it_on_is_judged(tmp_path):
    """As for a part that holds a record it cannot read: the evidence of the parts before it, whose `not_checked` holds a
    `records` entry with the refusal's words, the run degraded, then the same refusal a single look gives."""
    attempt = tmp_path / "runs" / "r" / "rank=0" / "attempt=1"
    write_part(attempt, range(3))
    seen = []

    def grow(found, written):
        seen.append(json.loads(Path(written).read_text()))
        if len(seen) == 1:
            damaged(write_part(attempt, range(3, 6)), "a part cut to half its bytes")
            write_part(attempt, range(6, 9))

    with pytest.raises(MalformedRecordError) as raised:
        evidence.watch(attempt.parent, tmp_path / "out.json", interval=0.0, polls=4, on_update=grow, server_reports=False)
    bad = attempt / "part-00000003-00000005.parquet"
    assert str(raised.value) == refusal(bad)
    with pytest.raises(MalformedRecordError) as single:
        evidence.build_evidence(attempt.parent)
    assert str(single.value) == str(raised.value)
    assert len(seen) == 2 and "not_checked" not in seen[0]
    assert json.loads((tmp_path / "out.json").read_text()) == seen[1]
    (entry,) = [item for item in seen[1]["not_checked"] if item["check"] == "records"]
    assert entry["reason"] == f"{refusal(bad)}; nothing from that record on is judged"
    assert seen[1]["run_state"]["state"] == "degraded"
    assert seen[1]["kind_checks"]["repeated_steps"]["records"] == 3


@pytest.mark.parametrize("tool, arguments", [("get_series", {"name": "grad_norm"}), ("get_step_context", {"step": 1})])
def test_the_mcp_tools_that_read_parts_answer_such_a_part_with_the_refusal(tmp_path, tool, arguments):
    folder, _ = damaged_store(tmp_path, "a part of zero bytes")
    reply = mcp_server.call_tool(mcp_server.Source(folder), 1, {"name": tool, "arguments": arguments})["result"]
    text = reply["content"][0]["text"]
    assert reply["isError"] and text.startswith("part is not readable Parquet at "), text
    assert "inside the server" not in text and "Arrow" not in text, text


@pytest.mark.parametrize("populated", [False, True], ids=["empty", "with-parquet"])
def test_a_directory_named_as_a_part_is_refused_without_reading_a_dataset(tmp_path, populated, monkeypatch):
    import os
    from tensorquill import runs

    folder = tmp_path / "store" / "runs" / "r"
    attempt = folder / "rank=0" / "attempt=1"
    write_part(attempt, range(3))
    bad = attempt / "part-00000003-00000005.parquet"
    bad.mkdir()
    if populated:
        write_part(bad, range(3, 6))
    out = tmp_path / "out.json"
    for source in ([str(folder), "--rank", "0"], [str(bad)]):
        done = subprocess.run([sys.executable, "-m", "tensorquill", *source, "-o", str(out)],
                              capture_output=True, text=True, timeout=120, cwd=tmp_path)
        assert (done.returncode, done.stderr) == (2, f"tensorquill: error: {refusal(bad)}\n")
        assert not out.exists()
    latest = tmp_path / "latest"
    latest.symlink_to(attempt, target_is_directory=True)
    shortcut = tmp_path / "shortcut"
    shortcut.symlink_to(bad, target_is_directory=True)
    scan = os.scandir
    terminal = bad.resolve()

    def outside(path):
        if isinstance(path, (str, Path)):
            assert Path(path).resolve() != terminal
        return scan(path)

    monkeypatch.setattr(os, "scandir", outside)
    for source in (bad, latest / bad.name, shortcut):
        for read in (evidence.load_records, evidence.build_evidence, runs.list_runs):
            with pytest.raises(MalformedRecordError) as refused:
                read(source)
            assert str(refused.value) == refusal(source)
    assert runs.records_folder_runs(attempt) is None
    for read in (lambda: evidence.load_records(folder, rank=0),
                 lambda: evidence.build_evidence(folder, rank=0),
                 lambda: evidence.watch(attempt.parent, out, polls=1)):
        with pytest.raises(MalformedRecordError) as refused:
            read()
        assert str(refused.value) == refusal(bad)
    assert not out.exists()


def test_a_directory_in_place_of_a_part_ends_grace_for_an_unmarked_report(tmp_path):
    from tensorquill import judge

    rank = tmp_path / "runs" / "r" / "rank=0"
    attempt = rank / "attempt=1"
    write_part(attempt, range(3))
    report = rank / "incidents.json"
    report.write_text(json.dumps(judge.report_from_evidence(
        evidence.build_evidence(rank), attempt=1, last_step=2, steps=3)))
    bad = attempt / "part-00000003-00000005.parquet"
    seen = []

    def grow(found, written):
        seen.append(found)
        if len(seen) == 1:
            report.unlink()
            write_part(bad, range(3, 6))

    with pytest.raises(MalformedRecordError) as refused:
        evidence.watch(rank, tmp_path / "out.json", interval=0, polls=2, report_grace=3600, on_update=grow)
    assert str(refused.value) == refusal(bad)
    assert seen[0]["detection"]["state"] == "current"
    assert seen[-1]["run_state"]["state"] == "degraded"
    assert any(item["check"] == "records" for item in seen[-1]["not_checked"])
