"""`tensorquill report` and `python -m tensorquill report`: a saved evidence document becomes a sealed JSON report and
its Markdown account, published without writing over a source or into a server's store. Every case runs the command
in a child process, outside any running server; the store of the matrix is a layout planted on disk with the server's
own names, and one case makes a real store with the real server and a real sender (it needs the server program and
pyarrow).

Simulated, never run for real: a full disk (`os.fsync` raising ENOSPC in the child, after the scratch file holds the
bytes), an interruption between the two replacements (`os.replace` raising KeyboardInterrupt at its second call, as
Python raises it on Ctrl-C), another writer replacing a file after it was published, and a file that changes while it
is read (`Path.read_bytes` appending a byte). Run on macOS alone: case of names, links and replacing a file another
process holds open behave otherwise on Linux and Windows, as the module's docstring says."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill
from _report_names import names, tied
from _store_server import needs_server
from tensorquill import evidence_report as rep
from tensorquill.manifest import sanitize_text

SRC = str(Path(tensorquill.__file__).resolve().parents[1])
ENTRY_NAMES = ("console", "module")
ENTRY = {
    "console": [sys.executable, "-c", "import sys; from tensorquill.evidence import main; sys.argv[0] = 'tensorquill';"
                " main()"],
    "module": [sys.executable, "-m", "tensorquill"],
}


def run(args, cwd, entry="module", prelude=None):
    """The command in a child process. `prelude` is Python run in the child before the command, to simulate a fault
    (a full disk, an interruption, a file that changes while it is read)."""
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    if prelude is None:
        command = [*ENTRY[entry], "report", *map(str, args)]
    else:
        command = [sys.executable, "-c", prelude + "\nimport sys\nfrom tensorquill.evidence import main\n"
                   "sys.argv = ['tensorquill', 'report', *sys.argv[1:]]\nmain()", *map(str, args)]
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


def evidence(**extra):
    """Rank 0's evidence of a run of two ranks, in the shape `build_evidence` writes."""
    doc = {
        "schema_version": 1, "run_id": "run-7", "rank": 0,
        "run": {"project": "proj", "name": "nightly", "run_id": "run-7"},
        "incidents": [{"kind": "grad_spike", "class": "observation", "step": 40, "rank": 0, "attempt": 1,
                       "sentence": "grad norm 24.3 at step 40"}],
        "kind_checks": {"grad_spike": {"value": "checked", "records": 80, "records_needed": 1,
                                       "enough_history": True}},
        "run_state": {"state": "unhealthy", "reasons": []},
        "run_end": {"state": "closed"},
        "watchdog": {"world_size": 2},
    }
    doc.update(extra)
    return doc


@pytest.fixture
def tree(tmp_path):
    """A source folder with the saved evidence and its manifest, an empty output folder, and a planted store:
    `store.json` at the root, a run folder with `run.json` and `watchdog.json`, rank 0's `incidents.json` and
    `attempts.json`, an attempt folder with a part and a ledger entry."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    (src / "run-7.evidence.json").write_text(json.dumps(evidence()), encoding="utf-8")
    (src / "run-7.run.json").write_text(json.dumps({"run_id": "run-7", "world_size": 2}), encoding="utf-8")
    store = tmp_path / "store"
    attempt = store / "runs" / "run-7" / "rank=0" / "attempt=1"
    (attempt / "ledger").mkdir(parents=True)
    (store / "store.json").write_text('{"store_id":"s1"}')
    (store / "last-start.json").write_text('{"start_id":"a1"}')
    (store / "ingest.lock").write_text("")
    (store / "runs" / "run-7" / "run.json").write_text("{}")
    (store / "runs" / "run-7" / "watchdog.json").write_text("{}")
    (store / "runs" / "run-7" / "rank=0" / "incidents.json").write_text("{}")
    (store / "runs" / "run-7" / "rank=0" / "attempts.json").write_text("{}")
    (attempt / "part-00001.parquet").write_bytes(b"PAR1")
    (attempt / "ledger" / "00000000000000000001.json").write_text("{}")
    return tmp_path


def snapshot(root):
    """Every path under `root` (links as links) with the bytes of each regular file."""
    found = {}
    for folder, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(folder) / name
            rel = str(path.relative_to(root))
            if path.is_symlink():
                found[rel] = ("link", os.readlink(path))
            elif path.is_file():
                found[rel] = path.read_bytes()
            else:
                found[rel] = "dir"
    return found


def independent_check(json_bytes, md_bytes=None):
    """The decision's verification, written here from its words: drop snapshot_id and snapshot_sha256, dump with
    sorted keys, compact separators, UTF-8 and no NaN, hash; the ID is tqrep-<compact time>-<12 hex>; the
    Markdown's header carries both values."""
    report = json.loads(json_bytes)
    snap = report["snapshot"]
    claimed_id, claimed_sha = snap["snapshot_id"], snap["snapshot_sha256"]
    stripped = {**report, "snapshot": {k: v for k, v in snap.items() if k not in ("snapshot_id", "snapshot_sha256")}}
    digest = hashlib.sha256(json.dumps(stripped, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                       allow_nan=False).encode("utf-8")).hexdigest()
    compact = snap["generated_at_utc"].replace("-", "").replace(":", "")
    ok = digest == claimed_sha and claimed_id == f"tqrep-{compact}-{digest[:12]}"
    if md_bytes is not None:
        header = md_bytes.decode("utf-8").split("\n")[2]
        ok = ok and f"`{claimed_id}`" in header and f"`{claimed_sha}`" in header
    return ok


# Successful writes


@pytest.mark.parametrize("entry", ["console", "module"])
def test_both_files_are_written_in_the_working_folder_by_default_and_verify(tree, entry):
    sources = snapshot(tree / "src")
    done = run([tree / "src" / "run-7.evidence.json"], tree / "out", entry)
    assert done.returncode == 0, done.stderr
    assert sorted(os.listdir(tree / "out")) == ["run-7.rank0.report.json", "run-7.rank0.report.md"]
    pair = [(tree / "out" / f"run-7.rank0.report.{s}").read_bytes() for s in ("json", "md")]
    assert independent_check(*pair)
    assert rep._check_published(*pair) == []
    assert snapshot(tree / "src") == sources


@pytest.mark.parametrize("fmt", ["json", "md"])
def test_one_format_writes_that_file_alone(tree, fmt):
    done = run([tree / "src" / "run-7.evidence.json", "--format", fmt], tree / "out")
    assert done.returncode == 0, done.stderr
    assert os.listdir(tree / "out") == [f"run-7.rank0.report.{fmt}"]


@pytest.mark.parametrize("given, names", [
    ("reports/x", ["x.report.json", "x.report.md"]),
    ("reports/y.report.json", ["y.report.json", "y.report.md"]),
    ("reports/z.report.md", ["z.report.json", "z.report.md"]),
    ("reports", ["run-7.rank0.report.json", "run-7.rank0.report.md"]),
])
def test_an_explicit_destination_names_a_prefix_a_file_or_a_folder(tree, given, names):
    (tree / "out" / "reports").mkdir()
    done = run([tree / "src" / "run-7.evidence.json", "-o", given], tree / "out")
    assert done.returncode == 0, done.stderr
    assert sorted(os.listdir(tree / "out" / "reports")) == names


@pytest.mark.parametrize("member", ["json", "md"])
def test_one_existing_member_is_refused_without_overwrite_and_both_are_replaced_with_it(tree, member):
    (tree / "out" / f"run-7.rank0.report.{member}").write_bytes(b"old")
    before = snapshot(tree)
    refused = run([tree / "src" / "run-7.evidence.json"], tree / "out")
    assert refused.returncode == 2
    assert "--overwrite" in refused.stderr
    assert snapshot(tree) == before
    done = run([tree / "src" / "run-7.evidence.json", "--overwrite"], tree / "out")
    assert done.returncode == 0, done.stderr
    assert independent_check(*[(tree / "out" / f"run-7.rank0.report.{s}").read_bytes() for s in ("json", "md")])


EVERY_RANK = {"incident_groups": [], "rank_count": 2, "judged_ranks": [0, 1]}


@pytest.mark.parametrize("doc, stem", [
    ({}, "run-7.rank0"), ({"rank": 2, "watchdog": {"world_size": 4}}, "run-7.rank2"),
    ({"run_id": "run-u", "run": {"run_id": "run-u"}, "watchdog": {}}, "run-u.rank0"),
    ({"run_id": "run-1", "run": {"run_id": "run-1"}, "watchdog": {"world_size": 1}}, "run-1"),
    (EVERY_RANK, "run-7"), ({"rank": None}, "run-7")],
    ids=["two_ranks", "four_ranks", "size_unknown", "one_rank", "every_rank", "rank_unnamed"])
@pytest.mark.parametrize("where", ["default", "folder", "prefix", "one_file"])
def test_a_saved_evidence_report_carries_the_rank_in_its_name_where_it_says_it_covers_that_rank_alone(
        tree, doc, stem, where):
    """The name follows the report's own sentence, never the input's name (`e.evidence.json` names no rank). A
    run of one rank and the evidence of every rank are reported as the run, and so is a rank the evidence does not
    name, whose sentence says "rank unnamed". `-o` names the files as given; a folder takes the default name."""
    (tree / "src" / "e.evidence.json").write_text(json.dumps(evidence(**doc)), encoding="utf-8")
    out = tree / "out" / "reports"
    out.mkdir()
    given = {"default": [], "folder": ["-o", "reports"], "prefix": ["-o", "reports/x"],
             "one_file": ["-o", "reports/y.report.json"]}[where]
    done = run([tree / "src" / "e.evidence.json", *given], tree / "out")
    assert done.returncode == 0, done.stderr
    place = tree / "out" if where == "default" else out
    expected = {"prefix": "x", "one_file": "y"}.get(where, stem)
    assert names(place) == [f"{expected}.report.json", f"{expected}.report.md"]
    assert [Path(line).name for line in done.stdout.splitlines()] == names(place)
    if where in ("default", "folder"):
        tied(place)


def test_saved_evidence_of_two_ranks_and_of_every_rank_is_reported_side_by_side(tree):
    for name, doc in (("r0", {}), ("r1", {"rank": 1}), ("all", EVERY_RANK)):
        (tree / "src" / f"{name}.evidence.json").write_text(json.dumps(evidence(**doc)), encoding="utf-8")
        done = run([tree / "src" / f"{name}.evidence.json"], tree / "out")
        assert done.returncode == 0, done.stderr
    assert tied(tree / "out") == sorted(f"run-7{rank}.report.{kind}" for rank in ("", ".rank0", ".rank1")
                                        for kind in ("json", "md"))
    before = snapshot(tree / "out")
    again = run([tree / "src" / "r1.evidence.json"], tree / "out")
    assert again.returncode == 2 and "--overwrite" in again.stderr, again.stderr
    assert snapshot(tree / "out") == before


# The protected-path matrix: each refusal exits 2 and leaves every byte and listing as it was


@pytest.mark.parametrize("rel", ["", "runs", "runs/run-7", "runs/run-7/rank=0", "runs/run-7/rank=0/attempt=1",
                                 "runs/run-7/rank=0/attempt=1/ledger"])
@pytest.mark.parametrize("entry", ["console", "module"])
def test_a_store_as_the_working_folder_is_refused(tree, rel, entry):
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json"], tree / "store" / rel, entry)
    assert done.returncode == 2, done.stderr
    assert "server store" in done.stderr
    assert snapshot(tree) == before


def _link(tree, name, target):
    try:
        os.symlink(target, tree / "out" / name)
    except OSError as error:
        pytest.skip(f"this system does not let this user make a symbolic link ({error})")


CASES = {
    "explicit_inside_store": (lambda t: None, ["-o", "{t}/store/runs/run-7/x"]),
    "explicit_folder_store_root": (lambda t: None, ["-o", "{t}/store"]),
    "traversal_into_store": (lambda t: None, ["-o", "{t}/out/../store/runs/run-7/rank=0/x"]),
    "symlinked_folder_into_store": (lambda t: _link(t, "s", t / "store" / "runs" / "run-7"), ["-o", "{t}/out/s/x"]),
    "symlinked_member_into_store": (
        lambda t: _link(t, "x.report.json", t / "store" / "runs" / "run-7" / "rank=0" / "incidents.json"),
        ["-o", "{t}/out/x", "--overwrite"]),
    "input_itself": (lambda t: None, ["-o", "{t}/src/run-7.evidence.json", "--overwrite"]),
    "input_by_another_spelling": (lambda t: None, ["-o", "{t}/out/../src/./run-7.evidence.json", "--overwrite"]),
    "symlink_to_input": (lambda t: _link(t, "a.report.json", t / "src" / "run-7.evidence.json"),
                         ["-o", "{t}/out/a", "--overwrite", "--format", "json"]),
    "hard_link_to_input": (lambda t: os.link(t / "src" / "run-7.evidence.json", t / "out" / "b.report.json"),
                           ["-o", "{t}/out/b", "--overwrite", "--format", "json"]),
    "hard_link_to_manifest": (lambda t: os.link(t / "src" / "run-7.run.json", t / "out" / "c.report.md"),
                              ["-o", "{t}/out/c", "--overwrite", "--format", "md"]),
    "folder_does_not_exist": (lambda t: None, ["-o", "{t}/out/nowhere/x"]),
    "json_name_with_format_md": (lambda t: None, ["-o", "{t}/out/x.report.json", "--format", "md"]),
    "md_name_with_format_json": (lambda t: None, ["-o", "{t}/out/x.report.md", "--format", "json"]),
    "folder_beside_a_catalog": (lambda t: (t / "out" / f"catalog-{'ab12' * 8}-v6.sqlite3-wal").write_bytes(b"x"),
                                ["-o", "{t}/out/x"]),
    "store_root_with_store_json_and_last_start": (
        lambda t: (t / "store" / "ingest.lock").unlink(), ["-o", "{t}/store/x"]),
    "store_root_with_store_json_and_ingest_lock": (
        lambda t: (t / "store" / "last-start.json").unlink(), ["-o", "{t}/store/x"]),
}
NAMES = ["r.run.json", "r.rank0.settings.json", "r.rank0.end.json", "r.rank0.stop.json", "r.rank0.jsonl.offset",
         "r.evidence.json", "r.all-ranks.evidence.json", "r.evidence.compact.json", "r.rrd", "r.rank0.jsonl",
         "r.rank0.jsonl.gz", "part-1.parquet", "run.json", "watchdog.json", "incidents.json", "attempts.json",
         "store.json", f"catalog-{'ab12' * 8}-v6.sqlite3", f"catalog-{'ab12' * 8}-v6.sqlite3-wal",
         f"catalog-{'ab12' * 8}-v6.sqlite3-shm", f"CATALOG-{'AB12' * 8}-V6.SQLITE3.LOCK", "r.rank0.beat.json",
         "R.RUN.JSON", "Watchdog.Json"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_protected_destination_is_refused_and_left_untouched(tree, case):
    plant, args = CASES[case]
    plant(tree)
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", *(a.format(t=tree) for a in args)], tree / "out")
    assert done.returncode == 2, (done.stdout, done.stderr)
    assert "Traceback" not in done.stderr
    assert snapshot(tree) == before


@pytest.mark.parametrize("name", NAMES)
def test_an_explicit_destination_named_as_a_records_sidecar_or_store_file_is_refused(tree, name):
    (tree / "out" / name).write_bytes(b"source")
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "-o", name, "--overwrite"], tree / "out")
    assert done.returncode == 2, done.stderr
    assert snapshot(tree) == before


def test_a_file_name_that_leaves_no_room_for_its_scratch_name_is_refused(tree):
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "-o", "x" * 240], tree / "out")
    assert done.returncode == 2, done.stderr
    assert "255" in done.stderr
    assert snapshot(tree) == before


TOO_LONG = {  # -o as given, run in the tree's root, and the sentence that refuses it
    "out_300": ("out/" + "a" * 300, "-o out/" + "a" * 300),
    "file_300": ("a" * 300 + ".report.json", "-o " + "a" * 300 + ".report.json"),
    "folder_300_file": ("a" * 300 + "/x", "-o " + "a" * 300 + "/x"),
    "folder_300_slash": ("a" * 300 + "/", "the folder " + "a" * 300 + "/"),
    "out_250_made_262": ("out/" + "a" * 250, "out/" + "a" * 250 + ".report.json"),
    "whole_path": ("/".join(["d" * 200] * 30), "-o " + "/".join(["d" * 200] * 30)),
}


@pytest.mark.parametrize("entry", ENTRY_NAMES)
@pytest.mark.parametrize("case", sorted(TOO_LONG))
def test_a_destination_too_long_to_examine_is_refused_without_a_traceback(tree, case, entry):
    """A name over 255 bytes, given or made by adding `.report.json`, and a path over the system's limit as a whole
    (30 folders of 200 letters, none of them there) cannot be looked at. Until Dec 25, 2026 each ended in a traceback
    and exit 1; each is a refusal naming what was given and the system's reason."""
    given, said = TOO_LONG[case]
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "-o", given], tree, entry)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert done.stderr.splitlines()[-1] == (f"tensorquill report: error: {said} could not be examined "
                                            f"({os.strerror(errno.ENAMETOOLONG)})")
    assert snapshot(tree) == before


@pytest.mark.parametrize("given, said", [
    ("afile/x", "afile is a file where a folder is needed for afile/x.report.json"),
    ("afile/", "afile/ is a file where a folder is needed"),
], ids=["a_name_under_it", "a_closing_separator"])
def test_a_file_where_the_report_s_folder_would_be_is_named(tree, given, said):
    """Until Dec 25, 2026 the report said of a file standing there that the folder did not exist."""
    (tree / "afile").write_bytes(b"a file")
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "-o", given], tree)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert done.stderr.splitlines()[-1] == f"tensorquill report: error: {said}"
    assert snapshot(tree) == before


@pytest.mark.parametrize("entry", ENTRY_NAMES)
@pytest.mark.parametrize("way, standing", [("afile", "a file"), ("broken", "a link that leads to no folder")],
                         ids=["file", "broken_link"])
def test_a_way_into_a_file_and_back_out_is_written_by_the_report_and_refused_by_the_evidence_command(
        tree, way, standing, entry):
    """The report writes in the folder the way resolves to, as it always has; the evidence command, which makes the
    folder as given and until Dec 25, 2026 ended there in a traceback, refuses it as it refuses `-o afile/x`."""
    (tree / "afile").write_bytes(b"a file")
    try:
        os.symlink("nowhere", tree / "broken")
    except OSError as error:
        pytest.skip(f"this system does not let this user make a symbolic link ({error})")
    (tree / "g.rank0.jsonl").write_text("".join(json.dumps({"run_id": "g", "rank": 0, "step": s, "grad_norm": 1.0})
                                                + "\n" for s in range(50)), encoding="utf-8")
    before = snapshot(tree)
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    refused = subprocess.run([*ENTRY[entry], "g.rank0.jsonl", "-o", f"{way}/../x.evidence.json"], cwd=tree, env=env,
                             capture_output=True, text=True, timeout=120)
    assert refused.returncode == 2, refused.stderr
    assert "Traceback" not in refused.stderr
    assert refused.stderr.splitlines()[-1].split(": error: ", 1)[1] == (
        f"{way} is {standing} where a folder is needed for {way}/../x.evidence.json")
    assert snapshot(tree) == before
    done = run([tree / "src" / "run-7.evidence.json", "-o", f"{way}/../x"], tree, entry)
    assert done.returncode == 0, done.stderr
    assert sorted(set(snapshot(tree)) - set(before)) == ["x.report.json", "x.report.md"]
    assert {k: v for k, v in snapshot(tree).items() if k in before} == before


@pytest.mark.parametrize("folders_made", [False, True])
def test_the_destination_check_refuses_a_file_where_a_folder_is_needed(tmp_path, folders_made):
    (tmp_path / "afile").write_bytes(b"a file")
    target = tmp_path / "afile" / "sub" / "x.evidence.json"
    with pytest.raises(rep._Refused) as refused:
        rep._check_destination(target, [], True, folders_made=folders_made)
    assert str(refused.value) == f"{tmp_path / 'afile'} is a file where a folder is needed for {target}"
    assert os.listdir(tmp_path) == ["afile"] and (tmp_path / "afile").read_bytes() == b"a file"


@pytest.mark.parametrize("folders_made", [False, True])
def test_the_destination_check_refuses_a_folder_on_the_way_too_long_to_examine(tmp_path, folders_made):
    """The check every written file goes through: the folder looked at when the caller makes none, the file itself
    when it makes them (the evidence command)."""
    target = tmp_path / ("a" * 300) / "x.report.json"
    said = f"the folder {target.parent}" if not folders_made else str(target)
    with pytest.raises(rep._Refused) as refused:
        rep._check_destination(target, [], False, folders_made=folders_made)
    assert str(refused.value) == f"{said} could not be examined ({os.strerror(errno.ENAMETOOLONG)})"
    assert os.listdir(tmp_path) == []


def test_the_destination_check_reads_a_link_that_loops_as_no_folder_and_no_link(tmp_path):
    """As pathlib reads it on Python 3.11 and 3.12, not as a path that cannot be examined: `-o loop`, a link to itself,
    names the prefix of `loop.report.json`, and a name under it is no link."""
    import stat

    loop = tmp_path / "loop"
    try:
        os.symlink("loop", loop)
    except OSError as error:
        pytest.skip(f"this system does not let this user make a symbolic link ({error})")
    with pytest.raises(OSError) as raised:
        os.stat(loop)
    assert raised.value.errno == errno.ELOOP
    assert rep._is_kind(loop, "loop") is False
    assert rep._is_kind(loop / "x", "loop/x", stat.S_ISLNK, follow=False) is False
    assert rep._targets(loop, "run-7", ("json", "md")) == [tmp_path / "loop.report.json", tmp_path / "loop.report.md"]


# Names made from the run ID


def _expected_stem(run_id):
    """The rule written out here: an ID that holds no '/', '\\', ':' or control character, is none of '', '.' and
    '..', is 171 bytes at most and that the sanitizer keeps is taken as it is. Any other is the sanitizer's text, its
    mark `<redacted:x>` written `redacted-x`, '/', '\\', ':' and control characters made '-', its first whole
    characters within 162 bytes kept ('.' and '..' left out), then '-' and 8 hex digits of the SHA-256 of the
    whole ID as given."""
    def bad(c):
        return c in "/\\:" or ord(c) < 32 or ord(c) == 127

    if not any(map(bad, run_id)) and run_id not in ("", ".", "..") and len(run_id.encode()) <= 171 \
            and sanitize_text(run_id) == run_id:
        return run_id
    cleaned = re.sub(r"<redacted:([a-z_]+)>", r"redacted-\1", sanitize_text(run_id))
    cleaned = "".join("-" if bad(c) else c for c in cleaned)
    kept, room = "", 162
    for c in cleaned:
        room -= len(c.encode())
        if room < 0:
            break
        kept += c
    stem = ("" if kept in (".", "..") else kept) + "-" + hashlib.sha256(run_id.encode()).hexdigest()[:8]
    assert sanitize_text(stem) == stem
    return stem


@pytest.mark.parametrize("run_id", ["../../escape", "a/b\\c:d", "..", ".", "tab\there", "\u00e9" * 150,
                                    pytest.param("r" * 300, id="300_letters")])
def test_an_unsafe_run_id_becomes_a_safe_name_in_the_destination_folder(tree, run_id):
    """The two long IDs name a manifest whose name is too long: 150 two-byte letters make 309 bytes with the suffix,
    over the 255 bytes Linux allows, and 159 characters, within the 255 macOS allows; 300 letters are over both. Such
    a run is read as having no manifest, and the report is made. The name is made from the run ID the report gives,
    after the sanitizer, which replaces `../../escape` whole as a private path."""
    (tree / "src" / "odd.evidence.json").write_text(json.dumps(evidence(run_id=run_id)), encoding="utf-8")
    above = snapshot(tree / "src")
    done = run([tree / "src" / "odd.evidence.json"], tree / "out")
    assert done.returncode == 0, done.stderr
    stem = _expected_stem(sanitize_text(run_id))
    assert sorted(os.listdir(tree / "out")) == [f"{stem}.rank0.report.json", f"{stem}.rank0.report.md"]
    assert len(f"{stem}.rank0.report.json".encode()) <= 255
    assert snapshot(tree / "src") == above


def test_a_manifest_path_too_long_as_a_whole_is_an_error_and_not_a_missing_manifest(tmp_path):
    """A path over the system's limit for a whole path is refused with the same error as a name that is too long.
    Its last name is short here, so a manifest may be there, and the stamp raises where it would say there is no
    file."""
    deep = Path("/", *["d" * 200] * 30, "run.run.json")
    with pytest.raises(OSError) as raised:
        rep._stamp(deep)
    assert raised.value.errno == errno.ENAMETOOLONG
    assert rep._stamp(tmp_path / ("r" * 300 + ".run.json")) is None
    assert rep._stamp(tmp_path / "absent.run.json") is None and rep._stamp(None) is None


@pytest.mark.parametrize("run_id", [None, "", 7])
def test_a_missing_run_id_names_the_files_after_the_input(tree, run_id):
    (tree / "src" / "legacy:one.evidence.json").write_text(json.dumps(evidence(run_id=run_id)), encoding="utf-8")
    done = run([tree / "src" / "legacy:one.evidence.json"], tree / "out")
    assert done.returncode == 0, done.stderr
    stem = "legacy-one-" + hashlib.sha256(b"legacy:one").hexdigest()[:8]
    assert sorted(os.listdir(tree / "out")) == [f"{stem}.rank0.report.json", f"{stem}.rank0.report.md"]


# Faults during publication, simulated in the child process


def _old_pair(tree):
    for suffix in ("json", "md"):
        (tree / "out" / f"run-7.rank0.report.{suffix}").write_bytes(f"old {suffix}".encode())


INTERRUPT_SECOND_REPLACE = """
import os
real, calls = os.replace, []
def replace(a, b):
    calls.append(b)
    if len(calls) == 2:
        raise KeyboardInterrupt
    return real(a, b)
os.replace = replace
"""


def test_an_interruption_between_the_two_replacements_leaves_json_new_markdown_old_and_no_scratch(tree):
    """The command ends as every one-shot verb of the package does on Ctrl-C (Python's own ending, with its
    traceback), after the line that names the replaced file."""
    _old_pair(tree)
    done = run([tree / "src" / "run-7.evidence.json", "--overwrite"], tree / "out", prelude=INTERRUPT_SECOND_REPLACE)
    plain = subprocess.run([sys.executable, "-c", "raise KeyboardInterrupt"], capture_output=True, text=True)
    assert done.returncode == plain.returncode != 0
    assert done.stderr.index("run-7.rank0.report.json was replaced") < done.stderr.index("Traceback")
    assert sorted(os.listdir(tree / "out")) == ["run-7.rank0.report.json", "run-7.rank0.report.md"]
    new_json = (tree / "out" / "run-7.rank0.report.json").read_bytes()
    assert independent_check(new_json)
    assert (tree / "out" / "run-7.rank0.report.md").read_bytes() == b"old md"
    assert rep._check_published(new_json, b"old md") != []
    assert "run-7.rank0.report.json was replaced" in done.stderr
    assert json.loads(new_json)["snapshot"]["snapshot_id"] in done.stderr


def _disk_full_at(n):
    return f"""
import errno, os
real, calls = os.fsync, []
def fsync(fd):
    calls.append(fd)
    if len(calls) == {n}:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    return real(fd)
os.fsync = fsync
"""


def test_a_full_disk_at_the_first_file_replaces_nothing_and_leaves_no_scratch(tree):
    _old_pair(tree)
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "--overwrite"], tree / "out", prelude=_disk_full_at(1))
    assert done.returncode == 1, done.stderr
    assert snapshot(tree) == before
    assert "nothing was replaced" in done.stderr
    assert os.strerror(errno.ENOSPC) in done.stderr


def test_a_full_disk_at_the_second_file_names_the_replaced_one_and_leaves_no_scratch(tree):
    _old_pair(tree)
    done = run([tree / "src" / "run-7.evidence.json", "--overwrite"], tree / "out", prelude=_disk_full_at(2))
    assert done.returncode == 1, done.stderr
    assert sorted(os.listdir(tree / "out")) == ["run-7.rank0.report.json", "run-7.rank0.report.md"]
    assert (tree / "out" / "run-7.rank0.report.md").read_bytes() == b"old md"
    assert independent_check((tree / "out" / "run-7.rank0.report.json").read_bytes())
    assert "run-7.rank0.report.json was replaced" in done.stderr


# A source that changes while it is read


def _grow(name, times):
    return f"""
import pathlib
real, seen = pathlib.Path.read_bytes, []
def read_bytes(self):
    data = real(self)
    if self.name == {name!r} and len(seen) < {times}:
        seen.append(1)
        with open(self, "ab") as handle:
            handle.write(b" ")
    return data
pathlib.Path.read_bytes = read_bytes
"""


@pytest.mark.parametrize("name, times, detected, changed", [
    ("run-7.evidence.json", 1, False, []),
    ("run-7.evidence.json", 2, True, ["run-7.evidence.json"]),
    ("run-7.run.json", 2, True, ["run-7.run.json"]),
])
def test_a_source_that_changes_is_read_again_once_and_then_disclosed(tree, name, times, detected, changed):
    done = run([tree / "src" / "run-7.evidence.json"], tree / "out", prelude=_grow(name, times))
    assert done.returncode == 0, done.stderr
    report_bytes = (tree / "out" / "run-7.rank0.report.json").read_bytes()
    snap = json.loads(report_bytes)["snapshot"]
    assert snap["concurrent_modification_detected"] is detected
    assert snap["changed_sources"] == changed
    assert str(tree) not in report_bytes.decode("utf-8")
    assert independent_check(report_bytes, (tree / "out" / "run-7.rank0.report.md").read_bytes())
    assert ("changed while it was read" in done.stderr) is detected


# Reading a published pair back from its text


def _pair(tree):
    assert run([tree / "src" / "run-7.evidence.json"], tree / "out").returncode == 0
    return [(tree / "out" / f"run-7.rank0.report.{s}").read_bytes() for s in ("json", "md")]


def test_a_json_text_that_holds_a_key_twice_is_refused(tree):
    json_bytes, md_bytes = _pair(tree)
    text = json_bytes.decode("utf-8")
    doubled = text.replace('"run_id": "run-7"', '"run_id": "evil", "run_id": "run-7"', 1)
    assert doubled != text
    assert rep._verify(json.loads(doubled), md_bytes.decode("utf-8")) == []
    problems = rep._check_published(doubled.encode("utf-8"), md_bytes)
    assert any("run_id" in p and "twice" in p for p in problems)


def test_markdown_with_crlf_line_ends_is_the_same_report_and_any_other_change_is_not(tree):
    json_bytes, md_bytes = _pair(tree)
    assert rep._check_published(json_bytes, md_bytes.replace(b"\n", b"\r\n")) == []
    assert rep._check_published(json_bytes, md_bytes.replace(b"\n", b"\r", 1)) != []
    assert rep._check_published(json_bytes, md_bytes + b"\n") != []


# The verb beside the others


def test_a_file_named_report_is_noted_and_read_as_a_path_when_written_with_a_folder(tree):
    (tree / "out" / "report").write_text(json.dumps(evidence()), encoding="utf-8")
    done = run([tree / "src" / "run-7.evidence.json"], tree / "out")
    assert done.returncode == 0, done.stderr
    assert "`report` is read as the verb" in done.stderr


def test_a_duplicated_key_is_refused_at_every_depth(tree):
    json_bytes, md_bytes = _pair(tree)
    text = json_bytes.decode("utf-8")
    for old, new in (('"artifact_kind": ', '"artifact_kind": "other", "artifact_kind": '),
                     ('"generated_at_utc": ', '"generated_at_utc": "2000-01-01T00:00:00Z", "generated_at_utc": '),
                     ('"sentence": ', '"sentence": "planted", "sentence": ')):
        doubled = text.replace(old, new, 1)
        assert doubled != text
        problems = rep._check_published(doubled.encode("utf-8"), md_bytes)
        assert any(old.split('"')[1] in p and "twice" in p for p in problems), (old, problems)


def test_a_carriage_return_in_the_run_text_reaches_the_markdown_escaped(tree):
    """The reason a CRLF copy may be read as LF: the renderer writes no carriage return of its own, and one in the
    run's text reaches the Markdown escaped."""
    doc = evidence(run={"project": "p\rq", "name": "a\r\nb", "run_id": "run-7"})
    doc["incidents"][0]["sentence"] = "spike\rat step 40"
    (tree / "src" / "run-7.evidence.json").write_text(json.dumps(doc), encoding="utf-8")
    json_bytes, md_bytes = _pair(tree)
    assert b"\r" not in md_bytes
    assert b"\\r" in md_bytes
    assert rep._check_published(json_bytes, md_bytes.replace(b"\n", b"\r\n")) == []


@pytest.mark.parametrize("plant", ["lone_store_json", "another_tools_runs"])
def test_a_folder_that_only_looks_like_a_store_takes_the_report(tmp_path, plant):
    """A project with a file named store.json, or another tool's runs/<x>/run.json, is not a store."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "run-7.evidence.json").write_text(json.dumps(evidence()), encoding="utf-8")
    if plant == "lone_store_json":
        (tmp_path / "project").mkdir()
        (tmp_path / "project" / "store.json").write_text("{}")
        out = tmp_path / "project" / "reports"
    else:
        out = tmp_path / "runs" / "x"
        out.mkdir(parents=True)
        (out / "run.json").write_text("{}")
    out.mkdir(exist_ok=True)
    done = run([src / "run-7.evidence.json"], out)
    assert done.returncode == 0, done.stderr
    assert {"run-7.rank0.report.json", "run-7.rank0.report.md"} <= set(os.listdir(out))


@needs_server
def test_a_real_store_is_refused_from_every_folder_and_every_file_the_server_made_is_covered(tmp_path):
    """The store and the catalog's folder as the real server leaves them after one sender's batch: from every folder,
    the default destination and an explicit one are refused and nothing changes; and every file and folder the server
    made is refused as a destination, by its name or by a folder the marks refuse."""
    pytest.importorskip("pyarrow")
    import _store_server as served

    store, state = tmp_path / "store", tmp_path / "state"
    with served.Server(store, state) as server:
        served.put(server.endpoint, "r", 0, list(range(1, 31)))
        served.until(lambda: len(served.stored(store, "r")) == 30, 30)
        served.until(lambda: (store / "runs" / "r" / "watchdog.json").exists(), 30)
    src = tmp_path / "src"
    src.mkdir()
    (src / "r.evidence.json").write_text(json.dumps(evidence(run_id="r")), encoding="utf-8")
    root = {name for name in os.listdir(store)}
    assert {"store.json", "runs"} <= root and root & {"last-start.json", "ingest.lock"}, root
    catalog = state / "tensorquill"
    attempt = store / "runs" / "r" / "rank=0" / "attempt=1"
    folders = [store, catalog, store / "runs", store / "runs" / "r", store / "runs" / "r" / "rank=0", attempt,
               attempt / "ledger"]
    made = [Path(folder) / name for top in (store, catalog) for folder, dirs, files in os.walk(top)
            for name in dirs + files]
    assert all(folder.is_dir() for folder in folders) and len(made) > len(folders)
    before = (snapshot(store), snapshot(catalog))
    for n, folder in enumerate(folders):
        default = run([src / "r.evidence.json"], folder, ENTRY_NAMES[n % 2])
        explicit = run([src / "r.evidence.json", "-o", folder / "x"], tmp_path, ENTRY_NAMES[(n + 1) % 2])
        for done in (default, explicit):
            assert done.returncode == 2, (folder, done.stderr)
        assert (snapshot(store), snapshot(catalog)) == before, folder
    for path in made:
        for target in ([path] if path.is_file() else [path / "x.report.json"]):
            with pytest.raises(rep._Refused):
                rep._check_destination(target, [], True)
    rank = store / "runs" / "r" / "rank=0"
    part = next(attempt.glob("part-*.parquet"))
    evidence_cases = [(store, ["runs/r"]), (rank, ["."]), (store, ["runs/r", "--rank", "all"]),
                      (tmp_path, [str(part)]), (tmp_path, [str(store / "runs" / "r" / "watchdog.json")])]
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    for cwd, args in evidence_cases:
        done = subprocess.run([sys.executable, "-m", "tensorquill", *args], cwd=cwd, env=env, capture_output=True,
                              text=True, timeout=120)
        assert done.returncode == 2 and "Refusing to write evidence inside" in done.stderr, (args, done.stderr)
        assert (snapshot(store), snapshot(catalog)) == before, args
    for n, (cwd, args) in enumerate(evidence_cases):
        out = tmp_path / f"out-{n}.json"
        done = subprocess.run([sys.executable, "-m", "tensorquill", *args, "-o", out], cwd=cwd, env=env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0 and out.is_file(), (args, done.stderr)
        assert (snapshot(store), snapshot(catalog)) == before, args


# What marks a store: the server's own files in its own nesting, never a name alone


def _symlink(target, link):
    try:
        os.symlink(target, link)
    except OSError as error:
        pytest.skip(f"this system does not let this user make a symbolic link ({error})")


def _report_written(tree, cwd, *args, prelude=None):
    done = run([tree / "src" / "run-7.evidence.json", *args], cwd, prelude=prelude)
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr


@pytest.mark.parametrize("name", ["catalog.sqlite", "catalog.sqlite3", "part-0.parquet",
                                  "part-00000-0123abcd.snappy.parquet"])
def test_a_folder_holding_another_tools_file_of_such_a_name_takes_the_report(tree, name):
    (tree / name).write_bytes(b"other tool")
    (tree / "out" / name).write_bytes(b"other tool")
    _report_written(tree, tree / "out")
    assert {"run-7.rank0.report.json", "run-7.rank0.report.md"} <= set(os.listdir(tree / "out"))


@pytest.mark.parametrize("name", ["rank=16", "attempt=2"])
def test_a_working_folder_named_as_a_store_folder_alone_takes_the_report(tree, name):
    (tree / "out" / name).mkdir()
    _report_written(tree, tree / "out" / name)


@pytest.mark.parametrize("link", ["to_itself", "dangling", "into_a_folder_that_cannot_be_entered"])
def test_a_link_above_that_cannot_be_followed_does_not_refuse_the_report(tree, link):
    above = tree / "out"
    locked = tree / "locked"
    (locked / "inner").mkdir(parents=True)
    target = {"to_itself": above / "l", "dangling": tree / "nowhere", "into_a_folder_that_cannot_be_entered":
              locked / "inner"}[link]
    _symlink(target, above / "l")
    (above / "work").mkdir()
    os.chmod(locked, 0)
    try:
        _report_written(tree, above / "work")
    finally:
        os.chmod(locked, 0o700)


UNLISTABLE = """
import os
real = os.scandir
def scandir(path="."):
    if os.path.realpath(path) == os.path.realpath({folder!r}):
        raise PermissionError(13, "Permission denied")
    return real(path)
os.scandir = scandir
"""


def test_a_folder_above_that_cannot_be_listed_does_not_refuse_the_report(tree):
    (tree / "out" / "work").mkdir()
    _report_written(tree, tree / "out" / "work", prelude=UNLISTABLE.format(folder=str(tree / "out")))


def _old_store(root):
    """A store whose root holds `store.json` alone, so the run, rank and attempt folders are marked by themselves."""
    store = root / "old"
    attempt = store / "runs" / "r" / "rank=0" / "attempt=1"
    attempt.mkdir(parents=True)
    (store / "store.json").write_text("{}")
    (store / "runs" / "r" / "watchdog.json").write_text("{}")
    (attempt / "part-00000001-00000030.parquet").write_bytes(b"PAR1")
    return store


@pytest.mark.parametrize("rel", ["runs/r", "RUNS/R", "runs/r/rank=0", "runs/r/RANK=0", "runs/r/rank=0/attempt=1",
                                 "Runs/R/Rank=0/Attempt=1"])
def test_a_store_folder_in_any_case_of_its_names_is_refused(tree, rel):
    store = _old_store(tree)
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "-o", str(store / rel) + os.sep], tree / "out")
    assert done.returncode == 2, done.stderr
    assert snapshot(tree) == before


def _copied_run(root):
    run_folder = root / "elsewhere" / "runs" / "r"
    (run_folder / "rank=0" / "attempt=1").mkdir(parents=True)
    (run_folder / "watchdog.json").write_text("{}")
    return run_folder


@pytest.mark.parametrize("case", ["run_folder_copied_out_of_a_store", "rank_folder_holding_an_attempt",
                                  "inside_rank_and_attempt", "beside_a_catalog_of_the_servers_name",
                                  "a_looping_link_as_the_destination", "a_looping_link_above"])
def test_the_servers_own_layout_and_a_looping_link_are_refused(tree, case):
    out = tree / "out"
    if case == "run_folder_copied_out_of_a_store":
        args = ["-o", _copied_run(tree) / "x"]
    elif case == "rank_folder_holding_an_attempt":
        (tree / "sweep" / "rank=3" / "attempt=1").mkdir(parents=True)
        args = ["-o", tree / "sweep" / "rank=3" / "x"]
    elif case == "inside_rank_and_attempt":
        (tree / "loose" / "rank=0" / "attempt=2" / "deeper").mkdir(parents=True)
        args = ["-o", tree / "loose" / "rank=0" / "attempt=2" / "deeper" / "x"]
    elif case == "beside_a_catalog_of_the_servers_name":
        (out / "catalog-0123456789abcdef0123456789abcdef-v6.sqlite3").write_bytes(b"SQLite")
        args = []
    elif case == "a_looping_link_as_the_destination":
        _symlink("loop.report.json", out / "loop.report.json")
        args = ["-o", out / "loop", "--format", "json", "--overwrite"]
    else:
        _symlink("l", out / "l")
        args = ["-o", out / "l" / "x"]
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", *args], out)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert snapshot(tree) == before


def test_a_dangling_link_at_the_destination_is_an_existing_file_without_overwrite(tree):
    _symlink(tree / "nowhere", tree / "out" / "run-7.rank0.report.json")
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json"], tree / "out")
    assert done.returncode == 2 and "--overwrite" in done.stderr, done.stderr
    assert snapshot(tree) == before


def test_a_folder_named_with_a_trailing_separator_must_exist(tree):
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "-o", "newdir" + os.sep], tree / "out")
    assert done.returncode == 2 and "does not exist" in done.stderr, done.stderr
    assert snapshot(tree) == before


def test_a_report_suffix_is_read_without_regard_to_case(tree):
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "-o", "x.report.JSON", "--format", "md"], tree / "out")
    assert done.returncode == 2 and "disagree" in done.stderr, done.stderr
    assert snapshot(tree) == before
    done = run([tree / "src" / "run-7.evidence.json", "-o", "y.Report.Md"], tree / "out")
    assert done.returncode == 0, done.stderr
    assert sorted(n.lower() for n in os.listdir(tree / "out")) == ["y.report.json", "y.report.md"]


REPLACE_THEN_INTERRUPT = """
import os
real, calls = os.replace, []
def replace(a, b):
    real(a, b)
    calls.append(b)
    if len(calls) == 1:
        raise KeyboardInterrupt
os.replace = replace
"""


def test_an_interruption_just_after_the_first_replacement_says_which_file_was_replaced(tree):
    _old_pair(tree)
    done = run([tree / "src" / "run-7.evidence.json", "--overwrite"], tree / "out", prelude=REPLACE_THEN_INTERRUPT)
    assert done.returncode != 0
    assert "run-7.rank0.report.json was replaced" in done.stderr
    assert "run-7.rank0.report.md was not" in done.stderr
    assert (tree / "out" / "run-7.rank0.report.md").read_bytes() == b"old md"
    assert independent_check((tree / "out" / "run-7.rank0.report.json").read_bytes())


CHANGE_AFTER_BOTH = """
import os
real, calls = os.replace, []
def replace(a, b):
    real(a, b)
    calls.append(b)
    if len(calls) == 2:
        with open(calls[{which}], "ab") as handle:
            handle.write(b"another writer")
os.replace = replace
"""


@pytest.mark.parametrize("which, name", [(0, "run-7.rank0.report.json"), (1, "run-7.rank0.report.md")])
def test_a_pair_that_does_not_read_back_says_both_files_were_replaced(tree, which, name):
    done = run([tree / "src" / "run-7.evidence.json"], tree / "out", prelude=CHANGE_AFTER_BOTH.format(which=which))
    assert done.returncode == 1, done.stderr
    assert f"{name} does not read back as written" in done.stderr
    assert "run-7.rank0.report.json and run-7.rank0.report.md were replaced" in done.stderr
    assert "was not written" not in done.stderr and "nothing was replaced" not in done.stderr


def test_the_warning_of_a_changed_file_names_it_through_the_sanitizer(tree):
    run_id = "run-7\x1b[31m"
    (tree / "src" / "odd.evidence.json").write_text(json.dumps(evidence(run_id=run_id)), encoding="utf-8")
    (tree / "src" / f"{run_id}.run.json").write_text("{}", encoding="utf-8")
    done = run([tree / "src" / "odd.evidence.json"], tree / "out", prelude=_grow(f"{run_id}.run.json", 2))
    assert done.returncode == 0, done.stderr
    assert "changed while it was read" in done.stderr
    assert "\x1b" not in done.stderr


UNLISTABLE_AND_UNASKED = UNLISTABLE + """
real_lstat, unasked = os.lstat, os.path.realpath({folder!r})
def lstat(path, *args, **kwargs):
    if os.path.dirname(os.fspath(path)) == unasked:
        raise PermissionError(13, "Permission denied")
    return real_lstat(path, *args, **kwargs)
os.lstat = lstat
"""


@pytest.mark.parametrize("asked", [True, False])
def test_a_store_root_that_cannot_be_listed_is_asked_for_its_fixed_names(tree, asked):
    prelude = (UNLISTABLE if asked else UNLISTABLE_AND_UNASKED).format(folder=str(tree / "store"))
    before = snapshot(tree)
    done = run([tree / "src" / "run-7.evidence.json", "-o", tree / "store" / "x"], tree / "out", prelude=prelude)
    assert done.returncode == 2, done.stderr
    if asked:
        assert "inside a TensorQuill server store" in done.stderr
    else:
        assert "could not be examined (Permission denied)" in done.stderr and "server store" not in done.stderr
    assert snapshot(tree) == before
