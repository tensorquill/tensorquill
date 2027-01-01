"""The recording kept from 0.1.0 (`fixtures/compat_0_1_0`, written by its own `make_fixture.py`): its files are the
ones its provenance names, every field it holds is in the frozen field list and a current run adds only the tensor reader inventory,
and today's readers (the records reader, the detectors, the report, the list of runs, the comparison and the MCP
tools) read it, with what it planted: two attempts, a scalar row with its own step, probes, replica observations,
a resume that repeats the first batch and restores no RNG and no data position, a manifest whose earlier start
recorded no numerical settings, a rank in the gzip form with no manifest of its own, and a capture that stopped.
Nothing an older run lacks is filled in from the machine that reads it."""

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill as tq
from _store_server import Server, cli, needs_server, stored, until
from tensorquill import evidence_report, mcp_server

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures/compat_0_1_0"
RECORDS = FIXTURE / "records"
RUN = "compat-0-1-0"
MAIN = RECORDS / f"{RUN}.rank0.jsonl"
NAME = re.compile(r"^[a-z_][a-z0-9_]*$")
READING = "<value or not_read>"


def _read(path):
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return json.loads(path.read_text(encoding="utf-8"))


def _paths(value, prefix, out):
    """Key paths; a map keyed by names a run chose (layers, parameters, metrics, routers) is read through as `*`. A
    reading is written as its `value` or as `not_read` with the reason, as the stack allows (a setting this PyTorch
    does not have, an accelerator on a CPU): the two are one field, `<value or not_read>`."""
    if isinstance(value, dict):
        named = any(not NAME.match(k) for k in value)
        for key, item in value.items():
            path = f"{prefix}.{'*' if named else READING if key in ('value', 'not_read') else key}"
            out.add(path)
            _paths(item, path, out)
    elif isinstance(value, list):
        for item in value:
            _paths(item, prefix + "[]", out)


def field_paths(folder):
    """{file kind: sorted key paths} over the records, markers, notices and manifests of a records folder."""
    found = {}
    for path in sorted(Path(folder).iterdir()):
        if path.name.endswith(".beat.json"):
            continue
        kind = re.sub(r"^.*?\.(rank\d+\.)?", "", path.name).replace(".gz", "")
        data = _read(path)
        for record in data if isinstance(data, list) else [data]:
            sub = kind + (":scalars" if record.get("record") == "scalars" else "")
            _paths(record, "", found.setdefault(sub, set()))
    return {kind: sorted(p.lstrip(".") for p in paths) for kind, paths in found.items()}


def test_the_frozen_files_are_the_ones_their_provenance_names():
    provenance = json.loads((FIXTURE / "PROVENANCE.json").read_text(encoding="utf-8"))
    held = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RECORDS.iterdir())}
    assert held == provenance["sha256"]
    assert {"revision", "command", "python", "torch", "platform"} <= provenance.keys()
    total = sum(p.stat().st_size for p in FIXTURE.rglob("*") if p.is_file())
    assert total < 200_000, total
    texts = [(FIXTURE / "PROVENANCE.json").read_text(encoding="utf-8")]
    texts += [json.dumps(_read(p)) for p in RECORDS.iterdir()]
    for text in texts:
        assert not re.search(r"/(?:Users|home|private|tmp|var/folders)/|[A-Za-z]:\\\\", text)


def test_every_field_of_the_frozen_files_is_in_the_frozen_list_and_back():
    assert field_paths(RECORDS) == json.loads((FIXTURE / "fields.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def made_now(tmp_path_factory):
    out = tmp_path_factory.mktemp("made_now")
    env = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
    subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy",
                    str(FIXTURE / "make_fixture.py"), str(out)], check=True, env=env, cwd=HERE.parent,
                   capture_output=True, timeout=600)
    return out


def test_a_run_made_now_writes_exactly_the_frozen_fields(made_now):
    """The tensor reader inventory is the only addition to the frozen run. All original fields must remain."""
    now = field_paths(made_now)
    frozen = json.loads((FIXTURE / "fields.json").read_text(encoding="utf-8"))
    for kind in sorted(frozen.keys() | now.keys()):
        added = {"readers.tensor"} if kind == "run.json" else set()
        assert set(now.get(kind, ())) - set(frozen.get(kind, ())) == added, kind
        assert sorted(set(frozen.get(kind, ())) - set(now.get(kind, ()))) == [], f"{kind}: in 0.1.0, not written now"


def test_the_records_reader_reads_every_frozen_record(tmp_path):
    raw = _read(MAIN)
    training = [r for r in raw if "seq" not in r]
    records = tq.load_records(MAIN)
    assert [r["step"] for r in records] == [r["step"] for r in training] == list(range(45))
    assert len({r["attempt"] for r in records[:25]}) == 1 and len({r["attempt"] for r in records[25:]}) == 1
    assert records[0]["attempt"] != records[25]["attempt"]
    rows = [r for r in tq.load_records(MAIN, scalars=True) if "seq" in r]
    assert [(r["step"], r["scalars"]) for r in rows] == [(3, {"eval/loss": 0.5})]
    # A probe every 10 steps of each session, a replica observation every 10 steps of the run.
    assert [r["step"] for r in records if "probe" in r] == [9, 19, 34, 44]
    assert [r["step"] for r in records if "replica" in r] == [9, 19, 29, 39]
    gz = RECORDS / f"{RUN}-gz.rank1.jsonl.gz"
    plain = tmp_path / f"{RUN}-gz.rank1.jsonl"
    plain.write_bytes(gzip.decompress(gz.read_bytes()))
    assert tq.load_records(gz) == tq.load_records(plain)
    assert [r["step"] for r in tq.load_records(gz)] == [0, 1, 2]
    assert [r["rank"] for r in tq.load_records(gz)] == [1, 1, 1]


def test_the_detectors_read_what_the_recording_planted():
    evidence = tq.build_evidence(MAIN)
    found = {i["kind"]: i for i in evidence["incidents"]}
    # The second attempt loads the save after step 24, which holds the model and the optimizer only.
    change = found["resume_incomplete"]["changes"][0]
    assert (found["resume_incomplete"]["step"], change["source"], change["findings"]) == (
        25, "load", [{"component": "rng", "finding": "missing"}, {"component": "data", "finding": "missing"}])
    # Its loader starts again at index 0: the first batch after the resume is step 0's, 25 batches back.
    change = found["resume_data_mismatch"]["changes"][0]
    assert (found["resume_data_mismatch"]["step"], change["finding"], change["matched_step"],
            change["batches_apart"]) == (25, "repeated", 0, 25)
    # Two blocks, a router, four experts, a frozen layer and a head, a weight and a bias each: 18 tensors, the
    # frozen layer's two not trainable, all 18 in the save and matched at the load.
    [entry] = evidence["checkpoint_tensors"]["entries"]
    assert (entry["step"], entry["state"], entry["model"], entry["trainable"], entry["checkpoint"],
            entry["matched"]) == (25, "compared", 18, 16, 18, 18)
    stopped = tq.build_evidence(RECORDS / f"{RUN}-stopped.rank0.jsonl")
    assert "capture_stopped" in json.dumps(stopped["run_state"])


def test_the_report_the_list_of_runs_and_the_comparison_read_it(tmp_path):
    assert evidence_report._main([str(MAIN), "-o", str(tmp_path / "run")]) == 0
    report = json.loads((tmp_path / "run.report.json").read_text(encoding="utf-8"))
    assert [(a["first_step"], a["last_step"]) for a in report["attempts"]] == [(0, 24), (25, 44)]
    listed = {run["run_id"]: run for run in tq.list_runs(RECORDS)}
    assert set(listed) == {RUN, f"{RUN}-gz", f"{RUN}-stopped"}
    result = tq.compare_runs(MAIN, RECORDS / f"{RUN}-stopped.rank0.jsonl")
    said = result["setup"]["provenance"]["A"]["numerical_settings"]
    assert said["earlier_starts_not_recorded"]["value"] is True


@pytest.mark.parametrize("call", [
    {"name": "list_incidents", "arguments": {}},
    {"name": "get_incident", "arguments": {"id": "{first}"}},
    {"name": "get_series", "arguments": {"name": "train/loss"}},
    {"name": "get_step_context", "arguments": {"step": 25}},
    {"name": "get_expert_load", "arguments": {}},
    {"name": "get_run_summary", "arguments": {}},
    {"name": "list_runs", "arguments": {}},
    {"name": "get_all_ranks_status", "arguments": {}},
    {"name": "compare_runs", "arguments": {"runs": [RUN, f"{RUN}-stopped"]}},
], ids=lambda call: call["name"])
def test_the_mcp_tools_answer_on_it(call, tmp_path):
    folder = tmp_path / "records"
    folder.mkdir()
    for p in RECORDS.iterdir():
        (folder / p.name).write_bytes(p.read_bytes())
    # The status of every rank is a folder's; the other tools read the rank's own file.
    source = mcp_server.Source(folder if call["name"] == "get_all_ranks_status" else folder / MAIN.name)
    if call["arguments"].get("id") == "{first}":
        first = mcp_server.list_incidents(source, {})["incidents"][0]["id"]
        call = {**call, "arguments": {"id": first}}
    reply = mcp_server.call_tool(source, 1, call)
    text = json.dumps(reply)
    assert "isError\": true" not in text, text[:2000]


def test_a_run_without_a_manifest_or_a_field_added_later_reads_as_not_recorded(tmp_path):
    """Nothing missing from an older run is filled in from the machine that reads it."""
    names = (MAIN.name, f"{RUN}.rank0.end.json")
    bare, older = tmp_path / "bare", tmp_path / "older"
    for folder in (bare, older):
        folder.mkdir()
        for name in names:
            (folder / name).write_bytes((RECORDS / name).read_bytes())
    manifest = _read(RECORDS / f"{RUN}.run.json")
    for key in ("hardware", "python_version", "torch_version"):
        manifest.pop(key)
    (older / f"{RUN}.run.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert len(tq.load_records(bare / MAIN.name)) == 45
    machine = {"python_version", "torch_version", "sdk_version", "world_size"}

    def said(result):
        setup = result["setup"]
        return setup["same"] + [d if isinstance(d, str) else d.get("key", "") for d in setup["differs"]]

    result = tq.compare_runs(MAIN, bare / MAIN.name)
    assert result["runs"][1]["has_manifest"] is False
    assert not machine & set(said(result)) and not any(k.startswith("hardware.") for k in said(result))
    result = tq.compare_runs(MAIN, older / MAIN.name)
    assert "python_version" not in said(result) and "torch_version" not in said(result)
    assert not any(k.startswith("hardware.") for k in said(result))
    assert "sdk_version" in said(result)


def test_a_run_made_now_compares_with_the_frozen_one(made_now):
    result = tq.compare_runs(MAIN, made_now / MAIN.name)
    assert result["checked"]["differs"] == []
    assert result["incidents"]["only_in"]["A"] == [] or set(result["incidents"]["only_in"]["A"]) <= {"grad_spike"}
    assert result["divergence"]["state"] != "no_answer"


@needs_server
def test_a_server_stores_the_recording_again_from_its_files_and_it_reads_back(tmp_path):
    """The way to read an older run with a newer server: store it again from its records files (`--records`), both
    forms, and read the store with the command line."""
    folder = tmp_path / "records"
    folder.mkdir()
    for p in RECORDS.iterdir():
        (folder / p.name).write_bytes(p.read_bytes())
    store = tmp_path / "store"
    with Server(store, tmp_path / "state", records=folder):
        assert until(lambda: stored(store, RUN) == list(range(45)) and stored(store, f"{RUN}-gz", rank=1) == [0, 1, 2]
                     and stored(store, f"{RUN}-stopped") == [0, 1], 120)
    code, _, err = cli(store, RUN, tmp_path / "evidence.json")
    assert code == 0, err
    evidence = json.loads((tmp_path / "evidence.json").read_text(encoding="utf-8"))
    found = {(i["kind"], i["step"]) for i in evidence["incidents"]}
    assert {("resume_incomplete", 25), ("resume_data_mismatch", 25)} <= found
