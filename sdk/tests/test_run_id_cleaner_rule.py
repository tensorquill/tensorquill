"""A run ID the shared cleaner would change (`manifest.sanitize_text`): one of a credential's or a private path's shape.

An explicit one (`init(run_id=)`, `tracker.resolve_run`, a callback's own `run_id=`) is refused with a `ValueError` that
names the shape the cleaner saw and the character where it begins, counted from 1, and never repeats the ID. One
TensorQuill was not given (the environment's, a tracker's, a launcher's, the Lightning callback's logger's, or rank
0's shared one of such a source) is replaced, with a warning that names the shape and not the ID, by the cleaned text,
its mark written so a file may hold it, and `-` and 8 hex digits of the SHA-256 of the raw ID; every replaced ID ends
so, also one replaced for its characters or its length alone. The shape and the place come from the cleaner's own
rules (`manifest._cleaner_rule`), and every rule has its words (`manifest._CLEANER_RULES`).

The planted IDs have the shapes the cleaner takes and are plainly made up; none has a real provider's token format.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

import tensorquill
from tensorquill import manifest, tracker
from tensorquill.readers import _CREDENTIAL_TOKEN
from tensorquill.tracker import resolve_run

TAIL = "finetune_llama3_8b_lora_r16"  # the tail planted in every session test, looked for in every file and output
PLANTED = "hf_" + TAIL
TAIL_TOO = "llama3_8b_lora_r32"
PLANTED_TOO = "hf_finetune_" + TAIL_TOO
CLEANED = ("TensorQuill takes no run ID that its cleaner of private text would change, since a run ID names files "
           "and is written into records, logs and the server's store; the ID is not repeated here.")


def _suffix(raw: str) -> str:
    return "-" + hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:8]


def _rule_keys() -> set[str]:
    named: set[str] = set()
    for pattern in (_CREDENTIAL_TOKEN, manifest._PATH, manifest._GLUED_PATH, manifest._MAKERS_SIGNATURE):
        named |= set(pattern.groupindex)
    return named | {"query_signature", "assignment", "surrogate", *manifest._URL_RULES.values()}


# One ID a rule of the cleaner changes, for each rule, and the character (from 1) where what it found begins.
EXAMPLES = {
    "github": ("exp_ghs_ablation", 5),
    "hugging_face": ("hf_finetune_llama3_8b_lora_r16", 1),
    "sk": ("sk-learn_baseline_run_01", 1),
    "aws": ("run-AKIA" + "Z" * 16, 5),
    "google": ("run-AIza" + "b" * 35, 5),
    "slack": ("exp-xoxb-lr", 5),
    "gitlab": ("glpat-free-test", 1),
    "wandb": ("wandb_sweep_lr_0p001_bs32_s1", 1),
    "private_key": ("-----BEGIN TEST PRIVATE KEY-----", 1),
    "jwt": ("eyJabcdefghijk.eyJ01234567890.abcdefghijk", 1),
    "authorization": ("lr-sweep bearer test", 10),
    "makers_signature": ("exp-X-Amz-Signature=abcd1234", 5),
    "query_signature": ("run?a=1&sig=abc", 9),
    "assignment": ("max_token_len=2048", 1),
    "private_path": ("/home/alice/runs/r1", 1),
    "parent_folder": ("../../escaped", 1),
    "glued_path": ("www/Users/a", 4),
    "home_path": ("x /gpfs/home/alice/y", 3),
    "url_private_path": ("file:x", 1),
    "url_unparseable": ("gs:bucket", 1),
    "url_credential": ("see https://a@b@host/x", 5),
    "url_signed": ("https://host.example/run-7?sig=abc", 27),
    "surrogate": ("a\ud800b", 2),
}


def test_every_rule_of_the_cleaner_has_its_words():
    """Every named shape of the cleaner's patterns and every other rule it has is a key of the words, and no word is
    left over: a shape added to the cleaner without its words fails here."""
    assert _rule_keys() == set(manifest._CLEANER_RULES)
    assert all(isinstance(words, str) and words for words in manifest._CLEANER_RULES.values())


def test_every_rule_of_the_cleaner_has_an_example_here():
    assert set(EXAMPLES) == _rule_keys()


@pytest.mark.parametrize("key", sorted(EXAMPLES))
def test_an_explicit_id_each_rule_changes_is_refused_with_that_rules_words_and_place(key):
    run_id, place = EXAMPLES[key]
    assert manifest.sanitize_text(run_id) != run_id
    rule = manifest._cleaner_rule(run_id)
    assert (rule[0], rule[1] + 1) == (key, place)
    with pytest.raises(ValueError) as raised:
        manifest.check_run_id(run_id)
    said = str(raised.value)
    words = manifest._CLEANER_RULES[key].replace("{name}", rule[2])
    assert said.startswith(f"run_id cannot be used: it has the shape of {words}, beginning at character {place} of "
                           f"the ID (the first character is 1). {CLEANED}")
    assert said.endswith(" Choose another run_id.")
    assert repr(run_id) not in said


@pytest.mark.parametrize("run_id, sentence", [
    ("hf_finetune_llama3_8b_lora_r16",
     "run_id cannot be used: it has the shape of a Hugging Face token (`hf_` and 17 or more letters, digits, `_` or "
     "`-`), beginning at character 1 of the ID (the first character is 1). " + CLEANED + " Choose another run_id."),
    ("max_token_len=2048",
     "run_id cannot be used: it has the shape of an assignment to a name that holds `token` (`name=value` or "
     "`name: value`), beginning at character 1 of the ID (the first character is 1). " + CLEANED
     + " Choose another run_id."),
    ("job password=hunter2",
     "run_id cannot be used: it has the shape of an assignment to a name that holds `password` (`name=value` or "
     "`name: value`), beginning at character 5 of the ID (the first character is 1). " + CLEANED
     + " Choose another run_id."),
    ("résumé-hf_finetune_llama3_8b_lora_r16",  # characters, not bytes: é is one
     "run_id cannot be used: it has the shape of a Hugging Face token (`hf_` and 17 or more letters, digits, `_` or "
     "`-`), beginning at character 8 of the ID (the first character is 1). " + CLEANED + " Choose another run_id."),
    ("../../escaped",
     "run_id cannot be used: it has the shape of a step out of the folder (`../` at the start or after a slash), "
     "beginning at character 1 of the ID (the first character is 1). " + CLEANED + " It also holds a character a "
     "run ID may not hold ('/', '\\', ':', a control character or a lone surrogate). Choose another run_id."),
    ("hf_finetune_llama3_8b_lora_r16-" + "e" * 200,
     "run_id cannot be used: it has the shape of a Hugging Face token (`hf_` and 17 or more letters, digits, `_` or "
     "`-`), beginning at character 1 of the ID (the first character is 1). " + CLEANED + " It is also longer than "
     "the 171 bytes of UTF-8 a run ID may hold. Choose another run_id."),
], ids=["hugging_face", "token_assignment", "password", "non_ascii", "also_a_character", "also_over_long"])
def test_the_refusal_says_the_shape_and_where_it_begins(run_id, sentence):
    for check in (manifest.check_run_id, resolve_run):
        with pytest.raises(ValueError) as raised:
            check(run_id)
        assert str(raised.value) == sentence


def test_an_explicit_init_refuses_it_and_a_disabled_init_still_swallows_the_refusal(tmp_path, monkeypatch):
    nn = pytest.importorskip("torch").nn
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=r"^run_id cannot be used: it has the shape of an assignment"):
        tensorquill.init(nn.Linear(2, 2), run_id="max_token_len=2048", heartbeat_seconds=None)
    assert list(tmp_path.iterdir()) == []
    with tensorquill.init(nn.Linear(2, 2), enabled=False, run_id="max_token_len=2048") as session:
        assert session.run.run_id is None


@pytest.mark.parametrize("source, where", sorted(manifest._RUN_ID_SOURCES.items()))
def test_the_warning_for_a_replaced_id_names_the_shape_and_never_the_id(source, where):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        fitted = manifest.fit_run_id(PLANTED, source)
    assert fitted == "redacted-credential-992c7ff5"
    assert [str(w.message) for w in said] == [
        f"{where} gives a run ID that has the shape of a Hugging Face token (`hf_` and 17 or more letters, digits, "
        "`_` or `-`), beginning at character 1 of the ID (the first character is 1). TensorQuill does not write it: "
        "the run is recorded under 'redacted-credential-992c7ff5', the same on every rank and at every resume; the "
        "ID is not repeated here. Pass run_id= to choose the ID."]


def test_the_warning_for_an_id_replaced_for_its_characters_alone_names_it_as_before_and_ends_in_the_suffix():
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        assert manifest.fit_run_id("a/b", "env") == "a-b-c14cddc0"
    assert [str(w.message) for w in said] == [
        "MLFLOW_RUN_ID gives the run ID 'a/b', which cannot name TensorQuill's files (it holds '/' (it names files in "
        "the output folder, so it may hold no '/', '\\', ':', control character or character UTF-8 cannot encode)); "
        "the run is recorded under 'a-b-c14cddc0'. Pass run_id= to choose the ID."]


def test_a_tracker_id_that_is_no_string_and_whose_text_the_cleaner_changes_is_not_shown():
    class Text:
        def __str__(self):
            return PLANTED

    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        assert manifest.fit_run_id(Text(), "wandb") == "redacted-credential-992c7ff5"
    messages = [str(w.message) for w in said]
    assert messages[0] == ("the W&B run gives a run ID that is not a string (Text); the run is recorded under its "
                           "text, made to fit as the next warning says. Pass run_id= to choose the ID.")
    assert not any(TAIL[:6] in message for message in messages)


@pytest.mark.parametrize("raw, replaced", [
    (PLANTED, "redacted-credential-992c7ff5"),
    ("/home/alice/runs/r1", "redacted-private_path-fd704780"),
    ("gs:bucket/run1", "redacted-unparseable_uri-e28dc1f2"),
    ("a/b", "a-b-c14cddc0"),
    ("a-b", "a-b"),
    ("a:b", "a-b-6783a31e"),
    ("", "-e3b0c442"),
    (".", "-cdb4ee2a"),
    ("..", "-5ec1f7e7"),
    ("e" * 300, "e" * 162 + "-a5d39ce9"),
    (PLANTED + "-" + "e" * 200, "redacted-credential-fe3ffbbd"),
    ("https://host.example/run-7?sig=abc", "https---host.example-run-7-d19cee5b"),
    ("sk:" + "a" * 20, "redacted-credential-f2afed26"),  # its '-' for ':' makes a key's shape: fitted once more
], ids=["credential", "private_path", "unparseable_uri", "slash", "legal", "colon", "empty", "dot", "two_dots",
        "over_long", "over_long_credential", "url_kept_in_part", "made_a_key"])
def test_the_replaced_id(raw, replaced):
    assert manifest.conform_run_id(raw) == replaced
    if replaced != raw:
        assert replaced.endswith(_suffix(raw)) and replaced.count(_suffix(raw)) == 1


def test_a_trackers_id_is_replaced_where_it_is_resolved_and_the_warning_that_it_is_not_shared_names_the_new_id(
        monkeypatch):
    """`resolve_run` makes a tracker's ID fit before it says or shares it: the warning that a W&B run seen by one
    rank of several cannot be shared names the replaced ID, never the raw one."""
    for name in _SCRUBBED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(run=SimpleNamespace(id=PLANTED)))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        found = resolve_run()
    assert (found.run_id, found.source) == ("redacted-credential-992c7ff5", "wandb")
    messages = [str(w.message) for w in said]
    assert any("has the shape of a Hugging Face token" in m for m in messages)
    assert any("took the run ID 'redacted-credential-992c7ff5' from the W&B run" in m for m in messages)
    assert not any(TAIL[:6] in m for m in messages)


def test_two_ids_that_were_one_id_before_are_two():
    ids = {manifest.conform_run_id(raw) for raw in ("a/b", "a-b", "a:b", "a\\b", "a\nb")}
    assert len(ids) == 5
    assert manifest.conform_run_id(PLANTED) != manifest.conform_run_id(PLANTED_TOO)
    assert manifest.sanitize_text(PLANTED) == manifest.sanitize_text(PLANTED_TOO)


# ---- real sessions --------------------------------------------------------------------------------------------

_SCRUBBED = ("MLFLOW_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID", "SLURM_STEP_ID", "RANK", "LOCAL_RANK",
             "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "TENSORQUILL_ENDPOINT", "TENSORQUILL_PROJECT",
             "TENSORQUILL_RUN_NAME", "MLFLOW_EXPERIMENT_NAME", "TENSORQUILL_TOKEN")


def _env(**more: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _SCRUBBED}
    source = str(Path(tensorquill.__file__).resolve().parents[1])  # the tensorquill this test imported
    env["PYTHONPATH"] = os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])
    return {**env, **more}


def _planted_anywhere(root: Path, *outputs: str, tails=(TAIL,)) -> list[str]:
    found = [str(p) for p in root.rglob("*") if p.is_file() and any(t.encode() in p.read_bytes() for t in tails)]
    found += [p.name for p in root.rglob("*") if any(t in p.name for t in tails)]
    return found + [f"output {n}" for n, out in enumerate(outputs) if any(t in out for t in tails)]


_RANK_SCRIPT = """
import datetime, json, sys, warnings
from pathlib import Path
import torch.distributed as dist
from torch import nn

rank, world, store_path, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
dist.init_process_group("gloo", store=dist.FileStore(store_path, world), rank=rank, world_size=world,
                        timeout=datetime.timedelta(seconds=15))
import tensorquill
with warnings.catch_warnings(record=True) as said:
    warnings.simplefilter("always")
    session = tensorquill.init(nn.Linear(2, 2), project="p", auto_step=False, mirror_scalars=False,
                               heartbeat_seconds=None, **json.loads(sys.argv[6] if len(sys.argv) > 6 else "{}"))
    session.log(loss=1.0)
    session.step()
    session.close()
store = Path(store_path).read_bytes()  # the file through which rank 0 gave its ID, before the group is torn down
records = [json.loads(line) for line in Path(session._sink.path).read_text().splitlines() if line.strip()]
found = {"run_id": session.run.run_id, "source": session.run.source, "store_holds_it": sys.argv[5].encode() in store,
         "record_ids": sorted({r.get("run_id") for r in records}), "warnings": [str(w.message) for w in said],
         "next_step": session.next_step}
with open(out, "w") as file:
    json.dump(found, file)
dist.barrier()
dist.destroy_process_group()
"""


def _two_ranks(tmp_path, env, *extra):
    """Two gloo ranks run `_RANK_SCRIPT` in `tmp_path/work`; what each found, and the outputs of both."""
    script = tmp_path / "rank.py"
    script.write_text(_RANK_SCRIPT)
    env = {**env, "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo"}
    work = tmp_path / "work"
    work.mkdir()
    procs = [subprocess.Popen([sys.executable, str(script), str(rank), "2", str(tmp_path / "store"),
                               str(tmp_path / f"rank{rank}.json"), TAIL, *extra], cwd=work, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for rank in range(2)]
    logs = []
    try:
        for proc in procs:
            logs.append(proc.communicate(timeout=90)[0])
    except subprocess.TimeoutExpired:
        for proc in procs:
            proc.kill()
            proc.communicate()
        pytest.fail("a rank did not finish within 90 s")
    found = []
    for rank in range(2):
        result = tmp_path / f"rank{rank}.json"
        assert result.exists(), f"rank {rank} wrote nothing:\n{logs[rank][-3000:]}"
        found.append(json.loads(result.read_text()))
    return work, found, logs


def test_two_ranks_given_one_raw_id_from_the_environment_record_under_one_id_and_share_only_the_fitted_one(tmp_path):
    pytest.importorskip("torch")
    work, found, logs = _two_ranks(tmp_path, _env(MLFLOW_RUN_ID=PLANTED))
    fitted = "redacted-credential-992c7ff5"
    for rank, one in enumerate(found):
        assert (one["run_id"], one["source"], one["record_ids"]) == (fitted, "env", [fitted]), (rank, one)
        assert one["store_holds_it"] is False, (rank, one)
    assert len(found[0]["warnings"]) == 1 and "has the shape of a Hugging Face token" in found[0]["warnings"][0]
    assert found[1]["warnings"] == []  # rank 1 took rank 0's fitted ID, which needs no fitting
    assert sorted(p.name for p in (work / "tensorquill-out").iterdir()) == [
        f"{fitted}.rank0.end.json", f"{fitted}.rank0.jsonl", f"{fitted}.rank1.end.json", f"{fitted}.rank1.jsonl",
        f"{fitted}.rank1.settings.json", f"{fitted}.run.json"]
    assert _planted_anywhere(work, *logs, *(json.dumps(one) for one in found)) == []


def _server_binary() -> str | None:
    from tensorquill.judge import find_binary
    found = find_binary()
    return found if found and os.path.isfile(found) else None


_SESSION_SCRIPT = """
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
logged = []
sys.modules["wandb"] = SimpleNamespace(run=SimpleNamespace(id=sys.argv[2], name="plain-name", project="p"),
                                       log=lambda values, **kw: logged.append(repr((values, kw))))
import tensorquill
from tensorquill.flight import offset_path, read_offset

endpoint, results = sys.argv[1], Path(sys.argv[3])
model = nn.Linear(2, 2)
session = tensorquill.init(model, project="p", every=1, auto_step=False, heartbeat_seconds=0.2, endpoint=endpoint)
for _ in range(3):
    session.log(loss=1.0)
    session.step()
records_file = Path(session._sink.path)
deadline = time.monotonic() + 60
while read_offset(offset_path(records_file)) <= 0 and time.monotonic() < deadline:
    time.sleep(0.05)
time.sleep(0.5)  # a heartbeat or two
saved = session.state_dict()
session.close()
Path("tensorquill-out", "progress.json").write_text(json.dumps(saved))
resumed = tensorquill.init(model, project="p", every=1, auto_step=False, heartbeat_seconds=None,
                           resume_state={"tensorquill": saved})
resumed.log(loss=1.0)
resumed.step()
resumed.close()
again = tensorquill.init(model, run_id=saved["run_id"], project="p", every=1, auto_step=False,
                         heartbeat_seconds=None, resume_state={"tensorquill": saved})
again.close()


class Failing(tensorquill.JsonlSink):
    def write(self, records):
        if any(r.get("step") is not None and r["step"] >= 1 for r in records):
            raise OSError("the records disk is gone")
        super().write(records)


stopped = tensorquill.init(model, project="p", every=1, auto_step=False, heartbeat_seconds=None,
                           sink=Failing(Path("tensorquill-out", "own.jsonl")))
for _ in range(3):
    stopped.log(loss=1.0)
    stopped.step()
stopped.close()
results.write_text(json.dumps({"ids": [session.run.run_id, resumed.run.run_id, again.run.run_id,
                                       stopped.run.run_id], "next_step": resumed.next_step, "logged": logged,
                               "stop_notice": Path("tensorquill-out", "own.stop.json").exists()}))
"""


def test_the_raw_value_is_in_no_file_no_output_and_no_store_and_the_run_is_stored_under_the_replaced_id(tmp_path):
    pytest.importorskip("torch")
    try:
        import pyarrow.flight  # noqa: F401
    except ImportError:
        pytest.skip("needs the server binary and pyarrow")
    binary = _server_binary()
    if binary is None:
        pytest.skip("needs the server binary and pyarrow")
    script = tmp_path / "session.py"
    script.write_text(_SESSION_SCRIPT)
    work, store = tmp_path / "work", tmp_path / "store"
    work.mkdir()
    server = subprocess.Popen([binary, "--listen", "127.0.0.1:0", "--store", str(store), "--flush-steps", "1"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_env())
    try:
        line = server.stdout.readline()
        assert "listening on" in line, line
        endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"
        done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", str(script),
                               endpoint, "plain-wandb-run", str(tmp_path / "results.json")],
                              cwd=work, env=_env(MLFLOW_RUN_ID=PLANTED), capture_output=True, text=True, timeout=240)
    finally:
        if server.poll() is None:
            server.send_signal(signal.SIGTERM)
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(30)
        err, out = server.stderr.read(), server.stdout.read()
        server.stdout.close()
        server.stderr.close()
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads((tmp_path / "results.json").read_text())
    fitted = "redacted-credential-992c7ff5"
    assert results["ids"] == [fitted] * 4 and results["next_step"] == 4 and results["stop_notice"] is True
    assert "has the shape of a Hugging Face token" in done.stderr  # said through the log under -W error
    folder = work / "tensorquill-out"
    assert {f"{fitted}.rank0.jsonl", f"{fitted}.run.json", f"{fitted}.rank0.beat.json", "own.stop.json",
            "progress.json"} <= {p.name for p in folder.iterdir()}
    assert json.loads((folder / "progress.json").read_text())["run_id"] == fitted
    assert json.loads((folder / "own.stop.json").read_text())["run_id"] == fitted
    assert _planted_anywhere(tmp_path, done.stdout, done.stderr, err, out, json.dumps(results["logged"])) == []
    assert sorted(p.name for p in (store / "runs").iterdir()) == [fitted], err
    stored = tensorquill.load_records(store / "runs" / fitted)
    assert stored and {r["run_id"] for r in stored} == {fitted}


def test_two_raw_ids_of_a_credentials_shape_that_clean_to_one_text_record_under_two_ids(tmp_path, monkeypatch):
    nn = pytest.importorskip("torch").nn
    monkeypatch.chdir(tmp_path)
    for name in _SCRUBBED:
        monkeypatch.delenv(name, raising=False)
    ids = []
    for raw in (PLANTED, PLANTED_TOO):
        monkeypatch.setenv("MLFLOW_RUN_ID", raw)
        with pytest.warns(RuntimeWarning, match="has the shape of a Hugging Face token"):
            with tensorquill.init(nn.Linear(2, 2), project="p", heartbeat_seconds=None) as session:
                pass
        ids.append(session.run.run_id)
    assert ids == ["redacted-credential" + _suffix(PLANTED), "redacted-credential" + _suffix(PLANTED_TOO)]
    assert {f"{i}.rank0.jsonl" for i in ids} <= {p.name for p in (tmp_path / "tensorquill-out").iterdir()}
    assert _planted_anywhere(tmp_path, tails=(TAIL, TAIL_TOO)) == []


def test_a_report_is_named_from_its_run_id_through_the_sanitizer_and_conform_run_id(tmp_path):
    """The report names its files from its run ID through the sanitizer, then `conform_run_id`: an ID that holds a
    character a file name cannot hold now ends in the digits of that ID (`a/b` no longer gives `a-b`), and an ID of a
    credential's shape, which the sanitizer replaces by its mark, in the digits of the mark: two such runs still get
    one default name, and the second report is refused as existing unless `--overwrite` is given."""
    from tensorquill.evidence_report import _stem

    mark = manifest.sanitize_text(PLANTED)
    stems = {_stem({"run_id": raw}, tmp_path / "x.evidence.json", {}) for raw in (PLANTED, PLANTED_TOO, mark)}
    assert stems == {"redacted-credential" + _suffix(mark)} == {"redacted-credential-5b675aa8"}
    assert _stem({"run_id": "a/b"}, tmp_path / "x.evidence.json", {}) == "a-b-c14cddc0"
    assert _stem({"run_id": "plain-run"}, tmp_path / "x.evidence.json", {}) == "plain-run"


def test_a_resume_from_saved_progress_whose_run_id_the_cleaner_would_change_goes_on_under_the_replaced_id(
        tmp_path, monkeypatch):
    nn = pytest.importorskip("torch").nn
    monkeypatch.chdir(tmp_path)
    for name in _SCRUBBED:
        monkeypatch.delenv(name, raising=False)
    saved = {"tensorquill": {"version": 1, "run_id": PLANTED, "next_step": 3}}
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(nn.Linear(2, 2), project="p", every=1, auto_step=False, heartbeat_seconds=None,
                                   resume_state=saved)
        session.log(loss=1.0)
        session.step()
        session.close()
    assert (session.run.run_id, session.next_step) == ("redacted-credential" + _suffix(PLANTED), 4)
    assert not any("finetune_llama3" in str(w.message) for w in said)
    assert not [p for p in tmp_path.rglob("*") if "finetune_llama3" in p.name
                or (p.is_file() and b"finetune_llama3" in p.read_bytes())]


def test_a_resume_from_saved_progress_whose_run_id_needs_no_change_goes_on_under_it_with_no_warning(
        tmp_path, monkeypatch):
    """Saved progress that this TensorQuill wrote holds an ID that needs no change: it comes back as it is, with no
    warning, so such a resume is what it was."""
    nn = pytest.importorskip("torch").nn
    monkeypatch.chdir(tmp_path)
    for name in _SCRUBBED:
        monkeypatch.delenv(name, raising=False)
    for saved_id in ("run-7", "redacted-credential-992c7ff5"):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            session = tensorquill.init(nn.Linear(2, 2), project="p", every=1, auto_step=False,
                                       heartbeat_seconds=None, quiet=True,
                                       resume_state={"tensorquill": {"version": 1, "run_id": saved_id, "next_step": 3}})
            session.log(loss=1.0)
            session.step()
            session.close()
        assert (session.run.run_id, session.next_step) == (saved_id, 4)
        assert [str(w.message) for w in said if "run ID" in str(w.message)] == []


def test_two_ranks_resumed_from_saved_progress_whose_run_id_the_cleaner_would_change_share_only_the_replaced_one(
        tmp_path):
    """Each rank fits the saved ID before rank 0 shares it: the process group's store holds no planted tail, and
    both ranks go on under the one replaced ID."""
    pytest.importorskip("torch")
    saved = {"resume_state": {"tensorquill": {"version": 1, "run_id": PLANTED, "next_step": 3}}}
    work, found, logs = _two_ranks(tmp_path, _env(), json.dumps(saved))
    fitted = "redacted-credential-992c7ff5"
    for rank, one in enumerate(found):
        assert (one["run_id"], one["record_ids"], one["next_step"]) == (fitted, [fitted], 4), (rank, one)
        assert one["store_holds_it"] is False, (rank, one)
        assert [w for w in one["warnings"] if "run ID" in w] == [
            "saved progress gives a run ID that has the shape of a Hugging Face token (`hf_` and 17 or more letters, "
            "digits, `_` or `-`), beginning at character 1 of the ID (the first character is 1). TensorQuill does "
            f"not write it: the run is recorded under '{fitted}', the same on every rank and at every resume; the ID "
            "is not repeated here. Pass run_id= to choose the ID."], (rank, one)
    assert _planted_anywhere(work, *logs, *(json.dumps(one) for one in found)) == []


def test_a_launchers_id_is_replaced_where_it_is_resolved(monkeypatch):
    for name in _SCRUBBED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "max_token_len=2048")
    with pytest.warns(RuntimeWarning, match="the launcher's job ID gives a run ID that has the shape of an assignment"):
        found = tracker._resolve_here(0)
    assert found == ("redacted-credential" + _suffix("run-max_token_len=2048"), "launcher")
