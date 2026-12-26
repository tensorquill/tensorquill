"""A run's own names, given by the training script, are cleaned once where they enter the capture.

The model watches four modules besides an ordinary one, named by a signed URL, by two private paths that clean to
the same text, by a script string and by a Markdown link (torch's `add_module` refuses only a dot); the loss term is
named by a signed URL and a private path, and a scalar by a private path. At step 7 the four modules' input and the
loss term are not finite, so a `non_finite` incident names them. No surface written from the run may hold a secret
part (the invented signatures and the folder under `/Users/alice/`) byte for byte, and each surface that shows a
watched layer shows its cleaned name: the records file, the manifest, the evidence command's lines and its JSON, the
report's JSON and Markdown, the MCP replies as sent, and, with the real server (`serve --records`), the store's
`incidents.json`, its Parquet files and every HTTP answer the page reads for the run (`server/ui/js`).

The names are cleaned in the order they enter: the model's modules (`body`, the signed URL, the first private path,
the second, the script, the link), then its parameters, then the names of `layers=`. So the signed URL is recorded
as `https://ckpt-host/w`, the first private path as `<redacted:private_path>` and the second as
`<redacted:private_path> #2`, the number the readers' cleaned copy gives two names that would read alike.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from urllib.parse import quote

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill import capture as _capture  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src"
RUN = "named-run"
LAYER_URL = "https://ckpt-host/w?X-Amz-Signature=inventedSIGNATUREzz02"
LAYER_A = "/Users/alice/secret-layer"
LAYER_B = "/Users/alice/other-layer"
LAYER_SCRIPT = "<script>alert(1)</script>"
LAYER_MD = "[x](javascript:evil)"
HOSTILE = [LAYER_URL, LAYER_A, LAYER_B, LAYER_SCRIPT, LAYER_MD]
LOSS = "https://loss-host/l?X-Amz-Signature=inventedSIGNATUREzz03 /Users/alice/loss"
SCALAR = "/Users/alice/eval-score"
SECRETS = ("inventedSIGNATUREzz02", "inventedSIGNATUREzz03", "alice")
RECORDED = {"body": "body", LAYER_URL: "https://ckpt-host/w", LAYER_A: "<redacted:private_path>",
            LAYER_B: "<redacted:private_path> #2", LAYER_SCRIPT: LAYER_SCRIPT, LAYER_MD: LAYER_MD}
BAD, STEPS = 7, 12


class Net(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.body = nn.Linear(4, 1)
        self.side = list(names)
        for name in self.side:
            self.add_module(name, nn.Linear(4, 4))
        self.poison = 1.0

    def forward(self, x):
        for name in self.side:
            getattr(self, name)(x * self.poison)
        return self.body(x)


def _train(folder: Path, names=HOSTILE, loss_name=LOSS, scalar=SCALAR, sink=None) -> list[warnings.WarningMessage]:
    """The capture of `STEPS` steps in `folder`, the side modules and the loss not finite at `BAD`; the warnings it
    gave."""
    torch.manual_seed(5)
    model = Net(names)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    given = {"sink": sink} if sink is not None else {}
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(folder)
    try:
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=RUN, every=1, heartbeat_seconds=None, stack_seconds=None,
                                       layers=["body", *names], **given)
            for step in range(STEPS):
                opt.zero_grad()
                model.poison = float("nan") if step == BAD else 1.0
                x, y = torch.randn(4, 4), torch.randn(4, 1)
                loss = nn.functional.mse_loss(model(x), y)
                session.record_training_loss(loss * float("nan") if step == BAD else loss, loss_name=loss_name)
                session.log({scalar: float(step)})
                loss.backward()
                opt.step()
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    return list(said)


def _cli(folder: Path, *args: str) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "HOME": str(folder)}
    done = subprocess.run([sys.executable, "-B", "-m", "tensorquill", *args], cwd=folder, env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode in (0, 1), done.stderr
    return done


def _mcp(folder: Path) -> str:
    from tensorquill import mcp_protocol, mcp_server

    source = mcp_server.Source(folder)
    sent = []
    for number, tool in enumerate(("list_runs", "get_all_ranks_status", "list_incidents", "get_run_summary"), 1):
        line = json.dumps({"jsonrpc": "2.0", "id": number, "method": "tools/call",
                           "params": {"name": tool, "arguments": {}}}).encode() + b"\n"
        sent.append(mcp_protocol.handle_line(source, line).decode("utf-8"))
    return "\n".join(sent)


def _served(base: Path, records: Path) -> dict[str, str]:
    """The store's incidents.json, its Parquet files as bytes and as rows, and the page's HTTP answers for the run."""
    import pyarrow.parquet as pq
    from _judge_harness import Served, judged

    served = Served(base, records, base / "store")
    try:
        served.wait_for(lambda: judged(served.store, RUN, {0: STEPS - 1}), "the rank judged through its last step")
        found: dict[str, str] = {}
        rank = served.store / "runs" / RUN / "rank=0"
        found["store incidents.json"] = (rank / "incidents.json").read_text(encoding="utf-8")
        parts = sorted(served.store.rglob("*.parquet"))
        assert parts
        found["store parquet bytes"] = b"".join(p.read_bytes() for p in parts).decode("latin-1")
        found["store parquet rows"] = json.dumps([pq.read_table(p).to_pylist() for p in parts], default=str,
                                                 ensure_ascii=False)
        code, listed = served.get(f"/v1/runs/{RUN}/incidents")
        layer = next(i["layers"][0] for i in listed["incidents"] if i.get("layers"))
        series = f"/v1/runs/{RUN}/ranks/0/series?from_step=0&to_step={STEPS}&points=1000&kind="
        for path in ("/v1/status", "/v1/runs?limit=1000", f"/v1/runs/{RUN}", f"/v1/runs/{RUN}/status",
                     f"/v1/runs/{RUN}/incidents", f"/v1/runs/{RUN}/ranks?limit=100", f"/v1/runs/{RUN}/ranks/0/report",
                     f"/v1/runs/{RUN}/ranks/0/rows?page_size=1",
                     f"/v1/runs/{RUN}/ranks/0/rows?columns=scalars&page_size=1&from_step={BAD}&to_step={BAD + 1}",
                     series + "grad_norm", series + "layer&name=" + quote(layer + ".abs_max", safe="")):
            code, body = served.get(path)
            assert code == 200, (path, body)
            found[f"http {path}"] = json.dumps([code, body], ensure_ascii=False)
        return found
    finally:
        assert served.stop() == 0, served.said()


@pytest.fixture(scope="module")
def surfaces(tmp_path_factory):
    folder = tmp_path_factory.mktemp("named")
    records = folder / "records"
    records.mkdir()
    said = _train(records)
    [path] = sorted(records.glob(f"{RUN}.rank0.jsonl*"))
    found = {"records file": path.read_bytes().decode("utf-8")}
    found["manifest"] = "\n".join(p.read_text(encoding="utf-8") for p in sorted(records.glob("*.run.json")))
    printed = _cli(folder, str(records), "--rank", "all", "--guidance", "-o", str(folder / "cli.json"))
    found["evidence command lines"] = printed.stdout + printed.stderr
    found["evidence command json"] = (folder / "cli.json").read_text(encoding="utf-8")
    _cli(folder, "report", str(path), "-o", str(folder / "rep"))
    found["report json"] = (folder / "rep.report.json").read_text(encoding="utf-8")
    found["report markdown"] = (folder / "rep.report.md").read_text(encoding="utf-8")
    found["mcp replies"] = _mcp(records)
    return {"folder": folder, "records": records, "path": path, "said": said, "found": found}


SURFACES = ["records file", "manifest", "evidence command lines", "evidence command json", "report json",
            "report markdown", "mcp replies"]


@pytest.mark.parametrize("surface", SURFACES)
def test_no_secret_part_of_a_name_stands_on_a_surface_and_the_cleaned_name_does(surfaces, surface):
    text = surfaces["found"][surface]
    assert {secret: text.count(secret) for secret in SECRETS} == dict.fromkeys(SECRETS, 0)
    assert "https://ckpt-host/w" in text or surface in ("report json", "report markdown")
    if surface not in ("report json", "report markdown"):
        assert "<redacted:private_path>" in text


def test_the_store_and_every_answer_the_page_reads_hold_no_secret_part_and_the_cleaned_names(surfaces, tmp_path):
    pytest.importorskip("pyarrow")
    from _judge_harness import HAS_BINARY

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    found = _served(tmp_path, surfaces["records"])
    assert {where: [s for s in SECRETS if s in text] for where, text in found.items()} == {where: [] for where in found}
    for where in ("store incidents.json", f"http /v1/runs/{RUN}/incidents", f"http /v1/runs/{RUN}/ranks/0/report"):
        assert "https://ckpt-host/w" in found[where] and "<redacted:private_path> #2" in found[where], where


def test_the_records_and_the_manifest_know_each_layer_by_one_recorded_name_and_two_alike_stay_two(surfaces):
    records = [json.loads(line) for line in surfaces["path"].read_text(encoding="utf-8").splitlines() if line]
    steps = [r for r in records if r.get("seq") is None and isinstance(r.get("layers"), dict)]
    assert steps and all(set(r["layers"]) == set(RECORDED.values()) for r in steps)
    [manifest] = [json.loads(p.read_text(encoding="utf-8")) for p in surfaces["records"].glob("*.run.json")]
    assert manifest["capture"]["layers"] == [RECORDED[name] for name in ["body", *HOSTILE]]
    bad = [r for r in records if r.get("step") == BAD and r.get("seq") is None]
    assert bad[0]["training_loss"]["name"] == "<redacted:unparseable_uri> #3"
    assert all(SCALAR not in json.dumps(r) for r in records)


def test_one_warning_counts_the_names_changed_and_names_none_of_the_removed_text(surfaces):
    ours = [w for w in surfaces["said"] if "in a cleaned form" in str(w.message)]
    assert len(ours) == 1
    text = str(ours[0].message)
    assert text.startswith("TensorQuill records ") and not any(s in text for s in SECRETS)
    assert ours[0].filename == __file__


def test_capture_with_names_to_clean_does_not_raise_under_warnings_as_errors(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = Net([LAYER_A])
        session = tensorquill.init(model, run_id=RUN, every=1, sink=tensorquill.MemorySink(), auto_step=False,
                                   heartbeat_seconds=None, stack_seconds=None, layers=[LAYER_A])
        loss = model(torch.ones(2, 4)).sum()
        session.record_training_loss(loss, loss_name=LOSS)
        loss.backward()
        session.step()
        session.close()


def test_a_run_whose_names_need_no_cleaning_is_written_as_the_writer_made_it(tmp_path, monkeypatch):
    """Ordinary names: every block the writer makes reaches the sink as the very list of records it made."""
    made, written = [], []
    decode = _capture.Session._decode

    def keep(self, block):
        made.append(decode(self, block))
        return made[-1]

    class Sink:
        def write(self, records):
            written.append(records)

        def close(self):
            pass

    monkeypatch.setattr(_capture.Session, "_decode", keep)
    said = _train(tmp_path, names=["side_a", "side_b"], loss_name="train/loss", scalar="eval/score", sink=Sink())
    assert made and len(made) == len(written) and all(a is b for a, b in zip(made, written))
    assert not [w for w in said if "in a cleaned form" in str(w.message)]


def test_the_user_s_selection_matches_the_module_s_real_name(tmp_path):
    sink = tensorquill.MemorySink()
    model = Net([LAYER_A, LAYER_B])
    with pytest.warns(RuntimeWarning, match="in a cleaned form"):
        session = tensorquill.init(model, run_id=RUN, every=1, sink=sink, heartbeat_seconds=None,
                                   stack_seconds=None, layers=[LAYER_B], auto_step=False)
    model(torch.ones(2, 4)).sum().backward()
    session.step()
    session.close()
    [record] = [r for r in sink.records if r.get("seq") is None]
    assert list(record["layers"]) == ["<redacted:private_path> #2"]


def test_the_reason_of_a_declared_frozen_change_is_recorded_cleaned():
    """`rebaseline_frozen` takes free text that the next weight check's record carries (`declared: <reason>`), here
    after the first baseline, at step 2."""
    sink = tensorquill.MemorySink()
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    model[0].weight.requires_grad_(False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    session = tensorquill.init(model, run_id=RUN, every=1, sink=sink, heartbeat_seconds=None, stack_seconds=None,
                               frozen_check=True, weights=1)
    for step in range(6):
        if step == 2:
            with pytest.warns(RuntimeWarning, match="in a cleaned form"):
                session.rebaseline_frozen("merged from /Users/alice/adapter")
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()
    session.close()
    text = json.dumps(sink.records)
    assert "alice" not in text and "declared: <redacted:private_path>" in text


def test_the_warning_sentence_counts_its_names():
    from tensorquill import capture_names

    assert capture_names.warning(1) == (
        "TensorQuill records 1 name of this run in a cleaned form, because it held a private path or a credential: "
        "the records, the manifest and every reader show only the cleaned name.")
    assert capture_names.warning(3) == (
        "TensorQuill records 3 names of this run in a cleaned form, because they held a private path or a credential: "
        "the records, the manifest and every reader show only the cleaned names, and two names that clean alike are "
        "numbered (\" #2\").")


URL_C = "https://ckpt-host/w?X-Amz-Signature=inventedSIGNATUREzz04"
URL_D = "https://ckpt-host/w?X-Amz-Signature=inventedSIGNATUREzz05"


@pytest.mark.parametrize("names, recorded", [
    ([URL_C, URL_D], ["https://ckpt-host/w", "<redacted:unparseable_uri>"]),
    ([LAYER_A, LAYER_B], ["<redacted:private_path>", "<redacted:private_path> #2"]),
    (["extra", URL_C, LAYER_A], ["extra", "https://ckpt-host/w", "<redacted:private_path>"]),
], ids=["two urls alike", "two paths alike", "a url and a path beside an ordinary name"])
def test_the_manifest_lists_every_layer_as_the_records_hold_it(tmp_path, names, recorded):
    """The manifest's own cleaning, unchanged, leaves every recorded name as the records hold it: a second URL that
    cleans like the first is recorded as what the cleaning makes of a numbered URL."""
    torch.manual_seed(5)
    model = Net(names)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(tmp_path)
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=RUN, every=1, heartbeat_seconds=None, stack_seconds=None,
                                       layers=["body", *names])
            for _ in range(3):
                opt.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                opt.step()
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = tmp_path.glob(f"{RUN}.rank0.jsonl")
    [manifest_path] = tmp_path.glob("*.run.json")
    held, listed = path.read_bytes(), manifest_path.read_bytes()
    steps = [r for r in map(json.loads, held.decode("utf-8").splitlines()) if r.get("seq") is None and r.get("layers")]
    assert steps and all(list(r["layers"]) == ["body", *recorded] for r in steps)
    assert json.loads(listed)["capture"]["layers"] == ["body", *recorded]
    for name in ["body", *recorded]:
        assert json.dumps(name).encode() in held and json.dumps(name).encode() in listed, name
    assert not [s for s in (*SECRETS, "zz04", "zz05") for text in (held, listed) if s.encode() in text]


DOOR = r"""
import sys, torch, tensorquill
from torch import nn
door = sys.argv[1]
NAME = "/Users/alice/door-name"
torch.manual_seed(5)
model = nn.Sequential()
model.add_module("first", nn.Linear(4, 4))
model.add_module(NAME if door == "init" else "second", nn.Linear(4, 1))
model.first.weight.requires_grad_(False)
opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3)
session = tensorquill.init(model, run_id="door-run", every=1, heartbeat_seconds=None, stack_seconds=None,
                           frozen_check=True, weights=1)
for step in range(8):
    opt.zero_grad()
    loss = model(torch.ones(2, 4)).sum()
    if step == 3 and door == "loss":
        session.record_training_loss(loss, loss_name=NAME)
    if step == 3 and door == "frozen":
        session.rebaseline_frozen("merged from " + NAME)
    if step == 3 and door == "scalar":
        session.log({NAME: 1.0})
    loss.backward()
    opt.step()
session.close()
print("ran to the end")
"""


@pytest.mark.parametrize("door, cleaned", [
    ("init", '"<redacted:private_path>":{'),
    ("loss", '"name":"<redacted:private_path>"'),
    ("frozen", '"declared: <redacted:private_path>"'),
    ("scalar", '"<redacted:private_path>":1.0'),
])
def test_under_warnings_as_errors_each_door_records_on_to_the_end(tmp_path, door, cleaned):
    """In a child started with `python -W error`, a name changed at each place one enters (`init`, the loss call, the
    frozen call, a scalar's name, which the writer thread meets first) stops nothing: training runs to its end, the
    steps after the change are recorded, the file closes with its end marker, the cleaned name stands, and the warning
    is logged once in place of being raised."""
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TENSORQUILL_DIR": str(tmp_path)}
    done = subprocess.run([sys.executable, "-B", "-W", "error", "-c", DOOR, door], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and "ran to the end" in done.stdout, done.stderr
    [path] = tmp_path.glob("door-run.rank0.jsonl")
    assert list(tmp_path.glob("door-run.rank0*.end.json")), sorted(p.name for p in tmp_path.iterdir())
    text = path.read_text(encoding="utf-8")
    steps = sorted({r["step"] for r in map(json.loads, text.splitlines()) if r.get("seq") is None and "step" in r})
    assert steps == list(range(8))
    assert cleaned in text and "alice" not in text
    assert done.stderr.count("in a cleaned form") == 1 and "alice" not in done.stderr



class Pair(nn.Module):
    """Modules named `names`, in that order; the one named `bad` is fed NaN at `BAD`."""

    def __init__(self, names, bad):
        super().__init__()
        self.body = nn.Linear(4, 1)
        self.order = list(names)
        self.bad = bad
        for name in self.order:
            self.add_module(name, nn.Linear(4, 4))
        self.step = 0

    def forward(self, x):
        for name in self.order:
            getattr(self, name)(x * (float("nan") if name == self.bad and self.step == BAD else 1.0))
        return self.body(x)


def _run_capture(folder: Path, model, *, run=RUN, steps=STEPS, each=None, **options) -> tuple[list[dict], dict, Path]:
    """A capture of `steps` steps written to `folder`: its records, its manifest ({} with none) and its records file;
    `each(session, step, loss)` is called at each step before the backward."""
    torch.manual_seed(5)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(folder)
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            session = tensorquill.init(model, **{"run_id": run, "every": 1, "heartbeat_seconds": None,
                                                 "stack_seconds": None, **options})
            for step in range(steps):
                model.step = step
                opt.zero_grad()
                loss = model(torch.ones(2, 4)).sum()
                if each is not None:
                    each(session, step, loss)
                loss.backward()
                opt.step()
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = folder.glob(f"{run}.rank*.jsonl")
    manifests = list(folder.glob("*.run.json"))
    manifest = json.loads(manifests[0].read_text(encoding="utf-8")) if manifests else {}
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line], manifest, path


def _step(records, step):
    [record] = [r for r in records if r.get("step") == step and r.get("seq") is None and "layers" in r]
    return record


def _non_finite(layer: dict) -> bool:
    """A layer row with a value that is not finite (the records file writes one as a string)."""
    return any(v in ("nan", "inf", "-inf") or (isinstance(v, float) and v != v) for v in layer.values())


@pytest.mark.parametrize("names, bad, rows", [
    (["https://h/w?X-Amz-Signature=inventedSIGNATUREzz06", "https://h/w"],
     "https://h/w?X-Amz-Signature=inventedSIGNATUREzz06",
     {"<redacted:unparseable_uri>": True, "https://h/w": False}),
    (["/Users/alice/a", "/Users/alice/b", "<redacted:private_path> #2"], "/Users/alice/b",
     {"<redacted:private_path>": False, "<redacted:private_path> #3": True, "<redacted:private_path> #2": False}),
], ids=["a url then the same url without its query", "two paths then the script's own numbered mark"])
def test_a_name_that_reads_like_a_cleaned_one_keeps_its_own_row_and_the_incident_stays(tmp_path, names, bad, rows):
    """A name the cleaning leaves keeps its bytes; the cleaned name that would read like it is recorded apart, so the
    module fed NaN keeps its own row and its incident."""
    records, manifest, path = _run_capture(tmp_path, Pair(names, bad), layers=["body", *names])
    held = _step(records, BAD)["layers"]
    assert set(held) == {"body", *rows}
    assert {name: _non_finite(held[name]) for name in rows} == rows
    assert manifest["capture"]["layers"] == ["body", *[name for name in held if name != "body"]]
    evidence = tensorquill.build_evidence(path)
    found = [i for i in evidence["incidents"] if i["kind"] == "non_finite"]
    flagged = [name for name, nan in rows.items() if nan]
    assert found and any(flagged[0] in json.dumps(i) for i in found), evidence["incidents"]
    assert "alice" not in path.read_text(encoding="utf-8") and "zz06" not in path.read_text(encoding="utf-8")


def test_a_late_name_that_reads_like_a_cleaned_one_is_numbered_and_keeps_its_own_incident(tmp_path):
    """A loss term named as the script's own mark, after a module whose path was cleaned to that mark: the loss term
    is numbered after the module and its two parameters (`#2`, `#3`), its NaN stays its own, and the module's row
    stays finite."""
    def each(session, step, loss):
        session.record_training_loss(loss * float("nan") if step == BAD else loss, loss_name="<redacted:private_path>")
        session.log({"https://h/w": float(step)})

    names = ["/Users/alice/a", "https://h/w?X-Amz-Signature=inventedSIGNATUREzz08"]
    records, _, path = _run_capture(tmp_path, Pair(names, None), each=each, layers=["body", *names])
    bad = _step(records, BAD)
    assert set(bad["layers"]) == {"body", "<redacted:private_path>", "https://h/w"}
    assert not any(_non_finite(layer) for layer in bad["layers"].values())
    assert bad["training_loss"]["name"] == "<redacted:private_path> #4"
    assert [k for k in _step(records, 3)["scalars"] if "h/w" in k or "unparseable" in k] == [
        "<redacted:unparseable_uri> #3"]
    found = [i for i in tensorquill.build_evidence(path)["incidents"] if i["kind"] == "non_finite"]
    assert found and all("<redacted:private_path> #4" in json.dumps(i) for i in found), found


def test_every_recorded_name_is_one_the_cleaning_leaves_and_no_two_given_names_share_one(tmp_path):
    from tensorquill import manifest as _manifest

    urls = [f"https://ckpt-host/w?X-Amz-Signature=inventedSIGNATUREzz1{i}" for i in range(3)]
    paths = [f"/Users/alice/layer-{i}" for i in range(3)]
    names = [*urls, *paths, "https://ckpt-host/w", "plain"]

    def each(session, step, loss):
        session.record_training_loss(loss, loss_name="/Users/alice/loss")
        session.log({"/Users/alice/s1": 1.0, "/Users/alice/s2": 2.0, "<redacted:private_path>": 3.0})

    records, manifest, _ = _run_capture(tmp_path, Pair(names, None), steps=3, each=each, layers=["body", *names])
    layers = list(_step(records, 2)["layers"])
    scalars = list(_step(records, 2)["scalars"])
    recorded = [*layers, *scalars, _step(records, 2)["training_loss"]["name"], *manifest["capture"]["layers"]]
    assert all(_manifest.sanitize_text(name) == name for name in recorded), recorded
    assert len(layers) == len(set(layers)) == len(names) + 1 and len(scalars) == len(set(scalars))
    assert manifest["capture"]["layers"] == layers
    assert "https://ckpt-host/w" in layers and "plain" in layers


def test_an_ordinary_name_that_holds_a_cleaned_name_is_written_byte_for_byte(tmp_path):
    def each(session, step, loss):
        session.record_training_loss(loss, loss_name="/data/imagenet")
        session.log({"train/data/imagenet_acc": 0.5, "/data/imagenet": 1.0})

    names = ["val/data/imagenet"]
    records, manifest, path = _run_capture(tmp_path, Pair(names, None), steps=3, each=each, layers=["body", *names])
    record = _step(records, 2)
    assert set(record["layers"]) == {"body", "val/data/imagenet"}
    assert manifest["capture"]["layers"] == ["body", "val/data/imagenet"]
    assert set(record["scalars"]) >= {"train/data/imagenet_acc", "<redacted:private_path>"}
    assert record["training_loss"]["name"] == "<redacted:private_path>"
    held = path.read_text(encoding="utf-8")
    assert '"val/data/imagenet"' in held and '"train/data/imagenet_acc"' in held


RANK_ONE = r"""
import sys, torch, tensorquill
from torch import nn
model = nn.Sequential()
model.add_module("/Users/alice/rank-layer", nn.Linear(4, 1))
opt = torch.optim.SGD(model.parameters(), lr=1e-3)
session = tensorquill.init(model, run_id="ranked", every=1, heartbeat_seconds=None, stack_seconds=None)
for step in range(3):
    opt.zero_grad()
    model(torch.ones(2, 4)).sum().backward()
    opt.step()
session.close()
"""


def test_a_rank_that_writes_no_manifest_records_the_names_given_at_init_cleaned(tmp_path):
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TENSORQUILL_DIR": str(tmp_path),
           "RANK": "1", "WORLD_SIZE": "2"}
    done = subprocess.run([sys.executable, "-B", "-c", RANK_ONE], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert not list(tmp_path.glob("*.run.json"))
    [path] = tmp_path.glob("ranked.rank1.jsonl")
    text = path.read_text(encoding="utf-8")
    assert '"<redacted:private_path>":{' in text and "alice" not in text


def test_a_phase_named_by_a_secret_is_written_cleaned_to_the_beat_file_the_end_marker_and_the_records(tmp_path):
    phase = "/Users/alice/phase?X-Amz-Signature=inventedSIGNATUREzz07"
    beats = []

    def each(session, step, loss):
        if step == 2:
            with session.phase(phase):
                assert session.current_phase == phase
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    found = list(tmp_path.glob("*.beat.json"))
                    if found and "redacted" in found[0].read_text(encoding="utf-8"):
                        break
                    time.sleep(0.05)
                beats.extend(p.read_bytes() for p in tmp_path.glob("*.beat.json"))

    _run_capture(tmp_path, Pair([], None), steps=4, each=each, heartbeat_seconds=0.2)
    assert beats and all(b"alice" not in b and b"zz07" not in b for b in beats) and b"<redacted:" in beats[0]
    for written in tmp_path.iterdir():
        assert b"alice" not in written.read_bytes() and b"zz07" not in written.read_bytes(), written.name


class Gate(nn.Module):
    """Not the router class the registry entry below reads."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 3)

    def forward(self, x):
        return self.proj(x)


@pytest.mark.parametrize("where, present", [
    ("/Users/alice/gate", True),
    ("https://h/g?X-Amz-Signature=inventedSIGNATUREzz20", True),
    ("/Users/alice/missing-gate", False),
], ids=["a private path", "a signed url", "no module where the entry puts one"])
def test_a_router_the_registry_refuses_is_named_cleaned_in_every_reason(tmp_path, where, present):
    """`routers="auto"` with an entry whose layout puts a router at `where`: the module there is not the class the
    entry reads (or there is none), so the router is refused, and its reason names the module by its recorded name."""
    from tensorquill import router_registry as registry

    class Routed(nn.Module):
        experts, k = 3, 2

        def __init__(self):
            super().__init__()
            self.body = nn.Linear(4, 1)
            if present:
                self.add_module(where, Gate())

        def forward(self, x):
            if present:
                getattr(self, where)(x)
            return self.body(x)

    layout = registry.Layout(where, registry.qualified(nn.Embedding), registry.INDICES, "test", indices=2, logits=3)
    entry = registry.Entry("local", {registry.qualified(Routed): ""}, "experts", "k", lambda source: [0], "one gate",
                           [layout], source=None)
    records, _, path = _run_capture(tmp_path, Routed(), steps=3, routers="auto", router_readers=[entry])
    refused = [r["moe_refused"] for r in records if "moe_refused" in r]
    assert refused and all("alice" not in json.dumps(r) and "zz20" not in json.dumps(r) for r in refused), refused
    from tensorquill import manifest as _manifest

    assert _manifest.sanitize_text(where) in json.dumps(refused)
    _cli(tmp_path, str(path), "-o", str(tmp_path / "evidence.json"))
    text = (tmp_path / "evidence.json").read_text(encoding="utf-8")
    assert "alice" not in text and "zz20" not in text


def test_two_attention_calls_in_one_block_named_by_a_secret_are_two_recorded_labels(tmp_path):
    """Two blocks whose forward calls attention twice give the probe two rows each, the second labelled after the
    first: all four labels are recorded names (left as they are by the cleaning), differ, and hold no secret part."""
    import torch.nn.functional as F
    from tensorquill import manifest as _manifest

    where = "/Users/alice/blocks"

    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(16, 16)

        def forward(self, x):
            b, t, _ = x.shape
            q = self.q(x).view(b, t, 4, 4).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, q, q, is_causal=True)
            a = F.scaled_dot_product_attention(a, a, a, is_causal=True)
            return x + a.transpose(1, 2).reshape(b, t, -1)

    class Lm(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 16)
            self.add_module(where, nn.ModuleList([Twice(), Twice()]))
            self.head = nn.Linear(16, 32)

        def forward(self, ids):
            x = self.embed(ids)
            for block in self._modules[where]:
                x = block(x)
            return self.head(x)

    torch.manual_seed(0)
    model = Lm()
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, every=2, probe=torch.zeros(2, 8, dtype=torch.long),
                                   probe_every=2, probe_head="head", heartbeat_seconds=None, stack_seconds=None)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in range(4):
            model(torch.randint(0, 32, (2, 8))).float().pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
        session.close()
    probed = [r["probe"] for r in sink.records if "probe" in r]
    labels = [list(p["attention"]) for p in probed]
    assert labels and all(len(found) == 4 and len(set(found)) == 4 for found in labels), labels
    assert all(_manifest.sanitize_text(label) == label for found in labels for label in found), labels
    assert "alice" not in json.dumps(probed), labels


LOSS_A = "/Users/alice/loss-a"
LOSS_B = "/Users/alice/loss-b"
CLEANED = "<redacted:private_path>"


def _plain():
    return nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))


def _loss_names(records):
    """Each step record's loss term name and the key its value is mirrored under (None without one)."""
    seen = []
    for record in records:
        if record.get("seq") is not None or "training_loss" not in record:
            continue
        name = record["training_loss"]["name"]
        value = record["training_loss"]["value"]
        mirrored = [key for key, item in record.get("scalars", {}).items() if item == value]
        seen.append((record["step"], name, mirrored))
    return seen


def test_a_loss_term_logged_from_the_first_step_has_one_recorded_name_and_an_incident_names_it_once(tmp_path):
    """A loss term named by a private path, logged with log=True from the first step: its name and the key of its
    value are one recorded name on every record, with no number when nothing else cleans alike; the loss going
    non-finite at one step gives an incident that names it once."""

    def each(session, step, loss):
        value = loss * 0 + (float("nan") if step == BAD else 1.0 + step)
        session.record_training_loss(value, loss_name=LOSS_A, log=True)

    records, _, path = _run_capture(tmp_path, _plain(), each=each)
    seen = _loss_names(records)
    assert len(seen) == STEPS
    assert {name for _, name, _ in seen} == {CLEANED}
    assert all(mirrored == [CLEANED] for step, _, mirrored in seen if step != BAD)
    assert all(CLEANED in record.get("scalars", {}) for record in records if "training_loss" in record)
    out = tmp_path / "evidence.json"
    _cli(tmp_path, str(path), "-o", str(out))
    text = out.read_text(encoding="utf-8")
    assert "alice" not in text and CLEANED in text
    assert f"{CLEANED} #" not in text


def test_a_loss_term_logged_only_from_a_later_step_keeps_one_name_on_every_record(tmp_path):
    """log=False for the first 20 steps and log=True after: one name on all 60 records."""

    def each(session, step, loss):
        session.record_training_loss(loss * 0 + 1.0, loss_name=LOSS_A, log=step >= 20)

    records, _, _ = _run_capture(tmp_path, _plain(), steps=60, each=each)
    seen = _loss_names(records)
    assert len(seen) == 60 and {name for _, name, _ in seen} == {CLEANED}
    assert all(mirrored == [CLEANED] for step, _, mirrored in seen if step >= 20)
    assert all(mirrored == [] for step, _, mirrored in seen if step < 20)


def test_two_loss_terms_that_clean_alike_keep_two_names_each_constant(tmp_path):
    """Two loss terms whose given names differ and clean alike, both logged: two recorded names, each the same on
    every record of its term, and each value mirrored under its own term's name."""

    def each(session, step, loss):
        given = LOSS_A if step % 2 == 0 else LOSS_B
        session.record_training_loss(loss * 0 + 10.0 + step, loss_name=given, log=True)

    records, _, _ = _run_capture(tmp_path, _plain(), each=each)
    seen = _loss_names(records)
    by_term = {0: set(), 1: set()}
    for step, name, mirrored in seen:
        by_term[step % 2].add(name)
        assert mirrored == [name]
    assert by_term == {0: {CLEANED}, 1: {f"{CLEANED} #2"}}


def test_a_scalar_the_script_names_like_the_loss_terms_recorded_name_stays_apart_and_one_of_the_same_name_shares(
        tmp_path):
    """A scalar the script itself names with the text of the loss term's recorded name is kept apart from the loss
    term; a scalar of the loss term's own given name shares its key, and its value stands there, as without the
    cleaning (the base writes the scalar's value over the loss term's under the shared key)."""

    def apart(session, step, loss):
        session.record_training_loss(loss * 0 + 3.0, loss_name=LOSS_A, log=True)
        session.log({CLEANED: 5.0})

    records, _, _ = _run_capture(tmp_path / "apart", _plain(), each=apart)
    for record in (r for r in records if "training_loss" in r):
        assert record["training_loss"]["name"] == CLEANED
        assert record["scalars"] == {CLEANED: 3.0, f"{CLEANED} #2": 5.0}

    def shared(session, step, loss):
        session.record_training_loss(loss * 0 + 3.0, loss_name=LOSS_A, log=True)
        session.log({LOSS_A: 5.0})

    records, _, _ = _run_capture(tmp_path / "shared", _plain(), each=shared)
    for record in (r for r in records if "training_loss" in r):
        assert record["training_loss"]["name"] == CLEANED
        assert record["scalars"] == {CLEANED: 5.0}


POOL = ["/Users/alice/a", "/Users/alice/b", "/Users/bob/c", "https://h/w?X-Amz-Signature=inventedSIGNATUREzz40",
        CLEANED, f"{CLEANED} #2", "plain-name"]


class Named(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.body = nn.Linear(4, 1)
        self.side = list(names)
        for name in self.side:
            self.add_module(name, nn.Linear(4, 4))

    def forward(self, x):
        for name in self.side:
            getattr(self, name)(x)
        return self.body(x)


@pytest.mark.parametrize("seed", range(12))
def test_over_drawn_schedules_each_given_name_has_one_recorded_name_and_none_is_shared(tmp_path, seed):
    """Names from a pool that clean alike, each entering by a door drawn at random (a module at the start, a scalar
    of log() from a drawn step, the loss term with log on, off or switched on at a drawn step, the phase): over the
    run's records each given name stands under one recorded name, and two given names never under one. A scalar's
    value and the loss term's value say which given name a key stands for."""
    import random

    draw = random.Random(seed)
    modules = draw.sample(POOL, draw.randint(0, 3))
    rest = [name for name in POOL if name not in modules] + draw.sample(modules, min(1, len(modules)))
    scalars = {name: draw.randrange(STEPS) for name in draw.sample(rest, draw.randint(1, len(rest)))}
    loss = draw.choice(POOL)
    loss_from = draw.choice([0, None, draw.randrange(1, STEPS)])
    phase = draw.choice(POOL)
    values = {name: float(100 + i) for i, name in enumerate(POOL)}

    def each(session, step, value):
        if step == 3:
            with session.phase(phase):
                pass
        session.record_training_loss(value * 0 + values[loss], loss_name=loss,
                                     log=loss_from is not None and step >= loss_from)
        session.log({name: values[name] for name, first in scalars.items() if first <= step} or {"plain-name": 106.0})

    records, manifest, _ = _run_capture(tmp_path, Named(modules), each=each)
    recorded: dict[str, set[str]] = {}
    for record in records:
        for key, item in record.get("scalars", {}).items():
            given = next(name for name, value in values.items() if value == item)
            recorded.setdefault(given, set()).add(key)
        if "training_loss" in record:
            recorded.setdefault(loss, set()).add(record["training_loss"]["name"])
    assert all(len(keys) == 1 for keys in recorded.values()), recorded
    owners = [next(iter(keys)) for keys in recorded.values()]
    assert len(owners) == len(set(owners)), recorded
    layers = {name for record in records if "layers" in record for name in record["layers"]} - {"body"}
    assert len(layers) == len(modules), (layers, modules)
    for given, keys in recorded.items():
        assert (next(iter(keys)) in layers) == (given in modules), (given, keys, layers)
    owners += [name for name in layers if name not in owners]
    from tensorquill.capture_names import settled

    assert all(settled(name) == name for name in owners)


def test_ordinary_names_with_a_logged_loss_term_go_to_the_sink_as_they_were_made(tmp_path):
    """With names that need no cleaning, a logged loss term and a scalar: the loss name and the keys are the given
    names, and the table changed nothing, so the writer hands the sink the records it made."""

    def each(session, step, loss):
        session.record_training_loss(loss * 0 + 2.0, loss_name="train/loss", log=True)
        session.log({"eval/score": 1.0})

    records, _, _ = _run_capture(tmp_path, _plain(), each=each)
    for record in (r for r in records if "training_loss" in r):
        assert record["training_loss"]["name"] == "train/loss"
        assert record["scalars"] == {"train/loss": 2.0, "eval/score": 1.0}
