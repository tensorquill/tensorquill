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
        "numbered (\" #2\"); a checkpoint's names are numbered among themselves.")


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
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which `-W error` would turn
    # into a failed import before TensorQuill runs. Only that message is let through; every other warning is an error.
    done = subprocess.run([sys.executable, "-B", "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", DOOR,
                           door], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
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


CK_RUN = "ck-run"
CK = {"other": "/Users/alice/extra", "inner": "/Users/alice/inner", "opt": "/Users/alice/opt-a",
      "opt_url": "https://h/o?X-Amz-Signature=inventedSIGNATUREzz50", "data": "dataloader /Users/alice/dl",
      "rng": "rng_/Users/alice/r", "weight": "/Users/alice/extra-weight", "note": "/Users/alice/note"}
CK_PLAIN = {"other": "k-extra", "inner": "k-inner", "opt": "k-opt-a", "opt_url": "k-opt-b", "data": "dataloader k-dl",
            "rng": "rng_k-r", "weight": "k-extra-weight", "note": "k-note"}
CK_SECRETS = ("alice", "zz50", "zz51")


class TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 4)
        self.head = nn.Linear(4, 1)

    def forward(self, x):
        return self.head(self.body(x))


def _ck_state(model, opts, step, names):
    weights = dict(model.state_dict())
    weights[names["weight"]] = torch.zeros(2)
    return {"model": weights, names["opt"]: opts[0].state_dict(), names["opt_url"]: opts[1].state_dict(),
            "scheduler": {"last_epoch": step, "_step_count": step + 1, "_last_lr": [1e-3]},
            names["other"]: 1.5, "trainer": {names["inner"]: "x", "step": step + 1}, "global_step": step + 1,
            names["data"]: {"samples_seen": 8 * (step + 1)}, names["rng"]: {"python": 1}}


FIRST_SECRET = {"/Users/alice/first-scalar": 1.0, "https://h/q?X-Amz-Signature=inventedSIGNATUREzz51": 2.0,
                "/Users/alice/again": 3.0, "/Users/alice/third": 4.0}
FIRST_PLAIN = {"k-first-scalar": 1.0, "k-q": 2.0, "k-again": 3.0, "k-third": 4.0}


def _ck_attempts(folder: Path, names, *, other_first=None, keep_optimizer=True, extra=None):
    """Two attempts of one run: the first trains 4 steps and saves `names`' state (and a hand-written note naming
    `names["note"]`); the second loads it before its first step (after logging other private names first, with
    the scalars `other_first`), trains 3 more and saves again. The records, in order, and the records file."""
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(folder)
    try:
        saved = None
        for first, steps in ((0, 4), (4, 3)):
            torch.manual_seed(0)
            model = TwoHeads()
            opts = [torch.optim.Adam(model.body.parameters(), lr=1e-3),
                    torch.optim.Adam(model.head.parameters(), lr=1e-3)]
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                session = tensorquill.init(model, run_id=CK_RUN, every=1, heartbeat_seconds=None, stack_seconds=None,
                                           start_step=first)
                if first and other_first:
                    session.log(other_first)
                if saved is not None:
                    session.checkpoint(saved, event="load", model_state=saved["model"])
                    if keep_optimizer:
                        for o, key in zip(opts, (names["opt"], names["opt_url"])):
                            o.load_state_dict(saved[key])
                for step in range(first, first + steps):
                    for o in opts:
                        o.zero_grad()
                    model(torch.ones(2, 4)).sum().backward()
                    for o in opts:
                        o.step()
                    if step == 1 and not first:
                        session.checkpoint_manifest({"components": {}, "other": [names["note"]],
                                                     "counters": {names["note"] + "/c": 3}})
                    if step == first + steps - 1:
                        saved = _ck_state(model, opts, step, names)
                        if extra is not None:
                            saved.update(extra)
                        session.checkpoint(saved, event="save")
                session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = folder.glob(f"{CK_RUN}.rank*.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line], path


def _ck_strings(records, door):
    """Each string a checkpoint door holds over the run's records."""
    found = []
    for record in records:
        checkpoint = record.get("checkpoint") or {}
        notes = [checkpoint.get("save"), checkpoint.get("load"), *(checkpoint.get("more_saves") or [])]
        for note in (n for n in notes if isinstance(n, dict)):
            components = note.get("components") or {}
            if door == "other":
                found += note.get("other", [])
            elif door in ("optimizer keys", "data keys", "rng keys"):
                found += (components.get(door.split()[0]) or {}).get("keys", [])
            elif door == "optimizers key":
                found += [o.get("key") for o in note.get("optimizers", [])]
            elif door == "note counters":
                found += [key for key in (note.get("counters") or {}) if key != "global_step"]
            elif door == "unexpected tensor names":
                found += ((note.get("tensors") or {}).get("unexpected") or {}).get("names", [])
    return found


@pytest.fixture(scope="module")
def ck_secret(tmp_path_factory):
    return _ck_attempts(tmp_path_factory.mktemp("ck-secret"), CK)


CK_DOORS = {"other": ("other", "inner", "note"), "optimizer keys": ("opt", "opt_url"),
            "optimizers key": ("opt", "opt_url"), "data keys": ("data",), "rng keys": ("rng",),
            "unexpected tensor names": ("weight",), "note counters": ("note",)}


@pytest.mark.parametrize("door", list(CK_DOORS))
def test_a_string_a_checkpoint_gives_is_recorded_cleaned_at_each_door(ck_secret, door):
    """Each string of a save's or a load's record that the script or the file gives (a top-level key the manifest
    does not recognise, a nested one, the key of each component, of each optimizer, a tensor of the checkpoint the
    model lacks, a hand-written note's) is recorded cleaned: no secret part, every string left as it is by the
    cleaning, and as many strings as were given."""
    from tensorquill.capture_names import settled

    records, _ = ck_secret
    strings = _ck_strings(records, door)
    assert strings, door
    text = json.dumps(strings)
    assert not any(secret in text for secret in CK_SECRETS), strings
    assert all(settled(s) == s for s in strings)
    given = {CK[name] for name in CK_DOORS[door]} | {f"trainer.{CK['inner']}", CK["note"] + "/c"}
    assert {s for s in strings if s not in given} and not {s for s in strings if s in given}


def test_no_secret_part_of_a_checkpoint_in_the_records_file_or_the_evidence(ck_secret, tmp_path):
    records, path = ck_secret
    text = path.read_text(encoding="utf-8")
    assert not any(secret in text for secret in CK_SECRETS)
    out = tmp_path / "evidence.json"
    _cli(tmp_path, str(path), "-o", str(out))
    assert not any(secret in out.read_text(encoding="utf-8") for secret in CK_SECRETS)


def _verdict(records_path: Path, folder: Path, given) -> str:
    """The evidence command's JSON for a records file, with the names masked, the times and the scalars an incident
    shows beside it (keyed by their names, so ordered by them) left out."""
    import re

    out = folder.parent / f"{folder.name}-verdict.json"
    _cli(folder.parent, str(records_path.parent), "--rank", "all", "-o", str(out))
    evidence = json.loads(out.read_text(encoding="utf-8"))
    for key in ("written_at_ms", "records_folder", "read_from", "run", "view_version"):
        evidence.pop(key, None)

    def without_scalars(value):
        if isinstance(value, dict):
            return {k: without_scalars(v) for k, v in value.items() if k != "scalars"}
        return [without_scalars(v) for v in value] if isinstance(value, list) else value

    text = json.dumps(without_scalars(evidence), sort_keys=True)
    for name in sorted(given, key=len, reverse=True):
        text = text.replace(json.dumps(name)[1:-1], "NAME")
    text = re.sub(r"<redacted:[a-z_]+>( #\d+)?", "NAME", text)
    return re.sub(r"\b1\d{12}\b|-?\d+\.\d{4,}(e-?\d+)?", "T", text)


@pytest.mark.parametrize("keep_optimizer", [True, False], ids=["loaded", "optimizer not loaded"])
def test_a_checkpoint_saved_in_one_session_and_loaded_in_the_next_is_judged_as_with_ordinary_names(tmp_path,
                                                                                              keep_optimizer):
    """The same state saved in one session and loaded in the next, with keys named by private paths and a signed URL,
    the first session recording a hand-written note's private names before its save, so that the load's keys are
    recorded under other numbers than the save's, and the second logging other private names first, is judged
    exactly as the same run with ordinary keys: the evidence, names masked, is equal. The judge reads no checkpoint
    key's text across sessions."""
    secret, secret_path = _ck_attempts(tmp_path / "secret", CK, other_first=FIRST_SECRET,
                                       keep_optimizer=keep_optimizer)
    plain, plain_path = _ck_attempts(tmp_path / "plain", CK_PLAIN, other_first=FIRST_PLAIN,
                                     keep_optimizer=keep_optimizer)
    masked_secret = _verdict(secret_path, tmp_path / "secret",
                             [*CK.values(), f"trainer.{CK['inner']}", *FIRST_SECRET, "https://h/q"])
    masked_plain = _verdict(plain_path, tmp_path / "plain",
                            [*CK_PLAIN.values(), f"trainer.{CK_PLAIN['inner']}", *FIRST_PLAIN])
    numbered = {event: note["other"] for record in secret for event, note in (record.get("checkpoint") or {}).items()
                if event in ("save", "load") and isinstance(note, dict) and record["step"] in (3, 4)
                and len(note.get("other", [])) > 1}
    assert numbered["save"] != numbered["load"], numbered
    assert masked_secret.count("resume_incomplete") == masked_plain.count("resume_incomplete")
    assert masked_secret == masked_plain


def test_two_private_keys_of_one_checkpoint_stay_two(tmp_path):
    """Two top-level keys that clean alike stay two in the record: two recorded names, each left as it is."""
    records, _ = _ck_attempts(tmp_path, CK, extra={"/Users/alice/a": 1.0, "/Users/alice/b": 2.0})
    for record in records:
        save = (record.get("checkpoint") or {}).get("save")
        if isinstance(save, dict) and len(save.get("other", [])) >= 4:
            assert len(set(save["other"])) == len(save["other"]), save["other"]
            assert not any("alice" in name for name in save["other"])
            return
    raise AssertionError("no save with the extra keys")


def test_odd_checkpoint_keys_behave_as_before_and_reach_no_record_raw(tmp_path):
    """A key that is not a string, an empty key, a key of 100,000 characters holding a private path and 10,000
    keys: training goes on, every step is recorded, `other` keeps its cap of 20, and no secret part is recorded."""
    many = {f"/Users/alice/k{i}": i for i in range(10_000)}
    extra = {5: 1.0, "": 2.0, "/Users/alice/" + "x" * 100_000: 3.0, **many}
    records, path = _ck_attempts(tmp_path, CK, extra=extra)
    steps = sorted(r["step"] for r in records if r.get("seq") is None and "layers" in r)
    assert steps == list(range(7))
    saves = [(r.get("checkpoint") or {}).get("save") for r in records]
    assert all(len(s.get("other", [])) <= 20 for s in saves if isinstance(s, dict))
    assert "alice" not in path.read_text(encoding="utf-8")


def test_an_ordinary_checkpoint_is_recorded_as_given(tmp_path):
    """With ordinary keys a save's and a load's strings are recorded byte for byte as given."""
    records, _ = _ck_attempts(tmp_path, CK_PLAIN)
    assert set(_ck_strings(records, "other")) == {"k-extra", "trainer.k-inner", "trainer.step", "k-note"}
    assert set(_ck_strings(records, "optimizers key")) == {"k-opt-a", "k-opt-b"}
    assert _ck_strings(records, "unexpected tensor names") == ["k-extra-weight"]


def test_the_store_and_the_answers_hold_no_secret_part_of_a_checkpoint(ck_secret, tmp_path):
    """Served by the server program: the store's incidents.json and every Parquet row (the checkpoint column too),
    and the run's incidents, its rank report and its rows as the page reads them hold no secret part of a
    checkpoint, a tensor the model lacks included."""
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from _judge_harness import HAS_BINARY, Served, judged

    if not HAS_BINARY:
        pytest.skip("tensorquill-server is not built")
    _, path = ck_secret
    served = Served(tmp_path, path.parent, tmp_path / "store")
    try:
        served.wait_for(lambda: judged(served.store, CK_RUN, {0: 6}), "the rank judged through its last step")
        found = {"store incidents.json": (served.store / "runs" / CK_RUN / "rank=0" / "incidents.json").read_text()}
        found["store rows"] = json.dumps([pq.read_table(p).to_pylist() for p in served.store.rglob("*.parquet")],
                                         default=str)
        for answer in (f"/v1/runs/{CK_RUN}/incidents", f"/v1/runs/{CK_RUN}/ranks/0/report",
                       f"/v1/runs/{CK_RUN}/ranks/0/rows?page_size=100"):
            code, body = served.get(answer)
            assert code == 200, (answer, body)
            found[answer] = json.dumps(body)
    finally:
        assert served.stop() == 0, served.said()
    assert {where: [s for s in CK_SECRETS if s in text] for where, text in found.items()} == {w: [] for w in found}
    assert "checkpoint_json" in found["store rows"] and "<redacted:private_path>" in found["store rows"]


SERIES_RUN = "series-run"
METRIC, METRIC_KEY = "/Users/alice/metric", "/Users/alice/ckpt-key"
SERIES_ORDERS = {"saved after the first log, loaded before it": (False, True),
                 "saved before the first log, loaded before it": (True, True),
                 "saved after the first log, loaded after it": (False, False),
                 "saved before the first log, loaded after it": (True, False)}


def _series_attempts(folder: Path, save_first: bool, load_first: bool) -> tuple[list[dict], Path]:
    """Two sessions of one run, of 4 steps each, that log a scalar named by a private path after each optimizer step
    (so it rides the next step's record, and the last one of a session none) and save, then load, a state with a key
    named by a private path: the save at the first session's first step before the first log, or at its last step
    after it; the load before the second session's first step, or at its second step after its first log. The
    records and the records file."""
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(folder)
    try:
        saved = None
        for first in (0, 4):
            torch.manual_seed(0)
            model = nn.Linear(4, 1)
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                session = tensorquill.init(model, run_id=SERIES_RUN, every=1, heartbeat_seconds=None,
                                           stack_seconds=None, start_step=first)
                if saved is not None and load_first:
                    session.checkpoint(saved, event="load", model_state=saved["model"])
                for step in range(first, first + 4):
                    opt.zero_grad()
                    model(torch.ones(2, 4)).sum().backward()
                    opt.step()
                    if saved is not None and not load_first and step == first + 1:
                        session.checkpoint(saved, event="load", model_state=saved["model"])
                    if first == 0 and step == 0 and save_first:
                        saved = {"model": model.state_dict(), "optimizer": opt.state_dict(), METRIC_KEY: 1,
                                 "global_step": step + 1}
                        session.checkpoint(saved, event="save")
                    session.log({METRIC: 1.0 + step})
                    if first == 0 and step == 3 and not save_first:
                        saved = {"model": model.state_dict(), "optimizer": opt.state_dict(), METRIC_KEY: 1,
                                 "global_step": step + 1}
                        session.checkpoint(saved, event="save")
                session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = folder.glob(f"{SERIES_RUN}.rank*.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line], path


@pytest.mark.parametrize("save_first, load_first", list(SERIES_ORDERS.values()), ids=list(SERIES_ORDERS))
def test_a_checkpoint_saved_and_loaded_with_a_private_key_leaves_a_logged_scalar_one_series(tmp_path, save_first,
                                                                                          load_first):
    """A scalar named by a private path, logged in two sessions of one run that save and load a state with a key
    named by a private path, has one recorded name on every record, whatever the order of the save, the load and the
    first log: the checkpoint's strings are numbered in a table of their own. `get_series` answers it as one series
    of the 6 steps recorded."""
    from tensorquill import mcp_server

    records, path = _series_attempts(tmp_path, save_first, load_first)
    logged = [r for r in records if r.get("seq") is None and r.get("scalars")]
    assert [r["step"] for r in logged] == [1, 2, 3, 5, 6, 7], logged
    assert all(list(r["scalars"]) == ["<redacted:private_path>"] for r in logged), logged
    reply = mcp_server.call_tool(mcp_server.Source(path), 1,
                                 {"name": "get_series", "arguments": {"name": "<redacted:private_path>"}})["result"]
    assert not reply["isError"], reply
    series = json.loads(reply["content"][0]["text"])
    assert series["steps"] == [1, 2, 3, 5, 6, 7], series
    assert all(r.get("checkpoint") is None or "alice" not in json.dumps(r["checkpoint"]) for r in records)


def _one_save(folder: Path, logged_first: int) -> dict:
    """The save note of a session that logs `logged_first` scalars named by private paths, then saves a state whose
    keys are named by private paths."""
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(folder)
    try:
        torch.manual_seed(0)
        model = TwoHeads()
        opts = [torch.optim.Adam(model.body.parameters(), lr=1e-3), torch.optim.Adam(model.head.parameters(), lr=1e-3)]
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=CK_RUN, every=1, heartbeat_seconds=None, stack_seconds=None)
            for step in range(3):
                for o in opts:
                    o.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                if step == 0:
                    session.log({f"/Users/alice/logged-{i}": 1.0 for i in range(logged_first)})
                for o in opts:
                    o.step()
                if step == 1:
                    session.checkpoint(_ck_state(model, opts, step, CK), event="save")
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = folder.glob(f"{CK_RUN}.rank*.jsonl")
    [save] = [r["checkpoint"]["save"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
              if isinstance((r.get("checkpoint") or {}).get("save"), dict)]
    return save


def test_a_checkpoint_keys_cleaning_is_unchanged_by_the_scalars_logged_before_it(tmp_path):
    """The strings of a save are recorded the same whether no scalar or five named by private paths were logged
    before it: a cleaned key's number does not depend on the scalars' names."""
    alone, after = _one_save(tmp_path / "alone", 0), _one_save(tmp_path / "after", 5)
    shown = ("other", "components", "optimizers", "tensors", "counters")
    assert {k: alone.get(k) for k in shown} == {k: after.get(k) for k in shown}
    assert "<redacted:private_path> #2" in json.dumps(alone)
    assert "alice" not in json.dumps(alone)


def _optimizer_keys(folder: Path, hand_written: bool) -> list[str]:
    """The `optimizers` keys a save records where an optimizer's key is not a component's key: two optimizers saved
    as a list under one key (`<key>.0`, `<key>.1`), or a hand-written note naming one optimizer and no component."""
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(folder)
    try:
        model = nn.Linear(4, 1)
        opts = [torch.optim.Adam(model.parameters()), torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)]
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=CK_RUN, every=1, heartbeat_seconds=None, stack_seconds=None)
            for step in range(3):
                for o in opts:
                    o.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                for o in opts:
                    o.step()
                if step == 1 and hand_written:
                    session.checkpoint_manifest({"components": {}, "optimizers": [{"key": CK["opt"], "step": 2}]})
                elif step == 1:
                    session.checkpoint({"model": model.state_dict(), CK["opt"]: [o.state_dict() for o in opts]},
                                       event="save")
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = folder.glob(f"{CK_RUN}.rank*.jsonl")
    assert "alice" not in path.read_text(encoding="utf-8")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return _ck_strings(records, "optimizers key")


@pytest.mark.parametrize("hand_written", [False, True], ids=["a list of optimizers", "a hand-written note"])
def test_an_optimizers_key_that_is_no_components_key_is_recorded_cleaned(tmp_path, hand_written):
    """An optimizer's key that no component's key repeats (`<key>.0` of a list of optimizers, or the key a
    hand-written note gives) is recorded cleaned, one recorded name for each."""
    from tensorquill.capture_names import settled

    keys = _optimizer_keys(tmp_path, hand_written)
    assert len(keys) == (1 if hand_written else 2) and len(set(keys)) == len(keys), keys
    assert all(isinstance(k, str) and settled(k) == k and "alice" not in k for k in keys), keys


NESTED_FOLDERS = {"in a component": {"components": {"model": {"keys": ["model"], "folder": "/Users/alice/nested"}}},
                  "removed parts in a component": {"components": {"model": {"keys": ["model"],
                                                                            "folder_removed": ["/Users/alice/gone"]}}},
                  "in an optimizer entry": {"optimizers": [{"key": "o", "step": 1, "folder": "/Users/alice/opt"}]},
                  "in another object": {"extra": {"folder": "/Users/alice/extra"}}}


def _one_note(where: Path, note: dict, **options) -> tuple[list[dict], str]:
    """A session of 3 steps that records `note` with `checkpoint_manifest` after its second step (with `options`):
    the records and the records file's text."""
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(where)
    try:
        model = nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=CK_RUN, every=1, heartbeat_seconds=None, stack_seconds=None)
            for step in range(3):
                opt.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                opt.step()
                if step == 1:
                    session.checkpoint_manifest({"counters": {"global_step": 2}, **note}, **options)
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = where.glob(f"{CK_RUN}.rank*.jsonl")
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line], text


@pytest.mark.parametrize("note", list(NESTED_FOLDERS.values()), ids=list(NESTED_FOLDERS))
def test_a_folder_key_a_hand_written_note_nests_is_cleaned_like_any_string(tmp_path, note):
    """A key named `folder` or `folder_removed` that a hand-written note holds below its top level (in a component,
    an optimizer's entry or any other object) is a string of the note like any other: its value is recorded cleaned.
    Only the `folder` the capture writes directly in a save, a load or an entry of `more_saves` is kept as given."""
    from tensorquill.capture_names import settled

    records, text = _one_note(tmp_path, note)
    assert "alice" not in text
    [save] = [r["checkpoint"]["save"] for r in records if isinstance((r.get("checkpoint") or {}).get("save"), dict)]
    nested = json.dumps(save)
    assert "<redacted:private_path>" in nested and "folder" in nested
    assert all(settled(s) == s for s in _ck_strings(records, "other"))


@pytest.mark.parametrize("event", ["save", "load"])
def test_the_folder_the_capture_records_for_a_save_or_a_load_reads_as_before(tmp_path, event):
    """The `folder` a script asks to record is written by the capture directly in the save or the load and kept as
    before: a local path as given, a URL without its query, the parts taken out under `folder_removed`."""
    from tensorquill.data import folder_text

    for name, given in (("local", "/Users/alice/run/ckpt-7"),
                        ("url", "https://store.example/run/ckpt-7?X-Amz-Signature=inventedSIGNATUREzz52")):
        records, _ = _one_note(tmp_path / name, {"components": {}}, event=event, folder=given)
        [note] = [r["checkpoint"][event] for r in records if isinstance((r.get("checkpoint") or {}).get(event), dict)]
        shown, removed = folder_text(given)
        assert note["folder"] == shown, note
        assert note.get("folder_removed") == removed, note
    assert shown != given and removed


def _second_save_and_load(where: Path, given: str) -> list[dict]:
    """A session of 4 steps that records two saves after its second step, the first with `given` as the folder to
    record (the second save of the step takes the record's `save` and moves it to `more_saves`), and a load of that
    folder after its third step: the records."""
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(where)
    try:
        model = nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=CK_RUN, every=1, heartbeat_seconds=None, stack_seconds=None)
            for step in range(4):
                opt.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                opt.step()
                if step == 1:
                    session.checkpoint_manifest({"components": {}, "counters": {"global_step": 2}}, folder=given)
                    session.checkpoint_manifest({"components": {}, "counters": {"global_step": 2}},
                                                folder="/Users/alice/run/ckpt-second")
                if step == 2:
                    session.checkpoint_manifest({"components": {}, "counters": {"global_step": 2}}, event="load",
                                                folder=given)
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = where.glob(f"{CK_RUN}.rank*.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_the_folder_the_capture_records_for_a_save_moved_to_more_saves_and_its_later_load_reads_as_before(tmp_path):
    """With two saves of one step, the folder a script asks to record for the one in `more_saves` is written by the
    capture directly in that entry and kept as before, as is the same folder at a later load: a local path as given,
    a URL without its query, the parts taken out under `folder_removed`."""
    from tensorquill.data import folder_text

    for name, given in (("local", "/Users/alice/run/ckpt-7"),
                        ("url", "https://store.example/run/ckpt-7?X-Amz-Signature=inventedSIGNATUREzz52")):
        records = _second_save_and_load(tmp_path / name, given)
        [entry] = [m for r in records for m in (r.get("checkpoint") or {}).get("more_saves", [])]
        [load] = [r["checkpoint"]["load"] for r in records if isinstance((r.get("checkpoint") or {}).get("load"), dict)]
        shown, removed = folder_text(given)
        for note in (entry, load):
            assert note["folder"] == shown, note
            assert note.get("folder_removed") == removed, note
    assert shown != given and removed


def _warned(folder: Path, scalar: bool) -> list[str]:
    """The cleaning's warnings of a session that saves a state with private keys (two, or one with a private scalar
    logged on the same step) and logs no other cleaned name."""
    from tensorquill.capture_names import WARNING_ONE

    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(folder)
    try:
        model = nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=CK_RUN, every=1, heartbeat_seconds=None, stack_seconds=None)
            for step in range(3):
                opt.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                if step == 1 and scalar:
                    session.log({"/Users/alice/metric": 1.0})
                opt.step()
                if step == 1:
                    keys = {"/Users/alice/k1": 1} if scalar else {"/Users/alice/k1": 1, "/Users/alice/k2": 2}
                    session.checkpoint({"model": model.state_dict(), **keys}, event="save")
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    head = WARNING_ONE.split(" 1 name ")[0]
    return [str(w.message) for w in caught if str(w.message).startswith(head)]


@pytest.mark.parametrize("scalar", [False, True], ids=["two checkpoint keys", "a checkpoint key and a scalar"])
def test_the_one_warning_counts_the_names_of_both_tables(tmp_path, scalar):
    """The one warning of the cleaning, said once, counts the checkpoint's cleaned names with the run's: two private
    keys of a save and no other cleaned name are 2 names, and one private key with one private scalar are 2."""
    from tensorquill.capture_names import warning

    assert _warned(tmp_path, scalar) == [warning(2)]


HEAD_NAMES = {"a private path": ("/Users/alice/secret-head", "<redacted:private_path>"),
              "a credential": ("password=notreal-1234", "<redacted:credential>")}
HEAD_SECRETS = ("alice", "notreal")
HEAD_SHAPES = ("not a plain nn.Linear", "two heads", "a getter that raises")


class SubHead(nn.Linear):
    def forward(self, x):
        return super().forward(x)


class HeadModel(nn.Module):
    """Reports the module named `name` as its output head: a subclass of nn.Linear with its own forward, or a plain
    nn.Linear; or its `get_output_embeddings` raises."""

    def __init__(self, name="lm_head", plain=False, raises=False):
        super().__init__()
        self.body = nn.Linear(4, 4)
        self.head_name, self.raises = name, raises
        self.add_module(name, nn.Linear(4, 4) if plain else SubHead(4, 4))

    def get_output_embeddings(self):
        if self.raises:
            raise RuntimeError("no head here")
        return getattr(self, self.head_name)

    def forward(self, x):
        return getattr(self, self.head_name)(self.body(x))


class Holder(nn.Module):
    """Models named `names` inside, and no `get_output_embeddings` of its own, so each of them is asked."""

    def __init__(self, names, **inner):
        super().__init__()
        self.order = list(names)
        for name in self.order:
            self.add_module(name, HeadModel(**inner))

    def forward(self, x):
        return sum(getattr(self, name)(x) for name in self.order)


def _head_model(shape, names):
    if shape == "not a plain nn.Linear":
        return HeadModel(names[0])
    if shape == "two heads":
        return Holder(names, plain=True)
    return Holder(names[:1], plain=True, raises=True)


def _head_note(shape, names):
    """The head's note as the capture composes it, with `names` put in."""
    if shape == "not a plain nn.Linear":
        return (f"{names[0]!r} from get_output_embeddings() is a {SubHead.__module__}.SubHead, a subclass of nn.Linear "
                "with its own forward; the probe reads only a plain nn.Linear head")
    if shape == "two heads":
        return (f"the modules {', '.join(repr(n) for n in names)} inside the model each report a different output "
                "head; pass probe_head=<module name> to read one")
    return f"{names[0]!r}.get_output_embeddings() raised RuntimeError; pass probe_head=<module name>"


def _probed(folder: Path, model) -> tuple[list[str], dict[str, str]]:
    """The head's note on each probe record of a probed capture of 3 steps, and its surfaces: the records file, the
    manifest, the end marker and the evidence command's file."""
    records, _, path = _run_capture(folder, model, steps=3, probe=torch.ones(2, 4), probe_every=1)
    _cli(folder, str(path), "-o", str(folder / "evidence.json"))
    found = {"records file": path.read_text(encoding="utf-8"),
             "manifest": "".join(p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.run.json"))),
             "end marker": "".join(p.read_text(encoding="utf-8") for p in sorted(folder.glob(f"{RUN}.rank0*.end.json"))),
             "evidence command's file": (folder / "evidence.json").read_text(encoding="utf-8")}
    assert found["manifest"] and found["end marker"]
    notes = [r["probe"]["head"].get("not_read") for r in records if isinstance(r.get("probe"), dict)]
    return notes, found


@pytest.mark.parametrize("shape, kinds", [
    ("not a plain nn.Linear", ["a private path"]), ("not a plain nn.Linear", ["a credential"]),
    ("two heads", ["a private path", "a credential"]),
    ("a getter that raises", ["a private path"]), ("a getter that raises", ["a credential"]),
], ids=["not a plain nn.Linear, a private path", "not a plain nn.Linear, a credential", "two heads",
        "a getter that raises, a private path", "a getter that raises, a credential"])
def test_the_probe_head_s_note_names_each_module_by_its_recorded_name(tmp_path, shape, kinds):
    """The note the probe writes when it reads no head (`probe.head.not_read`, read into the evidence's
    `head_trends`) names a module the script named by a private path or a credential by its recorded name, on every
    probe record and in the evidence command's file; none of the four surfaces holds the secret part."""
    given = [HEAD_NAMES[kind][0] for kind in kinds]
    cleaned = [HEAD_NAMES[kind][1] for kind in kinds]
    notes, found = _probed(tmp_path, _head_model(shape, given))
    assert notes and notes == [_head_note(shape, cleaned)] * len(notes)
    assert {where: [s for s in HEAD_SECRETS if s in text] for where, text in found.items()} == dict.fromkeys(found, [])
    assert json.dumps(_head_note(shape, cleaned)) in found["evidence command's file"]


@pytest.mark.parametrize("shape", HEAD_SHAPES)
def test_the_probe_head_s_note_on_ordinary_names_reads_as_composed_from_the_names_given(tmp_path, shape):
    names = ["first", "second"] if shape == "two heads" else ["head"]
    notes, found = _probed(tmp_path, _head_model(shape, names))
    assert notes and notes == [_head_note(shape, names)] * len(notes)
    assert json.dumps(_head_note(shape, names)) in found["evidence command's file"]


DECLARED_PATH = "/Users/alice/merge-adapter"
DECLARED = {"a path": (lambda: Path(DECLARED_PATH), "<redacted:private_path>"),
            "a list": (lambda: [DECLARED_PATH], "<redacted:private_path>"),
            "a number": (lambda: 7, "7"),
            "a str": (lambda: "merge-adapter", "merge-adapter")}


def _declared_run(folder: Path, kind: str) -> tuple[list[dict], str]:
    """Six steps with the frozen check at every step and `frozen_change(<reason of kind>)` around step 2's optimizer
    step; the records and the records file's text."""
    reason = DECLARED[kind][0]()
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    model[0].weight.requires_grad_(False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    old = os.environ.get("TENSORQUILL_DIR")
    os.environ["TENSORQUILL_DIR"] = str(folder)
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=RUN, every=1, heartbeat_seconds=None, stack_seconds=None,
                                       frozen_check=True, weights=1)
            for step in range(6):
                opt.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                if step == 2:
                    with session.frozen_change(reason):
                        opt.step()
                else:
                    opt.step()
            session.close()
    finally:
        if old is None:
            os.environ.pop("TENSORQUILL_DIR", None)
        else:
            os.environ["TENSORQUILL_DIR"] = old
    [path] = folder.glob(f"{RUN}.rank0.jsonl")
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line], text


@pytest.mark.parametrize("kind", list(DECLARED))
def test_a_declared_frozen_change_s_reason_of_any_type_is_recorded_as_its_cleaned_text(tmp_path, kind):
    """`frozen_change(reason)` records `str(reason)`, cleaned as a name is: a `Path` or a list holding a private path
    and a number are written as text, capture goes on to the file's end marker, and a str reads as before."""
    records, text = _declared_run(tmp_path, kind)
    recorded = DECLARED[kind][1]
    steps = sorted({r["step"] for r in records if r.get("seq") is None and "step" in r})
    assert steps == list(range(6)) and list(tmp_path.glob(f"{RUN}.rank0*.end.json"))
    assert f'"declared":{json.dumps(recorded)}' in text and f'"declared: {recorded}"' in text
    assert '"declared":[' not in text and "alice" not in text


FROZEN_DOOR = r"""
import sys, torch, tensorquill
from pathlib import Path
from torch import nn
kind = sys.argv[1]
reason = {"a path": Path("/Users/alice/merge-adapter"), "a list": ["/Users/alice/merge-adapter"], "a number": 7}[kind]
torch.manual_seed(5)
model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
model[0].weight.requires_grad_(False)
opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3)
session = tensorquill.init(model, run_id="door-run", every=1, heartbeat_seconds=None, stack_seconds=None,
                           frozen_check=True, weights=1)
for step in range(6):
    opt.zero_grad()
    model(torch.ones(2, 4)).sum().backward()
    if step == 2:
        with session.frozen_change(reason):
            opt.step()
    else:
        opt.step()
session.close()
print("ran to the end")
"""


@pytest.mark.parametrize("kind", ["a path", "a list", "a number"])
def test_under_warnings_as_errors_a_declared_reason_of_another_type_records_on_to_the_end(tmp_path, kind):
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TENSORQUILL_DIR": str(tmp_path)}
    done = subprocess.run([sys.executable, "-B", "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c",
                           FROZEN_DOOR, kind], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and "ran to the end" in done.stdout, done.stderr
    [path] = tmp_path.glob("door-run.rank0.jsonl")
    assert list(tmp_path.glob("door-run.rank0*.end.json")), sorted(p.name for p in tmp_path.iterdir())
    text = path.read_text(encoding="utf-8")
    steps = sorted({r["step"] for r in map(json.loads, text.splitlines()) if r.get("seq") is None and "step" in r})
    assert steps == list(range(6))
    assert f'"declared":{json.dumps(DECLARED[kind][1])}' in text and "alice" not in text


STACK_SECRETS = ("alice", "notreal")
STACK_THREADS = {"/Users/alice/loader-thread": "<redacted:private_path>",
                 "password=notreal-1234": "<redacted:credential>",
                 "w" * 90 + " password=notreal-5678": "<redacted:credential>"}


def _stacks_seen(threads) -> list[dict]:
    """`thread_stacks()` as the heartbeat's thread takes it, from a thread of its own, while `threads` run."""
    import threading

    from tensorquill.flight import thread_stacks

    seen = {}
    for thread in threads:
        thread.start()
    looker = threading.Thread(target=lambda: (time.sleep(0.3), seen.update(stacks=thread_stacks())))
    looker.start()
    looker.join(10)
    return seen["stacks"]


def test_a_stalled_rank_s_stack_names_each_thread_by_its_cleaned_name():
    """The stack a heartbeat sends once work stands still names a thread the script named by a private path or a
    credential by the cleaned text, cleaned before it is cut to 80 characters, so a secret past the cut is not kept
    as a cut name either."""
    import threading

    release = threading.Event()
    threads = [threading.Thread(target=release.wait, args=(60,), name=name, daemon=True) for name in STACK_THREADS]
    try:
        stacks = _stacks_seen(threads)
    finally:
        release.set()
        for thread in threads:
            thread.join(10)
    text = json.dumps(stacks)
    assert [s for s in STACK_SECRETS if s in text] == [] and "w" * 80 not in text
    names = [t["name"] for t in stacks]
    assert sorted(n for n in names if n.startswith("<")) == sorted(STACK_THREADS.values()), names


STACK_PRIVATE = "/Users/alice/project/train.py"
STACK_DEEP = "/home/alice/" + "deep-folder/" * 20 + "train.py"


def _waits_at(filename: str, function: str):
    """A function named `function` whose code is read as written in `filename`, which waits on its argument."""
    space: dict = {}
    exec(compile(f"def {function}(release):\n    release.wait(60)\n", filename, "exec"), space)
    return space[function]


def test_a_stalled_rank_s_stack_gives_each_frame_s_file_path_whole_with_its_line_and_function():
    """A frame's file is sent as it is, its last 200 characters, also for a script under a folder the cleaning takes
    as private, so that the reader of the stack can tell the script's frames from a library's and name the caller;
    the standard library's frames keep their whole path; line numbers and function names are as written."""
    import threading

    release = threading.Event()
    planted = {"0-private": (STACK_PRIVATE, "stuck_here"), "0-deep": (STACK_DEEP, "deep_here")}
    threads = [threading.Thread(target=_waits_at(file, function), args=(release,), name=name, daemon=True)
               for name, (file, function) in planted.items()]
    try:
        stacks = _stacks_seen(threads)
    finally:
        release.set()
        for thread in threads:
            thread.join(10)
    named = {t["name"]: t["frames"] for t in stacks}
    for name, (file, function) in planted.items():
        assert {"file": file[-200:], "line": 2, "function": function} in named[name], (name, named[name])
        assert [f["function"] for f in named[name][:2]] == ["wait", "wait"]
        assert {f["file"] for f in named[name][:2]} == {threading.__file__[-200:]}


STALL = r"""
import sys, threading, torch, tensorquill
release = threading.Event()

def parked_here():
    release.wait(120)

def stuck_here():
    release.wait(120)

for name in ("/Users/alice/loader-thread", "password=notreal-1234"):
    threading.Thread(target=parked_here, name=name, daemon=True).start()
model = torch.nn.Linear(4, 2)
session = tensorquill.init(model, run_id="stack-run", every=1, endpoint=sys.argv[1], heartbeat_seconds=0.2,
                           stack_seconds=0.6)
opt = torch.optim.SGD(model.parameters(), lr=0.01)
for _ in range(2):
    opt.zero_grad()
    model(torch.randn(8, 4)).sum().backward()
    opt.step()
stuck_here()
"""


def _stack_in(doc):
    """The first stack (a mapping with `threads`) anywhere in `doc`."""
    if isinstance(doc, dict):
        if isinstance(doc.get("threads"), list):
            return doc
        doc = list(doc.values())
    if isinstance(doc, list):
        for value in doc:
            found = _stack_in(value)
            if found is not None:
                return found
    return None


def test_the_served_status_of_a_stalled_rank_names_its_threads_cleaned(tmp_path):
    """A streamed rank that stands still past `stack_seconds` beside two threads named by a private path and a
    credential: the run's status as the server serves it names them by the cleaned text and holds neither name, and
    the main thread's frame in the script keeps the script's path, line and function."""
    pytest.importorskip("pyarrow")
    from _store_server import BINARY, Server, get, until

    if not BINARY:
        pytest.skip("tensorquill-server is not built")
    script = tmp_path / "job.py"
    script.write_text(STALL, encoding="utf-8")
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TENSORQUILL_DIR": str(tmp_path)}
    with Server(tmp_path / "store", tmp_path / "state") as server:
        child = subprocess.Popen([sys.executable, "-B", str(script), server.endpoint], cwd=tmp_path, env=env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            def stalled():
                code, body = get(server, "/v1/runs/stack-run/status")
                stack = _stack_in(body) if code == 200 else None
                return body if stack and stack.get("unchanged_seconds", 0) > 0.3 else None

            body = until(stalled, 60)
        finally:
            child.kill()
            child.wait(20)
    assert body, "no stack was served"
    text = json.dumps(body)
    assert "loader-thread" not in text and "notreal" not in text
    threads = _stack_in(body)["threads"]
    assert sorted(t["name"] for t in threads if not t["main"]) == ["<redacted:credential>", "<redacted:private_path>"]
    [main] = [t for t in threads if t["main"]]
    assert {"file": str(script)[-200:], "line": 9, "function": "stuck_here"} in main["frames"]


@pytest.mark.parametrize("kind", list(HEAD_NAMES))
def test_a_head_read_under_a_name_to_clean_is_recorded_by_its_recorded_name(tmp_path, kind):
    given, cleaned = HEAD_NAMES[kind]
    records, _, path = _run_capture(tmp_path, HeadModel(given, plain=True), steps=3, probe=torch.ones(2, 4),
                                    probe_every=1)
    heads = [r["probe"]["head"] for r in records if isinstance(r.get("probe"), dict)]
    assert heads and all(h["module"] == cleaned and "not_read" not in h and "norm" in h for h in heads), heads
    assert [s for s in HEAD_SECRETS if s in path.read_text(encoding="utf-8")] == []
