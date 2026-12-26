"""What a missing reader observation looks like on its own rank and beside a good one."""

import contextlib
import io
import json
import os
import subprocess
import sys
import warnings

import pytest
import torch
from torch import nn

import tensorquill as tq
from tensorquill import evidence
from _reader_helpers import call, write


@pytest.fixture
def capture(tmp_path, monkeypatch):
    def both(train):
        folder = tmp_path / "records"
        for rank in (0, 1):
            with monkeypatch.context() as env:
                env.setenv("RANK", str(rank))
                env.setenv("WORLD_SIZE", "2")
                sink = tq.MemorySink()
                train(rank, dict(run_id="readers", sink=sink, auto_step=False, every=1, heartbeat_seconds=None))
                assert sink.records and all(row["rank"] == rank for row in sink.records)
                write(folder / f"readers.rank{rank}.jsonl", sink.records)
        return folder

    return both


def _cli(source, *options):
    out = source.parent / ("all.json" if options else "rank.json")
    with pytest.MonkeyPatch.context() as args, contextlib.redirect_stdout(io.StringIO()) as printed:
        args.setattr(sys, "argv", ["tensorquill", str(source), *options, "-o", str(out)])
        evidence.main()
    return printed.getvalue(), json.loads(out.read_text())


def _serving():
    # The server job must enter the served checks even if its binary setting is lost.
    return os.environ.get("GITHUB_JOB") == "server" or bool(os.environ.get("TENSORQUILL_SERVER_BIN"))


def _page(folder, check=None):
    from _judge_harness import Served, judged
    from test_ui_page import ROOT, _page_files

    base = folder.parent
    last = {rank: tq.load_records(folder / f"readers.rank{rank}.jsonl")[-1]["step"] for rank in (0, 1)}
    served = Served(base, folder, base / "store", "--ui")
    try:
        served.wait_for(lambda: judged(served.store, "readers", last), "both ranks judged")
        if check is not None:
            def status_updated():
                code, status = served.get("/v1/runs/readers/status")
                return code == 200 and any(check in reason.get("checks", [])
                                           for reason in status["run_state"]["reasons"])

            served.wait_for(status_updated, f"the server to report {check}", timeout=25)
        modules = base / "js"
        for path, body in _page_files(served.address).items():
            if path.startswith("/ui/js/") and path.endswith(".js"):
                file = modules / path.removeprefix("/ui/js/")
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(body)
        return json.loads(subprocess.check_output([
            "node", str(ROOT / "server/tests/page/served-run.mjs"), f"http://{served.address}/", str(modules), "readers",
        ], text=True, timeout=45))
    finally:
        assert served.stop() == 0, served.said()


def _reason(report, check):
    [entry] = [item for item in report["not_checked"] if item["check"] == check]
    return entry["reason"]


def _fed(rows):
    judge = evidence.RankJudge()
    for row in rows:
        assert judge.feed([row]) == "ok"
    return judge.evidence()


def _displays(folder, check, kinds, *fragments, value="unavailable"):
    printed, cli = _cli(folder / "readers.rank1.jsonl")
    reason = _reason(cli, check)
    for part in fragments:
        assert part in reason, reason
    assert reason in printed
    assert not cli["incidents"]
    assert cli["run_state"]["state"] == "degraded"
    for kind in kinds:
        assert cli["kind_checks"][kind]["value"] == value
    text, combined = _cli(folder, "--rank", "all")
    assert f"Not checked on rank 1 ({check}): {reason}" in text
    for view in (evidence.all_ranks_evidence(folder), combined):
        [entry] = [e for e in view["not_checked_by_rank"] if e["rank"] == 1]
        assert _reason(entry, check) == reason
        assert view["run_state"]["state"] == "degraded"
        for kind in kinds:
            assert view["kind_checks"][kind]["value"] == value

    if _serving():
        page = _page(folder, check)
        assert "does not call this run healthy (degraded)" in page["lead"], page
        assert "not checked" in page["summary"] and "up to date" not in page["lead"] + page["summary"], page
        for kind in kinds:
            assert kind not in page["clear"]
            assert any(reason.lower() in line.lower() and f"{kind} (rank 1)" in line for line in page["limits"]), page
    return reason


def _limit(folder, check, kinds, *fragments, value="unavailable"):
    path = folder / "readers.rank1.jsonl"
    rows = tq.load_records(path)
    built = tq.build_evidence(rows)
    reason = _reason(built, check)
    for report in (built, _fed(rows)):
        assert not report["incidents"]
        assert _reason(report, check) == reason
        assert report["run_state"]["state"] == "degraded"
        for kind in kinds:
            assert report["kind_checks"][kind]["value"] == value
    assert _displays(folder, check, kinds, *fragments, value=value) == reason
    answer = call(path, "list_incidents")
    assert not answer["incidents"]
    assert _reason(answer, check) == reason
    assert answer["run_state"]["state"] == "degraded"
    status = call(folder, "get_all_ranks_status")
    assert status["run_state"]["state"] == "degraded"
    assert any(e["reason"] == reason and e["ranks"] == "1" for e in status["not_checked"])
    for kind in kinds:
        if value == "checked":
            # The one observed step counts, but cannot yet establish a trend.
            for response in (answer, status):
                history = response["kinds"]["not_enough_history"][kind]
                assert (history["records"], history["records_needed"]) == (1, 13)
                assert kind not in response["kinds"]["checked"]
        assert (kind in status["kinds"]["unavailable"]) == (value == "unavailable")
        assert answer["kinds"]["unavailable"].get(kind) == (reason if value == "unavailable" else None)


def test_unread_gradients_keep_both_reasons(capture):
    from tensorquill.readers.megatron import MegatronGradientReader

    class Offloaded(nn.Parameter):
        @property
        def main_grad(self):
            raise RuntimeError("buffer offloaded")

    class Remote:
        name = "remote"

        def __init__(self, model):
            self.remote = model.remote

        def read(self, parameter):
            if parameter is self.remote:
                raise RuntimeError("worker absent")

    def train(rank, options):
        model = nn.Linear(2, 1)
        model.weight = Offloaded(model.weight.detach())
        model.remote = nn.Parameter(torch.ones(1))
        with tq.init(model, gradient_readers=[Remote, MegatronGradientReader], **options) as session:
            model.bias.grad = torch.tensor([3.])
            if rank == 0:
                model.weight.grad = torch.ones_like(model.weight)
                model.remote.grad = torch.ones(1)
            session.record_grads()
            session.step()

    folder = capture(train)
    [row] = tq.load_records(folder / "readers.rank1.jsonl")
    assert row["grad_norm"] == 3.0
    assert row["grad_norms"] == {"bias": 3.0}
    _limit(folder, "gradients", ["grad_spike"], "weight: reading its main_grad raised RuntimeError: buffer offloaded",
           "remote: gradient reader remote: RuntimeError: worker absent")


def _gates(rank, options, fault, count=2):
    from tensorquill import router_registry as registry
    from test_router_readers import Gate, _inputs

    class Pair(nn.Module):
        experts = 3
        k = 2

        def __init__(self):
            super().__init__()
            self.gates = nn.ModuleList(Gate() for _ in range(count))

        def forward(self, x):
            return [gate(x) for gate in self.gates]

    layout = registry.Layout("gates.{i}", registry.qualified(Gate), registry.INDICES, "test", indices=2, logits=3)
    entry = registry.Entry("pair", {registry.qualified(Pair): ""}, "experts", "k", lambda source: list(range(count)),
                           "one per layer", [layout], source=None)
    model = Pair()
    if rank == 1:
        original = model.gates[0].forward

        def broken(x):
            decoy, other, ids, logits = original(x)
            if fault == "ids":
                return decoy, other, ids.float(), logits
            return decoy, other, ids, ids

        model.gates[0].forward = broken
    with tq.init(model, routers="auto", router_readers=registry.register(entry),
                 token_entropy=fault == "logits", **options) as session:
        model(_inputs())
        session.step()


def test_registered_router_refusal_keeps_counted_neighbour(capture):
    folder = capture(lambda rank, options: _gates(rank, options, "ids"))
    [row] = tq.load_records(folder / "readers.rank1.jsonl")
    assert row["moe"] == {"gates.1": [2, 1, 1]}
    reason = row["moe_refused"]["gates.0"]
    assert "(pair)" in reason
    _limit(folder, "router", ["moe_imbalance", "starved_experts"], "router gates.0 is not counted", reason)


@pytest.mark.parametrize("coverage", ["none", "partial"])
def test_missing_router_logits_keep_choices(capture, coverage):
    count = 1 if coverage == "none" else 2
    folder = capture(lambda rank, options: _gates(rank, options, "logits", count))
    [row] = tq.load_records(folder / "readers.rank1.jsonl")
    assert row["moe"]["gates.0"] == [2, 1, 1]
    assert "gates.0" not in row.get("token_entropy", {})
    reason = row["token_entropy_refused"]["gates.0"]
    assert "router reader pair:" in reason and "0 of 1 forwards" in reason
    kinds = ["routing_entropy_collapse"]
    if coverage == "none":
        _displays(folder, "token_entropy", kinds, "gates.0", reason)
    else:
        assert row["token_entropy"]["gates.1"]["tokens"] == 2
        _limit(folder, "token_entropy", kinds, "gates.0", reason, value="checked")


@pytest.mark.parametrize("failure", ["partial", "none", "discovery", "restore"])
def test_attention_limits_in_cli_and_page(capture, failure):
    from test_attention_reader import (ATTN_KINDS, LIST_FAILED, PROBE, REFUSED, RESTORE_WHY, KernelReader,
                                       SdpaKernel, Toy, _BrokenModules, _Refusing, _RestoreFailsOnce)

    def train(rank, options):
        model = Toy()
        reader = KernelReader()
        if rank == 1:
            if failure == "discovery":
                model.blocks[0].attn.kernel = SdpaKernel()
                reader = _BrokenModules()
            elif failure == "restore":
                reader = _RestoreFailsOnce()
                reader.stuck = model.blocks[1].attn
            else:
                names = ["blocks.1.attn"] if failure == "partial" else ["blocks.0.attn", "blocks.1.attn"]
                reader = _Refusing(*names)
        with tq.init(model, probe=PROBE, probe_every=2, attention_readers=[reader], **options) as session:
            for _ in range(4):
                session.step()

    folder = capture(train)
    [first, last] = [r["probe"] for r in tq.load_records(folder / "readers.rank1.jsonl") if "probe" in r]
    if failure == "discovery":
        assert all(set(p["attention"]) == {"blocks.0"} for p in (first, last))
        _displays(folder, "attention_not_read", ATTN_KINDS, LIST_FAILED.format("_BrokenModules"))
    elif failure == "restore":
        assert "attention_restore_failed" not in last and "blocks.1" in last["attention"]
        _displays(folder, "attention_not_read", ATTN_KINDS, RESTORE_WHY, value="checked")
    elif failure == "partial":
        assert set(first["attention"]) == {"blocks.0"}
        _displays(folder, "attention_not_read", ATTN_KINDS, f"blocks.1: {REFUSED}", value="checked")
    else:
        assert not first["attention"] and not last["attention"]
        _displays(folder, "attention_not_read", ATTN_KINDS, f"blocks.0: {REFUSED}", f"blocks.1: {REFUSED}")


@pytest.mark.parametrize("failure", ["contents", "layout", "tensors"])
def test_unread_checkpoint_keeps_resume_limit(capture, tmp_path, failure):
    class Archive:
        name = "archive"

        @staticmethod
        def data_key(key):
            if key == "cursor":
                raise RuntimeError("position offline")

        @staticmethod
        def saved_names(model, names):
            raise ValueError("unknown names")

    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "weights.blob").touch()

    def train(rank, options):
        model = nn.Linear(2, 1)
        state = {"model": model.state_dict(), "rng": {}, "sampler": {},
                 "optimizer": {"state": {0: {"step": 3}}, "param_groups": []}}
        resume = failure != "tensors"
        if resume:
            with tq.init(model, **options) as session:
                session.step()
        with tq.init(model, start_step=int(resume), checkpoint_readers=[Archive], **options) as session:
            if not resume:
                session.step()
            if rank == 1 and failure == "layout":
                session.checkpoint_files(unknown, event="load")
            else:
                if rank == 1:
                    if failure == "contents":
                        state["cursor"] = 3
                    else:
                        state["model"] = {"saved": model.weight.detach()}
                session.checkpoint(state, event="load")
            session.step()

    folder = capture(train)
    load = tq.load_records(folder / "readers.rank1.jsonl")[-1]["checkpoint"]["load"]
    if failure == "layout":
        assert load["contents"] == {"state": "unavailable", "why": "layout"}
        reason = "none of its files is one TensorQuill's folder reader knows"
    elif failure == "contents":
        assert "rng" in load["components"]
        reason = "checkpoint reader archive (data_key): RuntimeError: position offline"
    else:
        assert load["tensors"]["state"] == "unavailable"
        reason = "checkpoint reader archive (saved_names): ValueError: unknown names"
    _limit(folder, "resume_state", ["resume_incomplete"], reason)


def test_failed_dataset_identity_is_not_borrowed(capture):
    from tensorquill.data import dataset_info

    class Catalog:
        name = "catalog"

        @staticmethod
        def read(dataset, *, fields):
            if dataset == "lost":
                raise LookupError("no revision")
            return {"revision": dataset}

    def train(rank, options):
        with tq.init(nn.Linear(2, 1), dataset_readers=[Catalog], **options) as session:
            for i, key in enumerate(("lost" if rank else "peer-version", "later-version")):
                identity = dataset_info(key, session=session)
                session.data([2 * rank + i], input_tokens=4, pad_tokens=0, loss_tokens=0 if key == "lost" else 3,
                             batch_ref=True, dataset=identity)
            session.step()

    with pytest.warns(RuntimeWarning, match="catalog.*no revision"):
        folder = capture(train)
    path = folder / "readers.rank1.jsonl"
    rows = tq.load_records(path)
    assert rows[0]["data"]["microbatches"][1]["dataset_revision"] == "later-version"
    [peer] = tq.load_records(folder / "readers.rank0.jsonl")
    assert peer["data"]["microbatches"][0]["dataset_revision"] == "peer-version"

    def unknown(hit):
        assert hit["kind"] == "loss_mask_empty" and not hit["entire_update_empty"]
        assert hit["rank"] == 1
        [batch] = hit["microbatches"]
        assert batch["mb"] == 0 and batch["ref"]["indices"] == [2]
        for entry in (hit, batch, batch["ref"]):
            assert not {"dataset", "datasets", "dataset_revision", "dataset_revisions"}.intersection(entry)

    printed, cli = _cli(path)
    assert "Empty loss mask" in printed and "later-version" not in printed
    for report in (tq.build_evidence(rows), _fed(rows), cli):
        [hit] = report["incidents"]
        unknown(hit)
    [single] = call(path, "list_incidents")["incidents"]
    [grouped] = call(folder, "get_all_ranks_status")["incidents"]
    assert grouped["on_ranks"] == "1"
    for item in (single, grouped):
        assert item["where"]["microbatches"] == [0]
        assert "dataset_revision" not in item["where"] and "dataset_revisions" not in item["where"]
    unknown(call(path, "get_incident", {"id": single["id"]})["incident"])

    text, combined = _cli(folder, "--rank", "all")
    assert "Empty loss mask" in text and "later-version" not in text and "peer-version" not in text
    for view in (combined, evidence.all_ranks_evidence(folder)):
        [group] = view["incident_groups"]
        assert group["ranks"] == [1]
        unknown(group["incident"])
        assert group["incident_rank"] == 1 and not group["on_all_judged_ranks"]
    if _serving():
        details = _page(folder)["details"]
        [detail] = details
        assert detail["rank"] == "rank 1" and "Rank 1" in detail["metadata"], detail
        assert detail["kind"] == "loss_mask_empty"
        assert "Empty loss mask at step 0 on microbatch 0" in detail["headline"], detail
        for text in (detail["headline"], detail["fields"]):
            assert "later-version" not in text and "peer-version" not in text
        assert '"indices":[2]' in detail["fields"], detail


# A reader's own reason, as a script's reader says or raises it: the private parts must reach no output.
_PLANTED = {
    "path": ("cannot open /Users/alice-private/secret-project/shard.bin with api_key=planted-value-123",
             "<redacted:private_path>"),
    "credential": ("login refused with api_key=planted-value-123", "<redacted:credential>"),
    # Cut at 200 characters before cleaning, the path would no longer run through /home/ and would stand.
    "cut": ("cannot open /gpfs/alice-private/" + "x" * 300 + "/home/shard.bin", "<redacted:private_path>"),
}


def _said_by_a_reader(tmp_path, caplog, train):
    """The records, the warnings shown and the lines logged when warnings are errors (`python -W error`),
    of `train(sink)` run once each way, with the records file of the first run."""
    sink = tq.MemorySink()
    with contextlib.ExitStack() as stack:
        shown = stack.enter_context(warnings.catch_warnings(record=True))
        warnings.simplefilter("always")
        train(sink)
    with warnings.catch_warnings(), caplog.at_level("WARNING", logger="tensorquill"):
        warnings.simplefilter("error")
        train(tq.MemorySink())
    path = write(tmp_path / "said.rank0.jsonl", sink.records)
    return sink.records, " ".join(str(w.message) for w in shown), caplog.text, path


def _nothing_private(records, shown, logged, path, check, expected):
    """`expected` is the reason the evidence names for `check`, in the records, `build_evidence`, the evidence
    command's JSON file and its summary, and the warning shown or logged; the planted path and credential are in
    none of them."""
    built = tq.build_evidence(records)
    printed, cli = _cli(path)
    reason = _reason(built, check)
    assert expected in reason, reason
    assert _reason(cli, check) == reason
    for blob in (json.dumps(records), json.dumps(built), path.parent.joinpath("rank.json").read_text(), printed,
                 shown, logged):
        assert "alice-private" not in blob and "planted-value" not in blob, blob
    return reason


def _gradient_reader(text, raises):
    class Planted:
        name = "planted"

        def __init__(self, model):
            pass

        def read(self, parameter):
            if raises:
                raise ValueError(text)
            return text

    return Planted


@pytest.mark.parametrize("raises", [False, True], ids=["returns", "raises"])
@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_a_gradient_readers_own_reason_is_cleaned_in_every_output(tmp_path, caplog, planted, raises):
    text, replacement = _PLANTED[planted]

    def train(sink):
        model = nn.Linear(2, 1, bias=False)
        with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None,
                     gradient_readers=[_gradient_reader(text, raises)]) as session:
            session.record_grads()
            session.step()

    records, shown, logged, path = _said_by_a_reader(tmp_path, caplog, train)
    why = f"gradient reader planted: {replacement}"
    assert records[0]["grads_not_read"] == {"weight": why}
    assert why in _nothing_private(records, shown, logged, path, "gradients", f"weight: {why}")
    assert f"TensorQuill could not read a gradient with {why}" in shown and why in logged


@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_a_shipped_gradient_readers_library_error_is_cleaned(tmp_path, caplog, planted):
    from tensorquill.readers.megatron import MegatronGradientReader

    text, replacement = _PLANTED[planted]

    class Offloaded(nn.Parameter):
        @property
        def main_grad(self):
            raise RuntimeError(text)

    def train(sink):
        model = nn.Linear(2, 1, bias=False)
        model.weight = Offloaded(model.weight.detach())
        with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None,
                     gradient_readers=[MegatronGradientReader]) as session:
            session.record_grads()
            session.step()

    records, shown, logged, path = _said_by_a_reader(tmp_path, caplog, train)
    said = f"reading its main_grad raised {replacement}"
    assert records[0]["grads_not_read"] == {"weight": said}
    _nothing_private(records, shown, logged, path, "gradients", f"weight: {said}")


@pytest.mark.parametrize("raises", [False, True], ids=["returns", "raises"])
def test_a_gradient_readers_reason_the_cleaner_keeps_reads_as_given(raises):
    sink = tq.MemorySink()
    model = nn.Linear(2, 1, bias=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None,
                     gradient_readers=[_gradient_reader("the shard;  is\non another host", raises)]) as session:
            session.record_grads()
            session.step()
    said = "ValueError: the shard, is on another host" if raises else "the shard, is on another host"
    assert sink.records[0]["grads_not_read"] == {"weight": f"gradient reader planted: {said}"}


def _router_model(text, says):
    from tensorquill import router_registry as registry
    from tensorquill.readers._routers import _Absent
    from test_router_readers import Gate

    class Pair(nn.Module):
        experts = 3
        k = 2

        def __init__(self):
            super().__init__()
            self.gates = nn.ModuleList(Gate() for _ in range(2))

        def forward(self, x):
            return [gate(x) for gate in self.gates]

    def layers(source):
        raise (_Absent if says else ValueError)(text)

    layout = registry.Layout("gates.{i}", registry.qualified(Gate), registry.INDICES, "test", indices=2, logits=3)
    entry = registry.Entry("pair", {registry.qualified(Pair): ""}, "experts", "k", layers, "one per layer", [layout],
                           source=None)
    return Pair(), registry.register(entry)


@pytest.mark.parametrize("says", [True, False], ids=["returns", "raises"])
@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_a_router_readers_own_reason_is_cleaned_in_every_output(tmp_path, caplog, planted, says):
    from test_router_readers import _inputs

    text, replacement = _PLANTED[planted]

    def train(sink):
        model, readers = _router_model(text, says)
        with tq.init(model, run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None,
                     routers="auto", router_readers=readers) as session:
            model(_inputs())
            session.step()

    records, shown, logged, path = _said_by_a_reader(tmp_path, caplog, train)
    said = f"cannot name its routers: {replacement} (read for one per layer)"
    [why] = records[0]["moe_refused"].values()
    assert said in why, why
    assert said in _nothing_private(records, shown, logged, path, "router", said)
    assert said in shown and said in logged


@pytest.mark.parametrize("says", [True, False], ids=["returns", "raises"])
def test_a_router_readers_reason_the_cleaner_keeps_reads_as_given(says):
    from test_router_readers import _inputs

    sink = tq.MemorySink()
    model, readers = _router_model("the config;  has\nno layers", says)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tq.init(model, run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None,
                     routers="auto", router_readers=readers) as session:
            model(_inputs())
            session.step()
    said = "the config, has no layers" if says else "ValueError: the config, has no layers"
    [why] = sink.records[0]["moe_refused"].values()
    assert f"but cannot name its routers: {said} (read for one per layer)." in why, why


def _attention_reader(text, how):
    from _attention_kernels import KernelReader

    class Planted(KernelReader):
        name = "planted"

        def modules(self, model):
            if how == "lists":
                raise RuntimeError(text)
            return super().modules(model)

        def switch(self, module, unread):
            if how == "raises":
                raise RuntimeError(text)
            own = module.kernel

            class Back(nn.Module):
                def forward(self, q, k, v):
                    unread(text)
                    return own(q, k, v)

            module.kernel = Back()
            return lambda: setattr(module, "kernel", own)

    return Planted()


def _attention_train(text, how, sink):
    from test_attention_reader import PROBE, Toy

    with tq.init(Toy(), run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None, probe=PROBE,
                 probe_every=2, attention_readers=[_attention_reader(text, how)]) as session:
        for _ in range(2):
            session.step()


@pytest.mark.parametrize("how", ["returns", "raises", "lists"])
@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_an_attention_readers_own_reason_is_cleaned_in_every_output(tmp_path, caplog, planted, how):
    text, replacement = _PLANTED[planted]
    records, shown, logged, path = _said_by_a_reader(
        tmp_path, caplog, lambda sink: _attention_train(text, how, sink))
    said = {"returns": "", "raises": "switching it raised ", "lists": "its modules() raised "}[how] + replacement
    why = f"attention reader planted: {said}"
    [probe] = [row["probe"] for row in records if "probe" in row]
    if how == "lists":
        assert probe["attention_reader_failed"] == {"planted": said}
        expected = f"the attention reader planted failed: {said}"
    else:
        assert probe["attention_not_read"] == {"blocks.0": why, "blocks.1": why}
        expected = f"blocks.0: {why}"
    assert expected in _nothing_private(records, shown, logged, path, "attention_not_read", expected)
    assert f"TensorQuill could not read attention with {why}" in shown and why in logged


@pytest.mark.parametrize("how", ["returns", "raises", "lists"])
def test_an_attention_readers_reason_the_cleaner_keeps_reads_as_given(how):
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _attention_train("the kernel;  is\nfused", how, sink)
    [probe] = [row["probe"] for row in sink.records if "probe" in row]
    if how == "lists":
        assert probe["attention_reader_failed"] == {"planted": "its modules() raised RuntimeError: the kernel; is fused"}
    else:
        said = "the kernel; is fused" if how == "returns" else "switching it raised RuntimeError: the kernel; is fused"
        assert probe["attention_not_read"] == {name: f"attention reader planted: {said}" for name in ("blocks.0", "blocks.1")}


def _named_gradient_reader(name):
    class Named:
        def __init__(self, model):
            pass

        def read(self, parameter):
            return "not here"

    Named.name = name
    return Named


def _gradient_reader_named(name, sink):
    model = nn.Linear(2, 1, bias=False)
    with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None,
                 gradient_readers=[_named_gradient_reader(name)]) as session:
        session.record_grads()
        session.step()


@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_a_gradient_readers_own_name_is_cleaned_in_every_output(tmp_path, caplog, planted):
    text, replacement = _PLANTED[planted]
    records, shown, logged, path = _said_by_a_reader(tmp_path, caplog, lambda sink: _gradient_reader_named(text, sink))
    why = f"gradient reader {replacement}: not here"
    assert records[0]["grads_not_read"] == {"weight": why}
    assert why in _nothing_private(records, shown, logged, path, "gradients", f"weight: {why}")
    assert f"TensorQuill could not read a gradient with {why}" in shown and why in logged


def test_a_gradient_readers_name_the_cleaner_keeps_reads_as_given():
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _gradient_reader_named("shards v2 (data/train.jsonl, torch.topk)", sink)
    assert sink.records[0]["grads_not_read"] == {
        "weight": "gradient reader shards v2 (data/train.jsonl, torch.topk): not here"}


def _attention_named(name, how, sink):
    from test_attention_reader import PROBE, Toy

    reader = _attention_reader("the kernel is fused", how)
    reader.name = name
    with tq.init(Toy(), run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None, probe=PROBE,
                 probe_every=2, attention_readers=[reader]) as session:
        for _ in range(2):
            session.step()


@pytest.mark.parametrize("how", ["returns", "raises", "lists"])
@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_an_attention_readers_own_name_is_cleaned_in_every_output(tmp_path, caplog, planted, how):
    text, replacement = _PLANTED[planted]
    records, shown, logged, path = _said_by_a_reader(tmp_path, caplog, lambda sink: _attention_named(text, how, sink))
    said = {"returns": "", "raises": "switching it raised RuntimeError: ", "lists": "its modules() raised RuntimeError: "}[how]
    said += "the kernel is fused"
    why = f"attention reader {replacement}: {said}"
    [probe] = [row["probe"] for row in records if "probe" in row]
    if how == "lists":
        assert probe["attention_reader_failed"] == {replacement: said}
        expected = f"the attention reader {replacement} failed: {said}"
    else:
        assert probe["attention_not_read"] == {"blocks.0": why, "blocks.1": why}
        expected = f"blocks.0: {why}"
    assert expected in _nothing_private(records, shown, logged, path, "attention_not_read", expected)
    assert f"TensorQuill could not read attention with {why}" in shown and why in logged


@pytest.mark.parametrize("how", ["returns", "raises", "lists"])
def test_an_attention_readers_name_the_cleaner_keeps_reads_as_given(how):
    sink = tq.MemorySink()
    name = "kernels v2 (data/train.jsonl, torch.topk)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _attention_named(name, how, sink)
    [probe] = [row["probe"] for row in sink.records if "probe" in row]
    said = {"returns": "", "raises": "switching it raised RuntimeError: ", "lists": "its modules() raised RuntimeError: "}[how]
    said += "the kernel is fused"
    if how == "lists":
        assert probe["attention_reader_failed"] == {name: said}
    else:
        assert probe["attention_not_read"] == {block: f"attention reader {name}: {said}" for block in ("blocks.0", "blocks.1")}


def _unreadable_gradient(text, where):
    if where == "layout":
        class Unreadable(torch.Tensor):
            @property
            def is_nested(self):
                raise ValueError(text)
    else:
        class Unreadable(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.linalg.vector_norm or getattr(func, "__name__", "") == "_foreach_norm":
                    raise ValueError(text)
                return super().__torch_function__(func, types, args, kwargs or {})

    return torch.ones(1, 2).as_subclass(Unreadable)


def _gradient_that_raises(text, where, sink):
    model = nn.Linear(2, 1, bias=False)
    with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None) as session:
        model.weight.grad = _unreadable_gradient(text, where)
        session.record_grads()
        session.step()


@pytest.mark.parametrize("where", ["layout", "norm"])
@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_a_gradients_own_reading_error_is_cleaned_in_every_output(tmp_path, caplog, planted, where):
    text, replacement = _PLANTED[planted]
    records, shown, logged, path = _said_by_a_reader(tmp_path, caplog, lambda sink: _gradient_that_raises(text, where, sink))
    said = f"reading it raised {replacement}"
    assert records[0]["grads_not_read"] == {"weight": said}
    _nothing_private(records, shown, logged, path, "gradients", f"weight: {said}")


@pytest.mark.parametrize("where", ["layout", "norm"])
@pytest.mark.parametrize("text, said", [
    ("the shard;  is\non another host", "ValueError: the shard, is on another host"),
    ("word " * 60, "ValueError: " + ("word " * 60)[:187] + "…"),
], ids=["short", "long"])
def test_a_gradients_own_reading_error_the_cleaner_keeps_reads_as_before(where, text, said):
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _gradient_that_raises(text, where, sink)
    assert sink.records[0]["grads_not_read"] == {"weight": f"reading it raised {said}"}


def _attention_call_that_raises(text, sink, monkeypatch):
    from _attention_kernels import SdpaKernel
    from tensorquill import probe
    from test_attention_reader import PROBE, Toy

    def raises(*args, **kwargs):
        raise ValueError(text)

    monkeypatch.setattr(probe, "_attention_stats", raises)
    with tq.init(Toy(SdpaKernel), run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None,
                 probe=PROBE, probe_every=2) as session:
        for _ in range(2):
            session.step()


@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_an_attention_calls_own_error_is_cleaned_in_every_output(tmp_path, monkeypatch, planted):
    text, replacement = _PLANTED[planted]
    sink = tq.MemorySink()
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        _attention_call_that_raises(text, sink, monkeypatch)
    [probe] = [row["probe"] for row in sink.records if "probe" in row]
    assert probe["attention"] == {"blocks.0": {"error": replacement}, "blocks.1": {"error": replacement}}
    path = write(tmp_path / "said.rank0.jsonl", sink.records)
    built = tq.build_evidence(sink.records)
    printed, _ = _cli(path)
    for blob in (json.dumps(sink.records), json.dumps(built), path.parent.joinpath("rank.json").read_text(), printed,
                 " ".join(str(w.message) for w in shown)):
        assert "alice-private" not in blob and "planted-value" not in blob, blob


def test_an_attention_calls_error_the_cleaner_keeps_reads_as_before(monkeypatch):
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _attention_call_that_raises("5-D query;  see\ntorch.topk and data/train.jsonl", sink, monkeypatch)
    [probe] = [row["probe"] for row in sink.records if "probe" in row]
    said = {"error": "ValueError: 5-D query;  see\ntorch.topk and data/train.jsonl"}
    assert probe["attention"] == {"blocks.0": said, "blocks.1": said}


def _probe_that_raises(text, sink):
    def probe(model):
        raise ValueError(text)

    model = nn.Linear(2, 1)
    with tq.init(model, run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None, probe=probe,
                 probe_every=1) as session:
        session.step()


@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_a_failed_probes_error_is_cleaned_in_every_written_output(tmp_path, planted):
    text, replacement = _PLANTED[planted]
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _probe_that_raises(text, sink)
    [probe] = [row["probe"] for row in sink.records if "probe" in row]
    assert probe == {"error": replacement}
    path = write(tmp_path / "said.rank0.jsonl", sink.records)
    built = tq.build_evidence(sink.records)
    printed, cli = _cli(path)
    reason = _reason(built, "probe")
    assert reason.endswith(f"the first at step 0: {replacement}") and _reason(cli, "probe") == reason, reason
    for blob in (json.dumps(sink.records), json.dumps(built), path.parent.joinpath("rank.json").read_text(), printed):
        assert "alice-private" not in blob and "planted-value" not in blob, blob


def test_a_failed_probes_error_the_cleaner_keeps_reads_as_before():
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _probe_that_raises("the batch;  is\nempty, see data/train.jsonl", sink)
    [probe] = [row["probe"] for row in sink.records if "probe" in row]
    assert probe == {"error": "ValueError: the batch;  is\nempty, see data/train.jsonl"}


def test_a_gradients_own_reading_error_is_kept_bounded_and_never_in_part():
    from tensorquill.capture_gradients import _raised, _written

    assert len(_raised(ValueError("word " * 200_000))) < 4200
    text = "cannot open /gpfs/alice-private/" + "x" * 5000 + "/home/shard.bin " + "word " * 10
    assert "alice-private" not in _written(_raised(ValueError(text)))


@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_an_attention_readers_own_name_is_cleaned_as_the_key_of_its_failed_note(planted):
    from _attention_kernels import KernelReader
    from test_attention_reader import PROBE, Toy

    text, replacement = _PLANTED[planted]

    class Noted(KernelReader):
        note = 5

    reader = Noted()
    reader.name = text
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tq.init(Toy(), run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None, probe=PROBE,
                     probe_every=2, attention_readers=[reader]) as session:
            for _ in range(2):
                session.step()
    [probe] = [row["probe"] for row in sink.records if "probe" in row]
    assert probe["attention_note_failed"] == {replacement: "its note raised TypeError: expected a text note"}
    assert "alice-private" not in json.dumps(sink.records) and "planted-value" not in json.dumps(sink.records)


@pytest.mark.parametrize("planted", sorted(_PLANTED))
def test_a_failed_probes_error_is_cleaned_in_its_replica_comparison_copy(planted):
    from tensorquill.probe import _finish_attention

    text, replacement = _PLANTED[planted]
    probe = {"error": f"ValueError: {text}", "replica_probe": {"group": [0, 1], "error": f"ValueError: {text}"}}
    _finish_attention(probe)
    assert probe == {"error": replacement, "replica_probe": {"group": [0, 1], "error": replacement}}


@pytest.mark.parametrize("split", ["https://alice:4321 @example.com/x", "https://alice :4321@example.com/x",
                                   "https://alice :4321", "https://alice:4321 &host=example.com",
                                   "https://alice:4321 ?q=1", "https://alice:4321 #frag", "https://alice:4321 ;x"])
def test_a_credential_the_cleaner_reads_by_what_follows_it_is_not_written_when_the_bound_cuts_that_off(split):
    from tensorquill.capture_gradients import _raised, _written

    head = "https://" + "u" * 3960 + ":pw@example.com/x "
    for pad in range(40, 120):
        said = _written(_raised(ValueError(head + "w" * pad + " " + split + " tail" * 20)))
        assert "4321" not in said and "alice" not in said, (pad, said)


def test_the_mark_the_bound_keeps_for_the_cleaner_is_never_written():
    from tensorquill.capture_gradients import _raised, _written

    kept = _raised(ValueError("a few words then " + "x" * 5000 + " me@example.com"))
    assert kept.endswith(" … @"), kept[-40:]
    assert _written(kept) == "reading it raised ValueError: a few words then …"
