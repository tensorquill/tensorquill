"""Setup is observed once, on the training host. A restart can change it."""

import json
import platform

import pytest
import torch

import tensorquill as tq


def test_startup_records_resolved_options_without_initializing_cuda(tmp_path, monkeypatch):
    attempted = []

    def refuse():
        attempted.append(True)
        raise AssertionError("capture initialized CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    sink = tq.JsonlSink(tmp_path / "setup.rank0.jsonl")
    with tq.init(model, run_id="setup", sink=sink, every=3, layers=["0"], weights=7,
                 updates=True, auto_step=False, data_wait=True, replica_every=25,
                 probe_every=6, pinned_flush=False) as session:
        written = json.loads((tmp_path / "setup.run.json").read_text())
        assert written == session.manifest
        assert written["python_version"] == platform.python_version()
        expected = {
            "mode": "full", "every": 3, "layers": ["0"], "grads": 1, "weights": 7,
            "updates": True, "system": False, "data_wait": True, "auto_step": False,
            "probe": False, "probe_every": 6, "replica": False, "replica_every": 25,
            "token_entropy": False, "frozen_check": False,
            "pinned_flush_requested": False, "pinned_flush_resolved": False,
        }
        assert {k: written["capture"][k] for k in expected} == expected
        assert written["pinned_flush"] is session.pinned_flush is False
        assert "pinned_flush_fallback" not in written["capture"]
    with tq.init(model, sink=tq.MemorySink()) as session:
        options = session.manifest["capture"]
        assert options["layers"] == "blocks" and options["weights"] == 50
        assert options["pinned_flush_requested"] == "default"
        assert options["pinned_flush_resolved"] is session.pinned_flush is False
    assert attempted == []


def test_reader_selection_is_frozen_before_the_first_batch(tmp_path):
    from types import SimpleNamespace

    from tensorquill.data import dataset_info

    model = torch.nn.Linear(2, 2)
    path = tmp_path / "late.rank0.jsonl"
    with tq.init(model, run_id="late", auto_step=False, start_step=12_480,
                 sink=tq.JsonlSink(path)) as session:
        initial = (tmp_path / "late.run.json").read_bytes()
        setup = json.loads(initial)
        assert setup["readers"] == {
            "gradient": ["megatron"], "router": [], "dataset": ["huggingface"],
            "checkpoint": ["huggingface", "accelerate", "lightning", "peft", "torchdata"],
            "attention": [], "update": [], "tensor": ["torchao", "transformer_engine"],
        }
        assert setup["capture"]["reader_overrides"] == []
        assert setup["capture"]["reader_matches"] == {}
        dataset = dataset_info(SimpleNamespace(_fingerprint="late-revision"), session=session)
        session.data([0], dataset=dataset)
        session.step()
        assert session.manifest == setup
    row, = tq.load_records(path)
    assert row["step"] == 12_480 and row["data"]["dataset"]["revision"] == "late-revision"
    assert b"late-revision" not in initial
    assert (tmp_path / "late.run.json").read_bytes() == initial


def test_explicit_reader_choices_disable_or_replace_each_family():
    from abc import ABC
    from functools import partial
    from types import MethodType

    from test_router_readers import Sparse, _entry
    from tensorquill.readers.huggingface import HuggingFaceAttentionReader
    from tensorquill.readers.megatron import MegatronGradientReader
    from tensorquill.readers.torchdata import TorchDataCheckpointReader
    from tensorquill.router_registry import register

    class Conversion:
        name = "represented"

        def matches(self, tensor_type):
            return False

        def to_plain_float(self, tensor):
            raise AssertionError("conversion must wait for a matching tensor")

    class Corpus:
        name = "corpus"

        @staticmethod
        def read(dataset, *, fields):
            return {}

    class Update:
        name = "delta"

        def after(self, optimizer, before):
            raise AssertionError("reading an optimizer during setup")

    def custom(optimizer):
        raise AssertionError("reading an optimizer during setup")

    class Delta:
        @staticmethod
        def after(optimizer, before):
            return {}

    class Hostile(type):
        __hash__ = None

        @property
        def __name__(cls):
            raise AssertionError("an update reader's metaclass descriptor was invoked")

    class Change(Delta, metaclass=Hostile):
        pass

    class Named(Delta, ABC):
        name = "default"

    class Inherited(Named):
        pass

    class Child(Named):
        name = None

    comparisons = []

    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            comparisons.append(other)
            raise RuntimeError("an update reader's dictionary key was compared")

    named = Named()
    named.name = "custom-change"
    shadowed = Inherited()
    shadowed.name = None
    unusual = Named()
    unusual.__dict__ = {Key("name"): "ignored"}

    model = Sparse()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    datasets = [Corpus]
    bound = MethodType(partial(lambda owner, optimizer: {}), object())
    updates = {optimizer: Update(), torch.optim.Adam: custom, torch.optim.SGD: bound,
               torch.optim.AdamW: Delta, torch.optim.RMSprop: Change(),
               torch.optim.Adagrad: named, torch.optim.Adadelta: Inherited(),
               torch.optim.Adamax: Child, torch.optim.ASGD: Child(), torch.optim.RAdam: shadowed,
               torch.optim.Rprop: unusual}
    with tq.init(model, sink=tq.MemorySink(), routers="auto", router_readers=register(_entry()),
                 probe=lambda model: model(torch.ones(2, 3)), gradient_readers=[MegatronGradientReader],
                 attention_readers=[HuggingFaceAttentionReader()], tensor_readers=[Conversion()],
                 dataset_readers=datasets, checkpoint_readers=(TorchDataCheckpointReader,),
                 updates=True, update_readers=updates) as session:
        datasets.clear()
        updates.clear()
        expected = {
            "gradient": ["megatron"],
            "router": ["Mixtral", "OLMoE", "Qwen2-MoE", "Qwen3-MoE", "Qwen3-Next", "Qwen3.5-MoE",
                       "Llama 4", "DeepSeek-V3", "Granite-MoE", "local"],
            "dataset": ["corpus"], "checkpoint": ["torchdata"],
            "attention": ["huggingface"],
            "update": ["delta", "custom", "partial", "Delta", "Change", "custom-change", "default",
                       "Child", "Child", "Inherited", "default"],
            "tensor": ["represented"],
        }
        assert comparisons == []
        assert session.manifest["readers"] == expected
        capture = session.manifest["capture"]
        assert capture["reader_overrides"] == list(expected)
        assert capture["reader_matches"] == {"router": ["local"]}
        assert capture["probe"] is True
        assert (capture["mode"], capture["grads"], capture["weights"]) == ("routers", 0, 0)
    with tq.init(model, sink=tq.MemorySink(), gradient_readers=(), router_readers=[], dataset_readers=(),
                 checkpoint_readers=(), attention_readers=(), update_readers={}, tensor_readers=[]) as session:
        assert session.manifest["readers"] == dict.fromkeys(expected, [])
        assert session.manifest["capture"]["reader_overrides"] == list(expected)
        assert session.manifest["capture"]["reader_matches"] == {}


def test_restart_preserves_local_drift_and_the_earliest_creation_time(tmp_path, monkeypatch):
    from tensorquill import manifest

    path = tmp_path / "move.run.json"

    def start(at, device, python, size, setting):
        monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", setting)
        current = manifest.build_manifest(
            run_id="move", project="p", name="trial", run_id_source="explicit", created_at=at,
            hardware={"accelerator": {"value": device}}, world_size=size,
        )
        current.update(python_version=python, torch_version="2.6", sdk_version="0.1")
        assert manifest.write_manifest(path, current)
        return json.loads(path.read_bytes())

    first = "2026-12-01T10:00:00+04:00"
    start(first, "A", "3.11", 2, "1")
    restart = start("2026-12-01T07:00:00Z", "B", "3.12", 4, "2")
    assert restart["created_at"] == first
    assert restart["earlier_attempts"] == [{
        "hardware": {"accelerator": {"value": "A"}}, "python_version": "3.11",
        "torch_version": "2.6", "sdk_version": "0.1", "world_size": 2,
    }]
    assert restart["hardware"]["accelerator"] == {"value": "B"}
    key = "os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')"
    settings = restart["numerical_settings"]
    assert settings["settings"][key] == {"value": "2"}
    assert settings["earlier_starts"][0]["settings"][key] == {"value": "1"}
    earlier = "2026-11-01T10:00:00Z"
    same = start(earlier, "B", "3.12", 4, "2")
    assert same["created_at"] == earlier
    assert same["numerical_settings"]["starts"] == 2
    assert same["earlier_attempts"] == restart["earlier_attempts"]
    path.write_text(json.dumps(dict(same, created_at="invalid")))
    moved = start(first, "B", "3.13", 4, "2")
    assert moved["created_at"] == first and moved["numerical_settings"]["starts"] == 3
    assert [entry["python_version"] for entry in moved["earlier_attempts"]] == ["3.11", "3.12"]
    assert manifest.manifest_to_send(moved) == (moved, None)

    for switch, size in (("/home/private-operator", "/home/private-cluster"), (1, True), (0, -1)):
        path.write_text(json.dumps({"run_id": "move", "pinned_flush": switch, "world_size": size,
                                    "sdk_version": "0.0", "torch_version": ["bad"], "hardware": "bad"}))
        current = start(first, "B", "3.12", 4, "2")
        raw = path.read_bytes()
        assert b"private-" not in raw
        assert current["earlier_attempts"] == [{"sdk_version": "0.0"}]
        assert manifest.read_manifest(path) == current
        assert manifest.manifest_to_send(current) == (current, None)


def test_repeated_and_oversized_attempts_keep_the_first_and_latest(tmp_path):
    from tensorquill import manifest

    path = tmp_path / "many.run.json"
    for index in range(21):
        setup = manifest.build_manifest(
            run_id="many", run_id_source="explicit", project="p", name="n",
            hardware={"memory_per_device_bytes": {"value": [2**36] * 64},
                      **{k: {"value": f"gpu-{index} " + "🙂" * 44} for k in (
                          "platform", "machine", "runtime_version", "accelerator")}},
        )
        setup.update(python_version="3.12", sdk_version="0.1", torch_version="2.6")
        for _ in range(2):
            assert manifest.write_manifest(path, setup)
        written = json.loads(path.read_bytes())
        assert written["numerical_settings"]["starts"] == 2 * (index + 1)
        earlier = written.get("earlier_attempts", [])
        assert len(earlier) <= 8 and written.get("earlier_attempts_left_out", 0) == index - len(earlier)
        assert len(json.dumps(earlier, ensure_ascii=False, separators=(",", ":")).encode()) <= 6_144
        if index:
            assert earlier[0]["hardware"]["accelerator"]["value"].startswith("gpu-0 ")
            assert earlier[-1]["hardware"]["accelerator"]["value"].startswith(f"gpu-{index - 1} ")
    # An unwritable restart must not report the previous settings as the current ones.
    import os
    import warnings
    from unittest.mock import patch

    prior = path.read_bytes()
    with patch.object(os, "replace", side_effect=PermissionError("read only")), warnings.catch_warnings():
        warnings.simplefilter("error")
        with tq.init(torch.nn.Linear(2, 2), run_id="many", every=9, auto_step=False,
                     sink=tq.JsonlSink(tmp_path / "many.rank0.jsonl")) as session:
            session.step()
            assert session.manifest["capture"]["every"] == 9
    assert path.read_bytes() == prior
    assert len(tq.load_records(tmp_path / "many.rank0.jsonl")) == 1


def test_local_restart_reaches_the_store_with_the_same_setup(toy_moe, tmp_path, monkeypatch):
    from test_manifest_redaction_and_budget import large_config
    from test_run_manifest import real_server, streamed

    store = tmp_path / "store"
    server = real_server(store)
    try:
        path = tmp_path / "local" / "move.run.json"
        monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
        streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "move")
        before = json.loads(path.read_bytes())
        assert (store / "runs/move/run.json").read_bytes() == path.read_bytes()
        before["hardware"] = {"accelerator": {"not_read": "device unavailable"}}
        before["python_version"] = "3.11.0"
        before["torch_version"] = "2.6.0"
        before["world_size"] = "/home/private-cluster"
        path.write_text(json.dumps(before))
        monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "2")
        streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "move", start_step=10, dataset_readers=[],
                 config=large_config("🙂\0"), tags=["🙂" * 64] * 100, name="x" * 10_000)
        raw = path.read_bytes()
        assert raw == (store / "runs/move/run.json").read_bytes() and len(raw) <= 60_000
        latest = json.loads(raw)
        assert latest["python_version"] == platform.python_version()
        assert latest["readers"]["dataset"] == [] and latest["capture"]["reader_overrides"] == ["dataset"]
        assert latest["config"]["seed"] == 2**127 + 1 and latest["config"]["lr"] == 0.01
        assert b"private-" not in raw
        previous, = latest["earlier_attempts"]
        assert previous["hardware"] == before["hardware"] and previous["torch_version"] == "2.6.0"
        assert previous["python_version"] == "3.11.0" and previous["pinned_flush"] is False
        assert "world_size" not in previous
        earlier, = latest["numerical_settings"]["earlier_starts"]
        assert earlier["settings"]["os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')"] == {"value": "1"}

        # A world size outside the supported range must not cost the stream its whole manifest.
        for run, size in (("oversized", 10**400), ("limit", 100_000)):
            path = tmp_path / "local" / f"{run}.run.json"
            prior = {"run_id": run, "sdk_version": "0.0", "world_size": size,
                     "earlier_attempts": [{"sdk_version": "older", "world_size": 100_001}]}
            path.write_text(json.dumps(prior))
            streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, run)
            raw = path.read_bytes()
            saved = store / "runs" / run / "run.json"
            assert saved.is_file() and saved.read_bytes() == raw
            older, previous = json.loads(raw)["earlier_attempts"]
            assert previous == ({"sdk_version": "0.0", "world_size": 100_000}
                                if run == "limit" else {"sdk_version": "0.0"})
            assert older == {"sdk_version": "older"}
    finally:
        assert server.terminate() == 0


def test_pinned_fallback_reaches_the_store_on_close_and_replay(tmp_path):
    import warnings

    from test_run_manifest import real_server
    from test_send_command import _rank0, send
    from tensorquill.sink import read_end_marker

    class FailedClose(tq.JsonlSink):
        def close(self):
            super().close()
            raise OSError("sink close failed")

    local = tmp_path / "local"
    live = tmp_path / "live"
    replay = tmp_path / "replay"
    server = real_server(live)
    try:
        for run, sink, requested in (("normal", tq.JsonlSink, False), ("fell-back", tq.JsonlSink, True),
                                     ("stopped", FailedClose, True)):
            path = local / f"{run}.rank0.jsonl"
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with tq.init(torch.nn.Linear(2, 2), sink=sink(path), run_id=run, auto_step=False,
                             pinned_flush=requested, endpoint=server.endpoint) as session:
                    session.step()
                    assert session.manifest["pinned_flush"] is requested
                    assert session.manifest["capture"]["pinned_flush_requested"] is requested
                    assert session.manifest["capture"]["pinned_flush_resolved"] is requested
                    assert session.pinned_flush is False
            end = read_end_marker(path)
            assert end["attempt"] == session.attempt
            assert end["state"] == ("capture_stopped" if run == "stopped" else "closed")
            assert end.get("pinned_flush_fallback") is (True if requested else None)
            assert "pinned_flush_fallback" not in session.manifest["capture"]
    finally:
        assert server.terminate() == 0
    server = real_server(replay)
    try:
        result = send(tmp_path, str(local), "--endpoint", server.endpoint, "--from-start")
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        assert server.terminate() == 0
    for store in (live, replay):
        for run in ("normal", "fell-back", "stopped"):
            ended = _rank0(store, run)["ended"]
            assert ended.get("pinned_flush_fallback") is (None if run == "normal" else True)
            if run == "stopped":
                assert ended["state"] == "capture_stopped" and ended["reason"] == "sink_error"


def test_setup_bounds_observations_before_attachment(tmp_path):
    from test_router_readers import Sparse, _entry
    from tensorquill import manifest
    from tensorquill.readers.megatron import MegatronGradientReader

    def compact(item):
        return json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode()

    hidden = "model./home/private-user/gate"
    with tq.init(Sparse(), sink=tq.MemorySink(), routers="auto", router_readers=[_entry(family=hidden)]) as session:
        setup = session.manifest
        assert b"private-user" not in compact(setup)
        assert setup["readers"]["router"] == setup["capture"]["reader_matches"]["router"]
    for length in (62, 63):
        family = "x" * length
        with tq.init(Sparse(), sink=tq.MemorySink(), routers="auto", router_readers=[_entry(family=family)]) as session:
            setup = session.manifest
            if length == 62:  # The two JSON quotes fill the 64-byte allowance.
                assert setup["readers"]["router"] == [family]
                assert setup["capture"]["reader_matches"] == {"router": [family]}
            else:
                assert family.encode() not in compact(setup)
                assert setup["capture"]["reader_matches"] == {}
                assert setup["omissions_and_redactions"]["counts"]["setup_fields_omitted"] == 2

    class Change:
        @property
        def name(self):
            raise AssertionError("an update reader's descriptor was invoked")

        def after(self, optimizer, before):
            return {}

    readers = [type(f"Reader{i}", (MegatronGradientReader,), {"name": f"{i}_" + "x" * 56}) for i in range(30)]
    model = torch.nn.ModuleDict({"/home/private-layer": torch.nn.Linear(1, 1)})
    with tq.init(model, sink=tq.MemorySink(), layers=["/home/private-layer"],
                 gradient_readers=readers, updates=True, update_readers={torch.optim.SGD: Change()}) as session:
        setup = session.manifest
        assert setup["capture"]["layers"] == ["<redacted:private_path>"]
        assert b"private-layer" not in compact(setup)
        names = setup["readers"]
        assert names["gradient"][0] == "0_" + "x" * 56
        assert names["dataset"] == ["huggingface"]
        assert names["checkpoint"] == ["huggingface", "accelerate", "lightning", "peft", "torchdata"]
        assert names["update"] == ["Change"] and names["attention"] == names["router"] == []
        assert len(compact(names)) <= 768 and len(compact(setup["capture"])) <= 768
        counts = setup["omissions_and_redactions"]["counts"]
        assert counts["setup_fields_omitted"] == 30 - len(names["gradient"])
        assert counts["redacted_private_path"] == 1

    calls = []

    def select(name, module):
        calls.append(name)
        return True

    layers = [f"layer{i}-" + "🙂" * 100 for i in range(80)]
    wide = torch.nn.ModuleDict({key: torch.nn.Linear(1, 1) for key in layers})
    with tq.init(wide, sink=tq.MemorySink(), layers=select, probe_every=10**5000) as session:
        assert calls == layers
        setup = session.manifest
        assert len(compact(setup["capture"])) <= 768
        kept = setup["capture"]["layers"]
        assert 0 < len(kept) <= 64 and all(len(compact(name)) <= 128 for name in kept)
        assert "probe_every" not in setup["capture"]
        assert setup["omissions_and_redactions"]["counts"]["setup_fields_omitted"] == 81 - len(kept)

    # Fill the individual reader, capture, label and tag budgets together.
    run = "a" * 171
    modules = {f"l{i:03}": torch.nn.Linear(1, 1) for i in range(59)}
    readers = [type(f"G{i}", (MegatronGradientReader,), {"name": chr(97 + i) * size})
               for i, size in enumerate([56] * 9 + [26])]
    tags = [f"{i:02}" + "t" * 60 for i in range(15)] + ["t" * 45]
    assert len(compact(tags)) == 1024
    for supplied in (tags, tags + ["extra"] * 10):
        sink = tq.JsonlSink(tmp_path / f"{run}.rank0.jsonl")
        with tq.init(torch.nn.ModuleDict(modules), run_id=run, role="🙂" * 64, project="\0" * 128,
                     name="n" * 254, group="g" * 254, layers=list(modules), gradient_readers=readers,
                     tags=supplied, config={"api_token": "private"}, sink=sink, quiet=True) as session:
            setup = session.manifest
        assert setup["capture"]["pinned_flush_requested"] == "default"
        assert setup["capture"]["pinned_flush_resolved"] is False
        assert setup["capture"]["layers"] == list(modules)
        assert setup["readers"]["gradient"] == [r.name for r in readers]
        assert 0 < len(setup["tags"]) < len(tags) and setup["tags"] == tags[:len(setup["tags"])]
        missing = len(supplied) - len(setup["tags"])
        assert setup["tags_omitted"] == missing
        ledger = setup["omissions_and_redactions"]
        assert ledger["counts"] == {"redacted_credential": 1, "tags_omitted": missing}
        assert ledger["additional_paths_omitted"] == missing
        core = {k: v for k, v in setup.items()
                if k not in ("hardware", "config", "numerical_settings", "omissions_and_redactions")}
        assert len(compact(core)) <= 4500
        assert len(compact(setup["readers"])) <= 768 and len(compact(setup["capture"])) <= 768
        assert compact(setup) == (tmp_path / f"{run}.run.json").read_bytes()
        assert manifest.manifest_to_send(setup) == (setup, None)


def test_pinned_fallback_preserves_the_training_exception(tmp_path):
    from tensorquill.sink import read_end_marker

    path = tmp_path / "raised.rank0.jsonl"
    marker = tmp_path / "raised.rank0.end.json"
    with pytest.warns(RuntimeWarning, match="pinned flush"), pytest.raises(ValueError, match="training failed"):
        with tq.init(torch.nn.Linear(1, 1), run_id="raised", sink=tq.JsonlSink(path), pinned_flush=True) as session:
            assert session.pinned_flush is False
            raise ValueError("training failed")
    end = read_end_marker(path)
    assert end["pinned_flush_fallback"] is True
    assert end["outcome"] == "raised" and end["exception"] == "ValueError"
    data = json.loads(marker.read_text())
    for invalid in (False, 1, "true", None):
        marker.write_text(json.dumps(dict(data, pinned_flush_fallback=invalid)))
        assert "pinned_flush_fallback" not in read_end_marker(path)
