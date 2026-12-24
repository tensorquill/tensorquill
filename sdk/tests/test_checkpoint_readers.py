"""Checkpoint evidence through standalone helpers, sessions and the independent judge."""

import copy
import json
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import tensorquill as tq


class Position:
    name = "position"

    @staticmethod
    def data_key(key):
        return True if key == "cursor" else None


def test_checkpoint_selection_and_run_manifest(tmp_path, monkeypatch):
    from tensorquill.readers.lightning import LightningCheckpointReader

    state = {"loops": {}, "nested": {"my_loops": 42}, "cursor": 1}

    def keys(plan):
        note = tq.checkpoint_manifest(state, checkpoint_readers=plan)
        return note["components"].get("data", {}).get("keys", [])

    assert keys(None) == ["loops", "nested.my_loops"]
    assert keys([]) == []
    assert keys([Position]) == ["cursor"]
    assert keys((Position, LightningCheckpointReader)) == ["loops", "nested.my_loops", "cursor"]
    monkeypatch.chdir(tmp_path)
    class InstanceMethod:
        name = "needs-instance"

        def data_key(self, key):
            return True

    for invalid in ([InstanceMethod], [Position, Position], ["bad"], [Position()], [object], "position"):
        with pytest.raises(ValueError, match="checkpoint_readers"):
            tq.init(torch.nn.Linear(2, 2), checkpoint_readers=invalid)
    assert not list(tmp_path.iterdir())
    model = torch.nn.Linear(2, 2)
    choices = [Position, LightningCheckpointReader]
    with tq.init(model, run_id="choice", checkpoint_readers=choices, quiet=True, auto_step=False) as session:
        choices.clear()
        session.checkpoint(state)
        session.step()
    out = tmp_path / "tensorquill-out"
    assert json.loads((out / "choice.run.json").read_text())["readers"]["checkpoint"] == ["position", "lightning"]
    note = json.loads((out / "choice.rank0.jsonl").read_text())["checkpoint"]["save"]
    assert note["components"]["data"]["keys"] == ["loops", "nested.my_loops", "cursor"]
    with tq.init(model, run_id="choice", checkpoint_readers=[], quiet=True, start_step=1) as session:
        assert session.manifest["readers"]["checkpoint"] == []
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with tq.init(model, run_id="choice", checkpoint_readers=[Position], sink=tq.MemorySink()) as worker:
        assert worker.manifest is None


def _load(path, readers=None, model=None):
    sink = tq.MemorySink()
    if model is None:
        model = torch.nn.Linear(2, 2)
    with tq.init(model, auto_step=False, sink=sink, checkpoint_readers=readers) as session:
        session.checkpoint_files(path, event="load")
        session.step()
    return sink.records[0]["checkpoint"]["load"]


def test_checkpoint_readers_preserve_shipped_records(tmp_path):
    from tensorquill.readers.accelerate import AccelerateCheckpointReader
    from tensorquill.readers.huggingface import HuggingFaceCheckpointReader

    files = ["model.safetensors", "optimizer.pt", "random_states_model.bin", "dl_state_dict_model.bin"]
    for name in files:
        (tmp_path / name).touch()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        loaded = _load(tmp_path)
        assert not seen
    assert loaded["layout"] == {"data_optional": True}
    assert loaded["components"] == {name: {"files": [file]} for name, file in zip(
        ("model", "optimizer", "rng", "data"), files)}
    assert loaded["tensors"] == {"state": "unavailable", "why": "folder", "file": files[0], "refused": "short_file"}
    class Private:
        name = "private"

        @staticmethod
        def file_component(filename):
            return "data" if filename == files[0] else None

    assert _load(tmp_path, [Private, HuggingFaceCheckpointReader])["components"]["data"]["files"] == [files[0]]
    assert files[0] in _load(tmp_path, [HuggingFaceCheckpointReader, Private])["components"]["model"]["files"]
    state = tmp_path / "trainer_state.json"
    state.write_text('{"global_step":9}')
    trainer = _load(tmp_path, [HuggingFaceCheckpointReader])
    assert trainer["counters"] == {"global_step": 9}
    assert trainer["layout"] == {"steps_completed": 9}
    assert "counters" not in _load(tmp_path, [AccelerateCheckpointReader])
    state.write_text('{"global_step":true}')
    assert "counters" not in _load(tmp_path)
    note = tq.checkpoint_manifest({"pytorch-lightning_version": "2.6.6", "global_step": 5, "loops": {}})
    assert note["layout"] == {"rng_optional": True, "steps_completed": 5}
    assert _load(tmp_path, [])["components"] == {}
    for path, why in ((tmp_path / "missing", "missing"), ("s3://bucket/key", "remote"), (state, "unreadable")):
        assert _load(path)["contents"] == {"state": "unavailable", "why": why}


class LocalFolder:
    name = "lab"

    @staticmethod
    def file_component(filename):
        return {"weights.blob": "model", "momentum.blob": "optimizer", "position.json": "data"}.get(filename)

    @staticmethod
    def layout(manifest, *, read_json):
        if "data" not in manifest["components"]:
            return None
        facts = {"rng_optional": True}
        if read_json is not None:
            fields = read_json("position.json")
            if not fields:
                return "missing count"
            facts["steps_completed"] = fields["updates"]
        return facts


def _folder(path):
    (path / "weights.blob").touch()
    (path / "momentum.blob").touch()
    (path / "position.json").write_text('{"updates":10}')


def _resuming(note):
    from test_checkpoint_load_position import FIRST, SECOND, rows

    return rows([(FIRST, range(10)), (SECOND, range(10, 14))], {(SECOND, 10): note})


def _independent(records):
    code = """
import sys, json
sys.modules.update(dict.fromkeys(('torch', 'transformers', 'accelerate', 'lightning', 'peft')))
from tensorquill import build_evidence
out = build_evidence(json.load(sys.stdin))
assert 'test_checkpoint_readers' not in sys.modules
print(json.dumps([out['incidents'], out.get('not_checked', [])]))
"""
    return json.loads(subprocess.check_output([sys.executable, "-c", code], input=json.dumps(records), text=True))


def test_custom_checkpoint_folder_survives_a_separate_judge(tmp_path):
    _folder(tmp_path)
    custom = _load(tmp_path, [LocalFolder])
    assert custom["layout"] == {"rng_optional": True, "steps_completed": 10}
    incidents, skipped = _independent(_resuming(custom))
    assert incidents == [] and not [n for n in skipped if n["check"] == "resume_state"]
    plain = _load(tmp_path)
    assert plain["contents"] == {"state": "unavailable", "why": "layout"}
    incidents, skipped = _independent(_resuming(plain))
    assert not incidents
    assert any(n["check"] == "resume_state" and "none of its files" in n["reason"] for n in skipped)


def test_checkpoint_history_and_statements_agree():
    from tensorquill.evidence import RankJudge
    from test_checkpoint_load_position import _load_at_20, _findings, _listed, COMPONENTS, SCHEDULED

    def same(records, stated):
        a, b = RankJudge(), RankJudge()
        for row, new in zip(records, stated):
            a.feed([row])
            b.feed([new])
            assert json.dumps(a.evidence(), sort_keys=True) == json.dumps(b.evidence(), sort_keys=True)
        assert a.evidence() == tq.build_evidence(records)

    for saves in ((), (8,), (8, 12)):
        rows = _load_at_20(SCHEDULED, lightning=True, counters={"global_step": 10}, save=SCHEDULED, saves=saves)
        stated = copy.deepcopy(rows)
        note = stated[20]["checkpoint"]["load"]
        note.pop("other")
        note["layout"] = {"rng_optional": True, "steps_completed": 10}
        same(rows, stated)
        if not saves:
            assert "resume_lr" not in _listed(tq.build_evidence(stated))
            note["layout"] = {}
            assert "resume_lr" in _listed(tq.build_evidence(stated))
    components = {"optimizer": {}, "model": {}, "rng": {"files": ["random_states_0.pkl"]}}
    rows = _resuming({"components": components})
    assert not _findings(tq.build_evidence(rows), 10)
    stated = copy.deepcopy(rows)
    stated[10]["checkpoint"]["load"]["layout"] = {"data_optional": True}
    same(rows, stated)
    stated[10]["checkpoint"]["load"]["layout"] = {}
    assert _findings(tq.build_evidence(stated), 10) == [("data", "missing")]
    rows[9]["checkpoint"] = {"save": {"components": components, "after_step": 9}}
    del rows[10]["checkpoint"]
    assert _findings(tq.build_evidence(rows), 10) == [("data", "missing")]
    assert _independent(rows)[0] == tq.build_evidence(rows)["incidents"]
    save = rows[9]["checkpoint"]["save"]
    save["components"] = {"optimizer": {}, "model": {}, "data": {}}
    save["other"] = ["pytorch-lightning_version"]
    stated = copy.deepcopy(rows)
    new_save = stated[9]["checkpoint"]["save"]
    del new_save["other"]
    new_save["layout"] = {"rng_optional": True}
    same(rows, stated)
    assert not _findings(tq.build_evidence(stated), 10)


def test_checkpoint_layout_requires_usable_evidence(tmp_path):
    from test_checkpoint_load_position import _findings

    for layout in (None, True, {"rng_optional": 1}, {"steps_completed": False},
                   {"steps_completed": -1}, {"steps_completed": 2**63}, {"unknown": True}):
        rows = _resuming({"components": {"model": {}}, "layout": layout})
        ev = tq.build_evidence(rows)
        assert not _findings(ev, 10)
        assert any(item["check"] == "resume_state" and "layout" in item["reason"] for item in ev["not_checked"])
    _folder(tmp_path)

    class Conflict:
        name = "conflict"

        @staticmethod
        def layout(manifest, *, read_json):
            assert read_json("../position.json") is None
            manifest.clear()
            return {"steps_completed": 42}

    with pytest.warns(RuntimeWarning, match="conflicts with lab"):
        note = _load(tmp_path, [LocalFolder, Conflict])
    assert note["layout"] == {} and note["components"]
    why = note["contents"]["why"]
    assert "lab" in why and "conflict" in why and "steps_completed" in why
    (tmp_path / "position.json").write_bytes(b" " * (2**20) + b'{"updates":10}')
    with pytest.warns(RuntimeWarning, match="missing count"):
        assert "missing count" in _load(tmp_path, [LocalFolder])["contents"]["why"]

    class Unconditional:
        name = "unconditional"

        @staticmethod
        def layout(manifest, *, read_json):
            return {"steps_completed": 7}

    for path in (tmp_path / "absent", "s3://example", tmp_path):
        assert _load(path, [Unconditional])["layout"] == {}


def test_checkpoint_failure_is_named_and_local(tmp_path):
    _folder(tmp_path)

    class Broken:
        name = "bad"

        @staticmethod
        def file_component(name):
            raise RuntimeError(torch.tensor(4.))

        @staticmethod
        def data_key(key):
            return "unknown cursor"

    for mode in ("always", "error"):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter(mode)
            sink = tq.MemorySink()
            with tq.init(torch.nn.Linear(2, 2), sink=sink, auto_step=False,
                         checkpoint_readers=[Broken, LocalFolder]) as session:
                for _ in range(2):
                    session.checkpoint_files(tmp_path, event="load")
                    session.step()
        if mode == "always":
            assert sum("checkpoint reader bad" in str(w.message) for w in seen) == 1
        for record in sink.records:
            load = record["checkpoint"]["load"]
            assert load["components"] == {} and load["layout"] == {}
            reason = load["contents"]["why"]
            assert "bad" in reason and "RuntimeError" in reason and "tensor(" not in reason
            assert any(item["check"] == "resume_state" and reason in item["reason"]
                       for item in tq.build_evidence([record]).get("not_checked", []))
            incidents, skipped = _independent(_resuming(load))
            assert not incidents and any(reason in item["reason"] for item in skipped)
    class Fault:
        def __get__(self, instance, owner):
            raise LookupError("field unavailable")

    class Inaccessible(Position):
        name = "inaccessible"
        layout = Fault()

    with pytest.warns(RuntimeWarning, match="inaccessible.*LookupError"):
        note = tq.checkpoint_manifest({"cursor": 1}, checkpoint_readers=[Inaccessible])
    assert "inaccessible" in note["contents"]["why"] and "data" in note["components"]
    with pytest.warns(RuntimeWarning, match="checkpoint reader bad"):
        note = tq.checkpoint_manifest({"cursor": 1}, checkpoint_readers=[Broken, Position])
    assert not note["components"] and "unknown cursor" in note["contents"]["why"]

    class Selective:
        name = "selective"

        @staticmethod
        def data_key(key):
            return "unknown cursor" if key == "cursor" else None

        @staticmethod
        def file_component(filename):
            return "unknown weights" if filename == "weights.blob" else None

    state = {"optimizer": {"state": {}, "param_groups": []}, "cursor": 1, "global_step": 7}
    with pytest.warns(RuntimeWarning, match="unknown cursor"):
        note = tq.checkpoint_manifest(state, checkpoint_readers=[Selective, Position])
    assert "optimizer" in note["components"] and note["counters"] == {"global_step": 7}
    assert "data" not in note["components"] and note["layout"] == {}
    with pytest.warns(RuntimeWarning, match="unknown weights"):
        load = _load(tmp_path, [Selective, LocalFolder])
    assert set(load["components"]) == {"data", "optimizer"} and load["layout"] == {}
    incidents, skipped = _independent(_resuming(load))
    assert not incidents and any("unknown weights" in item["reason"] for item in skipped)


def test_checkpoint_saved_names_and_config_identity(tmp_path):
    from tensorquill.readers.peft import PeftCheckpointReader

    class Renamed:
        name = "translated"

        @staticmethod
        def saved_names(model, names):
            return {key: "saved_" + key for key in names}

    class ModelLayout:
        name = "model_layout"

        @staticmethod
        def layout(manifest, *, read_json):
            if "model" in manifest["components"]:
                return {"rng_optional": True}

    class Ambiguous(Renamed):
        name = "ambiguous"

        @staticmethod
        def saved_names(model, names):
            return dict.fromkeys(names, "saved_weight")

    model = torch.nn.Linear(2, 2)
    raw = model.state_dict()
    assert tq.load_manifest(raw, model, model_state=raw, checkpoint_readers=[ModelLayout])[
        "layout"] == {"rng_optional": True}
    state = {"model": {"saved_weight": torch.ones(2, 2)}}
    got = tq.load_manifest(state, model, checkpoint_readers=[Renamed])
    assert got["tensors"]["state"] == "compared"
    assert got["tensors"]["missing"]["names"] == ["bias"]

    class CustomAdapter(PeftCheckpointReader):
        name = "translated"
        saved_names = staticmethod(Renamed.saved_names)

    assert tq.load_manifest(state, model, checkpoint_readers=[CustomAdapter]) == got
    with pytest.warns(RuntimeWarning, match="ambiguous"):
        note = tq.load_manifest(state, model, checkpoint_readers=[Ambiguous, Renamed])
    assert note["tensors"]["why"] == "checkpoint reader ambiguous (saved_names): invalid or colliding saved names"
    assert tq.load_manifest({"model": model.state_dict()}, model, checkpoint_readers=[Ambiguous])[
        "tensors"]["state"] == "compared"

    from types import SimpleNamespace
    model = torch.nn.Module()
    model.lora_A = torch.nn.ModuleDict({"run": torch.nn.Linear(2, 2, bias=False)})
    model.active_adapter = "run"
    model.peft_config = {"run": SimpleNamespace(r=2)}
    state = {"model": {"lora_A.weight": torch.ones(2, 2)}}
    assert tq.load_manifest(state, model)["tensors"]["adapter"] == "run"
    assert "adapter" not in tq.load_manifest(state, model, checkpoint_readers=[])["tensors"]
    with tq.init(model, sink=tq.MemorySink()) as session:
        assert session.manifest["capture"]["reader_matches"]["checkpoint"] == [PeftCheckpointReader.name]
    header = json.dumps({"lora_A.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode()
    (tmp_path / "adapter_model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))
    (tmp_path / "adapter_config.json").write_text('{"r":3,"base_model_name_or_path":"private/path"}')
    loaded = _load(tmp_path, None, model)
    assert loaded["tensors"]["adapter_config"]["differs"] == ["r"]
    assert "private/path" not in json.dumps(loaded)
    assert "adapter_config" not in _load(tmp_path, [], model)["tensors"]


def test_checkpoint_sessions_and_worker_handoff(tmp_path):
    import gc
    import threading
    import weakref

    _folder(tmp_path)
    together = threading.Barrier(2, timeout=20)

    def train(name):
        release = threading.Event()
        writing = threading.Event()

        class Busy(tq.MemorySink):
            def write(self, records):
                writing.set()
                assert release.wait(10)
                super().write(records)

        class Reader(LocalFolder):
            @staticmethod
            def layout(manifest, *, read_json):
                return {name: True}

        Reader.name = name
        reader = weakref.ref(Reader)
        sink = Busy()
        together.wait()
        with tq.init(torch.nn.Linear(2, 2), sink=sink, every=1, auto_step=False,
                     checkpoint_readers=[Reader]) as session:
            del Reader
            together.wait()
            assert session.manifest["readers"]["checkpoint"] == [name]
            try:
                session.step()
                session.flush()
                assert writing.wait(5)
                with ThreadPoolExecutor(2) as workers:
                    saves = [workers.submit(session.checkpoint_files, tmp_path, after_step=0) for _ in range(2)]
                    for save in saves:
                        save.result(5)
                session.step()
            finally:
                release.set()
        assert session.writer_error is None
        held = sink.records[-1]["checkpoint"]
        assert len(held["more_saves"]) == 1
        for save in [held["save"], *held["more_saves"]]:
            assert save["layout"] == {name: True} and save["after_step"] == 0
        return session, reader

    with ThreadPoolExecutor(2) as pool:
        closed = list(pool.map(train, ("data_optional", "rng_optional")))
    gc.collect()
    assert all(reference() is None for session, reference in closed)


def test_loader_state_follows_checkpoint_selection():
    from tensorquill.data import load_manifest

    model = torch.nn.Linear(1, 1)
    for key in ("_num_yielded", "_sampler_iter_yielded"):
        state = {"cursor": {key: None}}
        data = {"components": {"data": {"keys": ["cursor"]}}}
        assert tq.checkpoint_manifest(state) == data
        assert load_manifest(state, model)["components"] == data["components"]
        off = {"components": {}, "other": [f"cursor.{key}"], "layout": {}}
        assert tq.checkpoint_manifest(state, checkpoint_readers=[]) == off
        assert load_manifest(state, model, checkpoint_readers=[])["other"] == off["other"]

    from tensorquill.readers.torchdata import TorchDataCheckpointReader

    decoy = {"outer": {"upsampler": 1, "_sampler_iter_yielded_extra": 1}}
    assert tq.checkpoint_manifest(decoy, checkpoint_readers=[]) == {
        "components": {}, "other": ["outer.upsampler", "outer._sampler_iter_yielded_extra"], "layout": {}}
    both = {"_num_yielded": torch.ones(2), "_sampler_iter_yielded": False}
    state = {"one": {"two": both}, "many": [both, both], "loops": {},
             "old": {"samples_seen": 0}, "rng": both, "sched": dict(both, last_epoch=0),
             "opt": dict(both, state={}, param_groups=[]), "amp": dict(both, scale=2, growth_factor=1)}
    sink = tq.MemorySink()
    with tq.init(model, auto_step=False, sink=sink) as session:
        session.checkpoint(state)
        session.step()
    note = sink.records[0]["checkpoint"]["save"]
    assert note == {**tq.checkpoint_manifest(state), "after_step": None}
    assert "layout" not in note
    assert note["components"]["data"]["keys"] == ["one.two", "many", "loops", "old"]
    for kind, key in (("optimizer", "opt"), ("scheduler", "sched"), ("scaler", "amp"), ("rng", "rng")):
        assert note["components"][kind]["keys"] == [key]
    for choices, keys in (([Position], ["old"]), ([TorchDataCheckpointReader], ["one.two", "many", "old"])):
        actual = tq.checkpoint_manifest(state, checkpoint_readers=choices)
        assert actual["layout"] == {}
        assert actual["components"]["data"]["keys"] == keys


def test_loader_state_refusals_keep_other_components():
    from test_checkpoint_load_position import _findings

    class Invalid(Position):
        data_state = staticmethod(42)

    with pytest.raises(ValueError, match="checkpoint_readers"):
        tq.checkpoint_manifest({}, checkpoint_readers=[Invalid])

    class MissingValue:
        name = "wrong"

        @staticmethod
        def data_state():
            return True

    with pytest.raises(ValueError, match="checkpoint_readers"):
        tq.init(torch.nn.Linear(1, 1), checkpoint_readers=[MissingValue], sink=tq.MemorySink())

    class Miss:
        name = "miss"

        @staticmethod
        def data_state(value):
            return None

    class Answer:
        name = "position"

        @staticmethod
        def data_state(value):
            if reply is RuntimeError:
                raise RuntimeError(torch.ones(2))
            return reply

    class Later:
        name = "later"

        @staticmethod
        def data_state(value):
            pytest.fail("tried another reader after a claim or refusal")

    state = {"rng": {}, "cursor": {"count": 1}, "epoch": 4}
    choices = [Miss, Answer, Later]
    reply = True
    assert tq.checkpoint_manifest(state, checkpoint_readers=choices)["components"]["data"]["keys"] == ["cursor"]
    for reply, text in [(RuntimeError, "RuntimeError"), (False, "expected True or None"),
                        ("", "no reason given"), ("not\nknown" + "x" * 500, "not known")]:
        sink = tq.MemorySink()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, checkpoint_readers=choices) as session:
                assert session.manifest["readers"]["checkpoint"] == ["miss", "position", "later"]
                for _ in range(2):
                    session.checkpoint(state, event="load")
                    session.step()
        assert sum("checkpoint reader position" in str(w.message) for w in seen) == 1
        assert len(sink.records) == 2
        for record in sink.records:
            note = record["checkpoint"]["load"]
            assert note["layout"] == {} and note["contents"]["state"] == "unavailable"
            why = note["contents"]["why"]
            assert why.startswith(f"checkpoint reader position (data_state): {text}")
            assert len(why) < 260 and "tensor(" not in why
            assert list(note["components"]) == ["rng"] and note["counters"] == {"epoch": 4}
            evidence = tq.build_evidence(_resuming(note))
            assert not _findings(evidence, 10)
            assert any(why in item["reason"] for item in evidence["not_checked"])

    boundary = "catalog-" + "é" * 27  # 64 UTF-8 bytes including the JSON quotes.
    reply = "bad key"
    for name in (boundary, boundary + "z", "catalog" + "z" * 5000):
        Answer.name = name
        sink = tq.MemorySink()
        with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=sink, checkpoint_readers=[Answer]) as session:
            setup = session.manifest
            assert setup["capture"]["reader_overrides"] == ["checkpoint"]
            assert "checkpoint" not in setup["capture"]["reader_matches"]
            counts = setup.get("omissions_and_redactions", {}).get("counts", {})
            if name == boundary:
                assert setup["readers"]["checkpoint"] == [name]
                assert counts.get("setup_fields_omitted", 0) == 0
            else:
                assert "checkpoint" not in setup["readers"]
                assert counts["setup_fields_omitted"] == 1
            with pytest.warns(RuntimeWarning, match="catalog.*bad key") as notices:
                session.checkpoint(state)
                session.step()
        assert len(notices) == 1 and len(str(notices[0].message)) < 400
        note = sink.records[0]["checkpoint"]["save"]
        assert note["layout"] == {} and note["contents"]["state"] == "unavailable"
        assert list(note["components"]) == ["rng"] and note["counters"] == {"epoch": 4}
        why = note["contents"]["why"]
        assert why.startswith("checkpoint reader catalog")
        assert len(why) < 350 and "data_state" in why and why.endswith("bad key")


def _read_state(choices):
    return tq.checkpoint_manifest({"cursor": {"_num_yielded": 2}}, checkpoint_readers=choices)


def test_loader_state_choices_are_session_local():
    import gc
    import multiprocessing
    import pickle
    import threading
    import weakref
    from concurrent.futures import ProcessPoolExecutor

    from test_checkpoint_load_position import _findings
    from tensorquill.readers.torchdata import TorchDataCheckpointReader

    choices = (TorchDataCheckpointReader,)
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as child:
        result = child.submit(_read_state, copy.deepcopy(pickle.loads(pickle.dumps(choices)))).result(30)
    assert result == {"components": {"data": {"keys": ["cursor"]}}, "layout": {}}
    barrier = threading.Barrier(2, timeout=10)

    def train(label):
        class Local:
            name = "local"

            @staticmethod
            def data_state(value):
                return label if "bad" in value else None

        ref = weakref.ref(Local)
        selected = [Local, *choices] if label == "first" else [Local]
        names = [reader.name for reader in selected]
        sink = tq.MemorySink()
        barrier.wait()
        with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, checkpoint_readers=selected) as session:
            selected.clear()
            Local.name = "later"
            del Local
            barrier.wait()
            assert session.manifest["readers"]["checkpoint"] == names
            with ThreadPoolExecutor(1) as worker:
                for key in ("_num_yielded", "bad", "bad"):
                    worker.submit(session.checkpoint, {"cursor": {key: 1}}).result(5)
                    session.step()
        saves = {row["checkpoint"]["save"]["after_step"]: row["checkpoint"]["save"] for row in sink.records}
        assert ("data" in saves[None]["components"]) == (label == "first")
        for step in (0, 1):
            assert saves[step]["contents"]["why"] == f"checkpoint reader local (data_state): {label}"
        return session, ref

    with warnings.catch_warnings(record=True) as seen, ThreadPoolExecutor(2) as pool:
        warnings.simplefilter("always")
        closed = list(pool.map(train, ("first", "second")))
    assert sum("checkpoint reader local" in str(w.message) for w in seen) == 2
    gc.collect()
    assert all(ref() is None for session, ref in closed)
    with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=tq.MemorySink()) as session:
        session.checkpoint({"cursor": {"_num_yielded": 1}})
        session.step()
        assert "torchdata" in session.manifest["readers"]["checkpoint"]
        assert session.manifest["capture"]["reader_matches"] == {}
    old = {"components": {"model": {}, "optimizer": {}, "rng": {"files": ["random_states_0.pkl"]}}}
    assert not _findings(tq.build_evidence(_resuming(old)), 10)
    assert _findings(tq.build_evidence(_resuming(dict(old, layout={}))), 10) == [("data", "missing")]


def test_excluded_checkpoint_readers_leave_no_layout_or_counter(tmp_path):
    from tensorquill.readers.huggingface import HuggingFaceCheckpointReader

    (tmp_path / "trainer_state.json").write_text('{"global_step": 9}')
    (tmp_path / "random_states_0.pkl").touch()
    (tmp_path / "dl_state_dict.bin").touch()
    off = _load(tmp_path, [])
    assert "counters" not in off and off["layout"] == {}
    assert off["components"] == {}

    trainer = _load(tmp_path, [HuggingFaceCheckpointReader])
    assert trainer["components"] == {"data": {"files": ["trainer_state.json"]}}
    assert trainer["layout"] == {"steps_completed": 9}

    state = {"pytorch-lightning_version": "2.6.6", "global_step": 5, "cursor": 3}
    for plan in ([], [Position]):
        saved = tq.checkpoint_manifest(state, checkpoint_readers=plan)
        loaded = tq.load_manifest(state, torch.nn.Linear(1, 1), checkpoint_readers=plan)
        for note in (saved, loaded):
            assert note["layout"] == {}
            assert note["counters"] == {"global_step": 5}
            assert note["components"] == ({"data": {"keys": ["cursor"]}} if plan else {})


def test_peft_marker_miss_and_replacement_keep_ordinary_comparison():
    class Adapter(torch.nn.Module):
        peft_config = {"run": {}}
        active_adapter = "run"

        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.ModuleDict({"run": torch.nn.Linear(2, 2, bias=False)})

    class Archive:
        name = "archive"

        @staticmethod
        def saved_names(model, names):
            return {"lora_A.run.weight": "lora_A.weight"}

    model = Adapter()
    state = {"model": {"lora_A.weight": torch.ones(2, 2)}}
    with tq.init(model, checkpoint_readers=[Archive], sink=tq.MemorySink()) as session:
        assert session.manifest["readers"]["checkpoint"] == ["archive"]
    tensors = tq.load_manifest(state, model, checkpoint_readers=[Archive])["tensors"]
    assert tensors["state"] == "compared" and "adapter" not in tensors and "missing" not in tensors

    class Unreadable(Adapter):
        @property
        def peft_config(self):
            raise RuntimeError("adapter metadata offline")

    model = Unreadable()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with tq.init(model, sink=tq.MemorySink()) as session:
            assert "checkpoint" not in session.manifest["capture"]["reader_matches"]
        unmatched = tq.load_manifest(state, model)["tensors"]
        ordinary = tq.load_manifest({"model": model.state_dict()}, model)["tensors"]
    assert not seen
    assert "adapter" not in unmatched and unmatched["state"] == "unavailable"
    assert ordinary["state"] == "compared" and "adapter" not in ordinary
