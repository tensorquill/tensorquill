"""Dataset provenance through ordinary loaders and selected readers."""

import copy
import pickle
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

import tensorquill as tq
from tensorquill.data import dataset_info


class Archive:
    name = "archive"

    @staticmethod
    def read(dataset, *, fields):
        if "revision" in fields:
            return {"revision": " local "}


class Samples:
    _fingerprint = "hf"
    revision = "plain"
    info = SimpleNamespace(dataset_name="book", builder_name="builder", config_name="first", version=2)
    split = "train"

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return index


def test_dataset_identity_follows_the_selected_readers():
    ds = Samples()
    expected = {"revision": "hf", "name": "book", "config": "first", "split": "train"}
    assert dataset_info(ds) == expected
    assert dataset_info(ds, dataset_readers=None) == expected
    assert dataset_info(ds, dataset_readers=[]) == {"revision": "plain"}
    from tensorquill.readers.huggingface import HuggingFaceDatasetReader

    assert dataset_info(ds, dataset_readers=[HuggingFaceDatasetReader]) == expected
    seen = []

    class Second:
        name = "second"

        @classmethod
        def read(cls, dataset, *, fields):
            seen.append(fields)
            return {"name": "shelf"}

    assert dataset_info(ds, dataset_readers=(Archive, Second)) == {"revision": "local", "name": "shelf"}
    assert seen == [("name", "config", "split")]
    choices = [Archive, HuggingFaceDatasetReader]
    assert dataset_info(ds, dataset_readers=choices) == dict(expected, revision="local")
    wrapper = SimpleNamespace(dataset=ds, revision="outer")
    assert dataset_info(wrapper) == dict(expected, revision="outer")
    ds.dataset = wrapper
    assert dataset_info(wrapper, dataset_readers=[]) == {"revision": "outer"}
    for _ in range(7):
        ds = SimpleNamespace(dataset=ds)
    assert dataset_info(ds) == expected
    assert dataset_info(SimpleNamespace(dataset=ds)) is None

    class Guard(Samples):
        @property
        def _fingerprint(self):
            pytest.fail("explicit revision has priority")

        @property
        def dataset(self):
            pytest.fail("all fields are known")

    assert dataset_info(Guard(), revision="given", name="mine") == dict(expected, revision="given", name="mine")
    sink = tq.MemorySink()
    loader = torch.utils.data.DataLoader(Samples())
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, dataset_readers=choices) as session:
        assert dataset_info(Samples(), session=session) == dict(expected, revision="local")
        assert len(list(session.watch_loader(loader, batch_refs=True))) == 1
        session.step()
    assert sink.records[0]["data"]["dataset"] == dict(expected, revision="local")
    with tq.Session(torch.nn.Linear(1, 1), run=session.run, every=1, sink=tq.MemorySink(), layers=None,
                    routers=None, auto_step=False, dataset_readers=[]) as direct:
        assert dataset_info(Samples(), session=direct) == {"revision": "plain"}
    with tq.init(torch.nn.Linear(1, 1), enabled=False, dataset_readers=object()) as off:
        assert off.watch_loader(loader, batch_refs=True) is loader
        assert dataset_info(Guard(), session=off) is None


def test_dataset_reader_options_are_checked_before_capture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = torch.nn.Linear(1, 1)

    class Trap:
        def __get__(self, obj, owner):
            pytest.fail("a descriptor ran during validation")

    class BadName(Archive):
        name = Trap()

    class BadRead(Archive):
        read = Trap()

    class Instance(Archive):
        def read(self, dataset, *, fields):
            return None

    class WrongSignature(Archive):
        @classmethod
        def read(cls, dataset):
            return None

    for invalid in ("archive", {Archive}, [Archive()], [Archive, Archive], [Instance], [BadName], [WrongSignature],
                    [BadRead], [object], [type("Bad", (Archive,), {"read": staticmethod(42)})],
                    *([type("Bad", (Archive,), {"name": name})] for name in (True, " ", "a\nb"))):
        with pytest.raises(ValueError, match="dataset_readers"):
            tq.init(model, dataset_readers=invalid)
        with pytest.raises(ValueError, match="dataset_readers"):
            dataset_info(None, dataset_readers=invalid)
    assert not list(tmp_path.iterdir())
    assert not model._forward_hooks and not model._forward_pre_hooks

    from inspect import Signature

    class TrapSignature(Signature):
        def bind(self, *args, **kwargs):
            pytest.fail("validation called a user signature")

    class Reader(Archive):
        @staticmethod
        def read(dataset, *, fields, optional=None):
            return None

    Reader.read.__signature__ = TrapSignature()
    assert dataset_info(object(), dataset_readers=[Reader]) is None
    with tq.init(model, sink=tq.MemorySink()) as session:
        with pytest.raises(ValueError, match="session"):
            dataset_info(None, dataset_readers=[], session=session)


def test_dataset_refusal_keeps_independent_evidence(monkeypatch):
    import logging

    class Device(torch.Tensor):
        def __str__(self):
            pytest.fail("formatted a device value")

        __repr__ = __bool__ = item = __str__

    device = torch.ones(2).as_subclass(Device)

    class Broken:
        name = "lab"

        @staticmethod
        def read(dataset, *, fields):
            if reply is RuntimeError:
                raise RuntimeError(device)
            return reply

    class Later:
        name = "later"

        @staticmethod
        def read(dataset, *, fields):
            pytest.fail("continued after refusal")

    class Missing(Samples):
        @property
        def info(self):
            raise LookupError("bad metadata")

    class BadLoader:
        @property
        def dataset(self):
            raise LookupError("bad loader")

        def __iter__(self):
            return iter([1])

    for reply in ("cannot\nread" + "x" * 500, RuntimeError, device, {}, " ", {"other": "wrong"},
                  {"name": "book", "split": 0}, {"revision": "changed"}, {"config": device}):
        with pytest.warns(RuntimeWarning, match="dataset reader lab") as notices:
            assert dataset_info(Samples(), revision="mine", dataset_readers=[Broken, Later]) == {"revision": "mine"}
        text = str(notices[0].message)
        assert len(notices) == 1 and len(text) < 320 and "\n" not in text
        if reply is RuntimeError:
            assert "RuntimeError" in text
        if type(reply) is str and reply.strip():
            assert "cannot read" in text
    with pytest.warns(RuntimeWarning, match="huggingface.*LookupError"):
        assert dataset_info(Missing(), name="mine") == {"name": "mine"}
    assert dataset_info(SimpleNamespace(info=SimpleNamespace(version=device), split=device)) is None
    Broken.name = "a" * 5000
    with pytest.warns(RuntimeWarning) as notices:
        assert dataset_info(Samples(), dataset_readers=[Broken]) is None
    assert len(str(notices[0].message)) < 400
    Broken.name = "lab"
    reply = RuntimeError
    ready, release = threading.Event(), threading.Event()

    class Busy(tq.MemorySink):
        def write(self, records):
            ready.set()
            assert release.wait(10)
            super().write(records)

    for mode in ("always", "error"):
        sink = Busy()
        ready.clear()
        release.clear()
        with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=sink, every=1,
                     dataset_readers=[Archive, Broken, Later]) as session:
            session.step()
            session.flush()
            try:
                assert ready.wait(5)
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter(mode)
                    if mode == "error":
                        def broken_log(*args, **kwargs):
                            raise ValueError("offline")
                        monkeypatch.setattr(logging.getLogger("tensorquill"), "warning", broken_log)
                    for _ in range(2):
                        loader = torch.utils.data.DataLoader(Samples())
                        assert len(list(session.watch_loader(loader, batch_refs=True))) == 1
                        session.step()
                    assert list(session.watch_loader(BadLoader(), batch_refs=True, ids=lambda x: [x])) == [1]
                    if mode == "always":
                        assert sum("dataset reader lab" in str(w.message) for w in seen) == 1
                        assert any("dataset access" in str(w.message) for w in seen)
            finally:
                release.set()
        assert session.writer_error is None
        assert len(sink.records) == 3
        assert sink.records[1]["data"]["dataset"] == {"revision": "local"}


def _in_worker(readers):
    return dataset_info(Samples(), dataset_readers=readers)


def test_dataset_choices_are_local_and_survive_spawn():
    import gc
    import multiprocessing
    import weakref

    from tensorquill.readers.huggingface import HuggingFaceDatasetReader

    choices = [Archive, HuggingFaceDatasetReader]
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as child:
        result = child.submit(_in_worker, copy.deepcopy(pickle.loads(pickle.dumps(choices)))).result(30)
    assert result == dict(dataset_info(Samples()), revision="local")
    barrier = threading.Barrier(2, timeout=10)

    def open_session(label):
        class Local:
            name = "run"

            @staticmethod
            def read(dataset, *, fields):
                if dataset is bad:
                    raise LookupError(label)
                return {"name": label}

        selected = [Local, Archive]
        barrier.wait()
        session = tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=tq.MemorySink(), dataset_readers=selected)
        selected.clear()
        Local.name = "later"
        return session, weakref.ref(Local)

    bad = Samples()
    with ThreadPoolExecutor(4) as pool:
        runs = list(pool.map(open_session, ("left", "right")))
        try:
            for session, _ in runs:
                assert session.manifest["readers"]["dataset"] == ["run", "archive"]
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                failures = [pool.submit(dataset_info, bad, session=s) for s, _ in runs for _ in range(2)]
                assert all(task.result(5) is None for task in failures)
            notes = [str(w.message) for w in seen if "dataset reader run" in str(w.message)]
            assert len(notes) == 2 and all(any(key in note for note in notes) for key in ("left", "right"))
            setups = [pool.submit(s.watch_loader, torch.utils.data.DataLoader(Samples()), batch_refs=True)
                      for s, _ in runs]
            for (session, _), task, label in zip(reversed(runs), reversed(setups), ("right", "left")):
                assert len(list(task.result(5))) == 1
                assert dataset_info(Samples(), session=session) == {"name": label, "revision": "local"}
                session.step()
                session.close()
        finally:
            for session, _ in runs:
                session.close()
    gc.collect()
    assert all(ref() is None for session, ref in runs)


def test_identity_on_records_and_old_incidents_is_unchanged():
    import json

    from tensorquill.evidence import RankJudge, incident_line
    from test_batch_loss_mask import _make_step_record

    expected = [{"revision": value, "name": "book", "config": "first", "split": "train"}
                for value in ("one", "two")]
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False) as session:
        for discover in (False, True):
            for index, identity in enumerate(expected):
                ds = Samples()
                ds._fingerprint = identity["revision"]
                session.data([index], batch={"labels": torch.tensor([[-100, 1 if index else -100]])},
                             batch_ref=True, dataset=dataset_info(ds, session=session) if discover else identity)
            session.step()
    before, after = sink.records
    data = after["data"]
    assert json.dumps(before["data"], sort_keys=True) == json.dumps(data, sort_keys=True)
    assert data["datasets"] == expected and "dataset_revision" not in data
    assert data["dataset_revisions"] == ["one", "two"] and data["loss_tokens"] == 1
    for i, mb in enumerate(data["microbatches"]):
        assert mb["ref"] == {"indices": [i], "dataset_revision": expected[i]["revision"], "dataset": expected[i]}
    judge = RankJudge()
    for record in sink.records:
        judge.feed([record])
    report = tq.build_evidence(sink.records)
    assert judge.evidence() == report
    hit, = report["incidents"]
    assert hit["kind"] == "loss_mask_empty" and hit["class"] == "invariant"
    assert hit["dataset"] == expected[0] and not hit["entire_update_empty"]
    assert hit["dataset_revision"] == "one"
    assert incident_line(hit) == (
        "Empty loss mask at step 0 on microbatch 0 (causal_lm_shifted), dataset one: real input tokens had "
        "0 effective supervised targets (step still had 1 supervised tokens from other microbatches)"
        "; 2 steps affected through step 1"
    )
    assert hit["microbatches"][0]["ref"] == data["microbatches"][0]["ref"]
    for count in (1, 2):
        old = _make_step_record(batches=count, batches_counted=count, zero_loss_batches=1,
                                loss_tokens=0 if count == 1 else 4)
        old["data"].update(dataset=expected[0], dataset_revision="one")
        incident, = tq.build_evidence([old])["incidents"]
        assert incident.get("dataset") == (expected[0] if count == 1 else None)
        assert ("dataset_revision" in incident) == (count == 1)


def test_plain_dataset_conventions_without_library_metadata():
    class Refuses:
        @property
        def revision(self):
            raise ValueError("unreadable")

    class Wrapper:
        @property
        def data_source(self):
            raise LookupError("gone")

    plain = SimpleNamespace(dataset_revision=True, revision="  ", fingerprint=45, version=12, name="  test  ")
    assert dataset_info(SimpleNamespace(data_source=plain), dataset_readers=[]) == {"name": "test", "revision": "45"}
    plain.fingerprint = False
    assert dataset_info(plain) == {"name": "test", "revision": "12"}
    plain.dataset_revision = "a" * 140
    assert dataset_info(plain)["revision"] == "a" * 128
    assert dataset_info(SimpleNamespace(revision=False, name=4)) is None
    assert dataset_info(SimpleNamespace(dataset=object(), data_source=plain)) is None
    assert dataset_info(None, revision="given") == {"revision": "given"}
    with pytest.warns(RuntimeWarning, match="dataset access.*ValueError"):
        assert dataset_info(Refuses(), name="known", dataset_readers=[]) == {"name": "known"}
    with pytest.warns(RuntimeWarning, match="dataset access.*LookupError"):
        assert dataset_info(Wrapper(), revision="kept") == {"revision": "kept"}


def test_unprintable_explicit_revision_does_not_escape_into_training():
    class BadVersion:
        def __str__(self):
            raise ValueError("invalid version")

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=sink) as session:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            session.data([0], dataset_revision=BadVersion(), dataset_name="known")
            session.step()
    assert sink.records[0]["data"]["dataset"] == {"name": "known"}
    assert "dataset_revision" not in sink.records[0]["data"]
    with pytest.warns(RuntimeWarning, match="dataset access.*invalid version"):
        assert dataset_info(None, revision=BadVersion(), name="known") == {"name": "known"}


def test_dataset_metadata_never_formats_samples_or_device_containers(monkeypatch):
    samples = torch.tensor([11, 22])
    loader = torch.utils.data.DataLoader(samples)
    sink = tq.MemorySink()
    attempts = []
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "__repr__", lambda value: attempts.append(1) or "samples")
        with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=sink) as session:
            next(iter(session.watch_loader(loader, batch_refs=True)))
            session.step()
        for value in ([samples], (samples,), {"dataset": samples}, samples.split,
                      SimpleNamespace(samples=samples), SimpleNamespace(wrapped=[samples])):
            ds = SimpleNamespace(info=SimpleNamespace(version=value, config_name="known"), split=value)
            assert dataset_info(ds, name=value) == {"config": "known"}
    assert not attempts
    data = sink.records[0]["data"]
    assert data["microbatches"][0]["ref"]["indices"] == [0]
    assert "dataset" not in data and "dataset" not in data["microbatches"][0]


def test_failed_metadata_properties_do_not_redirect_attribution():
    class Wrapper:
        data_source = Samples()
        attempts = 0

        @property
        def dataset(self):
            self.attempts += 1
            raise AttributeError("wrapper offline")

    class Source(Samples):
        @property
        def _fingerprint(self):
            raise AttributeError("fingerprint offline")

    class Plain:
        fingerprint = "wrong"

        @property
        def revision(self):
            raise AttributeError("revision offline")

    wrapped = Wrapper()
    with pytest.warns(RuntimeWarning, match="dataset access.*wrapper offline"):
        assert dataset_info(wrapped, name="mine") == {"name": "mine"}
    assert wrapped.attempts == 1
    with pytest.warns(RuntimeWarning, match="dataset reader huggingface.*fingerprint offline"):
        assert dataset_info(Source(), name="mine") == {"name": "mine"}
    with pytest.warns(RuntimeWarning, match="dataset access.*revision offline"):
        assert dataset_info(Plain(), dataset_readers=[]) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert dataset_info(SimpleNamespace(data_source=Samples())) == dataset_info(Samples())
