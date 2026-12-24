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
    expected = {"revision": "hf", "name": "book", "config": "first", "split": "train", "origin": "observed"}
    assert dataset_info(ds) == expected
    assert dataset_info(ds, dataset_readers=None) == expected
    assert dataset_info(ds, dataset_readers=[]) == {"revision": "plain", "origin": "observed"}
    from tensorquill.readers.huggingface import HuggingFaceDatasetReader

    assert dataset_info(ds, dataset_readers=[HuggingFaceDatasetReader]) == expected
    seen = []

    class Second:
        name = "second"

        @classmethod
        def read(cls, dataset, *, fields):
            seen.append(fields)
            return {"name": "shelf"}

    assert dataset_info(ds, dataset_readers=(Archive, Second)) == {"revision": "local", "name": "shelf", "origin": "observed"}
    assert seen == [("name", "config", "split")]
    choices = [Archive, HuggingFaceDatasetReader]
    assert dataset_info(ds, dataset_readers=choices) == dict(expected, revision="local")
    wrapper = SimpleNamespace(dataset=ds, revision="outer")
    assert dataset_info(wrapper) == dict(expected, revision="outer")
    ds.dataset = wrapper
    assert dataset_info(wrapper, dataset_readers=[]) == {"revision": "outer", "origin": "observed"}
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

    assert dataset_info(Guard(), revision="given", name="mine") == dict(
        expected, revision="given", name="mine", origin="declared", config_origin="observed", split_origin="observed")

    class Label(str):
        def __str__(self):  # noqa: PLE0307 fails the test if it is ever called
            pytest.fail("formatted a user string")

        def strip(self):
            pytest.fail("called an override")

    assert dataset_info(Guard(), revision=Label("given"), name=Label(" chosen ")) == dict(
        expected, revision="given", name="chosen", origin="declared", config_origin="observed", split_origin="observed")
    sink = tq.MemorySink()
    loader = torch.utils.data.DataLoader(Samples())
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, dataset_readers=choices) as session:
        assert dataset_info(Samples(), session=session) == dict(expected, revision="local")
        assert len(list(session.watch_loader(loader, batch_refs=True))) == 1
        session.step()
    assert sink.records[0]["data"]["dataset"] == dict(expected, revision="local")
    with tq.Session(torch.nn.Linear(1, 1), run=session.run, every=1, sink=tq.MemorySink(), layers=None,
                    routers=None, auto_step=False, dataset_readers=[]) as direct:
        assert dataset_info(Samples(), session=direct) == {"revision": "plain", "origin": "observed"}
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
        def __str__(self):  # noqa: PLE0307 fails the test if it is ever called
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
            assert dataset_info(Samples(), revision="mine", dataset_readers=[Broken, Later]) == {"revision": "mine", "origin": "declared"}
        text = str(notices[0].message)
        assert len(notices) == 1 and len(text) < 320 and "\n" not in text
        if reply is RuntimeError:
            assert "RuntimeError" in text
        if type(reply) is str and reply.strip():
            assert "cannot read" in text
    with pytest.warns(RuntimeWarning, match="huggingface.*LookupError"):
        assert dataset_info(Missing(), name="mine") == {"name": "mine", "origin": "declared"}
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
        assert sink.records[1]["data"]["dataset"] == {"revision": "local", "origin": "observed"}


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
                assert dataset_info(Samples(), session=session) == {"name": label, "revision": "local", "origin": "observed"}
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

    expected = [{"revision": value, "name": "book", "config": "first", "split": "train", "origin": "observed"}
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
        legacy = {k: v for k, v in expected[0].items() if k != "origin"}
        old["data"].update(dataset=legacy, dataset_revision="one")
        incident, = tq.build_evidence([old])["incidents"]
        assert incident.get("dataset") == (legacy if count == 1 else None)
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
    assert dataset_info(SimpleNamespace(data_source=plain), dataset_readers=[]) == {"name": "test", "revision": "45", "origin": "observed"}
    plain.fingerprint = False
    assert dataset_info(plain) == {"name": "test", "revision": "12", "origin": "observed"}
    plain.dataset_revision = "a" * 140
    assert dataset_info(plain)["revision"] == "a" * 126
    assert dataset_info(SimpleNamespace(revision=False, name=4)) is None
    assert dataset_info(SimpleNamespace(dataset=object(), data_source=plain)) is None
    assert dataset_info(None, revision="given") == {"revision": "given", "origin": "declared"}
    with pytest.warns(RuntimeWarning, match="dataset access.*ValueError"):
        assert dataset_info(Refuses(), name="known", dataset_readers=[]) == {"name": "known", "origin": "declared"}
    with pytest.warns(RuntimeWarning, match="dataset access.*LookupError"):
        assert dataset_info(Wrapper(), revision="kept") == {"revision": "kept", "origin": "declared"}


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
    assert sink.records[0]["data"]["dataset"] == {"name": "known", "origin": "declared"}
    assert "dataset_revision" not in sink.records[0]["data"]
    with pytest.warns(RuntimeWarning, match="dataset access.*invalid version"):
        assert dataset_info(None, revision=BadVersion(), name="known") == {"name": "known", "origin": "declared"}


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
            assert dataset_info(ds, name=value) == {"config": "known", "origin": "observed"}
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
        assert dataset_info(wrapped, name="mine") == {"name": "mine", "origin": "declared"}
    assert wrapped.attempts == 1
    with pytest.warns(RuntimeWarning, match="dataset reader huggingface.*fingerprint offline"):
        assert dataset_info(Source(), name="mine") == {"name": "mine", "origin": "declared"}
    with pytest.warns(RuntimeWarning, match="dataset access.*revision offline"):
        assert dataset_info(Plain(), dataset_readers=[]) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert dataset_info(SimpleNamespace(data_source=Samples())) == dataset_info(Samples())


def test_dataset_metadata_is_private_before_truncation():
    import json

    signed = "s3://" + "hidden" * 40 + "@bucket/archive;hidden?sig=hidden#hidden"

    class Dataset:
        _fingerprint = signed
        info = SimpleNamespace(dataset_name="/home/hidden", config_name="ghp_hidden")
        split = "train"

        def __getitem__(self, index):
            pytest.fail("metadata must not read samples")

    assert dataset_info(Dataset()) == {
        "revision": "s3://bucket/archive", "name": "<redacted:private_path>",
        "config": "<redacted:credential>", "split": "train", "origin": "observed",
    }
    assert dataset_info(None, revision=signed, name="org/books") == {
        "revision": "s3://bucket/archive", "name": "org/books", "origin": "declared",
    }
    assert dataset_info(Dataset(), name="org/books") == {
        "revision": "s3://bucket/archive", "name": "org/books", "name_origin": "declared",
        "config": "<redacted:credential>", "split": "train", "origin": "observed",
    }

    class PretendsToBeScalar(type):
        def __eq__(self, other):
            return True

    class Sample(metaclass=PretendsToBeScalar):
        def __str__(self):  # noqa: PLE0307 fails the test if it is ever called
            pytest.fail("formatted arbitrary metadata")

    assert dataset_info(SimpleNamespace(split=Sample(), info=SimpleNamespace(version=Sample()))) is None
    revision = "r" * 120
    source = SimpleNamespace(revision=revision, name="n", split="s", info=SimpleNamespace(config_name="c"))
    assert dataset_info(source) == {"revision": revision, "name": "n", "split": "s", "config": "c",
                                    "origin": "observed"}
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=sink) as session:
        session.data([1], dataset_revision=revision)
        session.data([2], dataset=dataset_info(source))
        session.step()
    data = sink.records[0]["data"]
    assert data["dataset_revision"] == revision and "dataset_revisions" not in data
    sink = tq.MemorySink()
    prefixes = ("r" * 125, "🌊" * 31 + "r", "\x00" * 20 + "r" * 5)
    with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=sink) as session:
        for prefix in prefixes:
            raw = prefix + " Z"
            session.data([1], dataset_revision=raw)
            session.data([2], dataset=dataset_info(None, revision=raw))
            session.step()
    for row, prefix in zip(sink.records, prefixes, strict=True):
        assert "dataset_revisions" not in row["data"]
        assert row["data"]["dataset_revision"] == prefix

    for text in ("x", "\x00", "🌊"):
        large = text * 1000
        result = dataset_info(SimpleNamespace(split=large, info=SimpleNamespace(config_name=large)),
                              name=large, revision=large)
        assert result["revision"] == dataset_info(None, revision=large)["revision"]
        assert result["origin"] == "declared"
        assert result["config_origin"] == result["split_origin"] == "observed"
        assert len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()) <= 512
        for key in ("revision", "name", "config", "split"):
            assert result[key] and large.startswith(result[key])
            assert len(json.dumps(result[key], ensure_ascii=False).encode()) <= 128


def test_dataset_declarations_and_references_keep_their_sources():
    sink = tq.MemorySink()
    hostile = {"revision": "https://user:hidden@host/data?sig=hidden", "name": "/home/hidden",
               "sample": "hidden", "origin": "/home/hidden"}
    explicit = {"revision": "https://host/data", "name": "<redacted:private_path>", "origin": "declared"}
    reference = {"dataset_revision": "ghp_hidden", "dataset_name": "/home/hidden",
                 "dataset_config": "gs://bucket/data?sig=hidden", "dataset_split": "train",
                 "dataset": hostile, "indices": [8]}

    class Refuse:
        name = "registry"

        @staticmethod
        def read(dataset, *, fields):
            raise ValueError("cannot read /home/hidden")

    class Broken(dict):
        def get(self, *args):
            raise RuntimeError("read failed")

    with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=sink) as session:
        session.data([8], dataset=hostile, batch_ref=reference)
        session.step()
        session.data([9], dataset=dataset_info(Samples(), name="org/books", session=session), batch_ref=True)
        session.step()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            session.data([10], dataset=Broken(hostile), batch_ref=True)
            session.step()
        with pytest.warns(RuntimeWarning, match="batch's reference"):
            session.data([11], input_tokens=4, pad_tokens=1, loss_tokens=2,
                         batch_ref={"dataset_revision": 10**5000, "dataset_name": "/home/hidden"})
        session.step()
    first, second, last, failed = [row["data"] for row in sink.records]
    assert failed["batch_hash"] == tq.batch_hash([11])
    assert failed["input_tokens"] == 4 and failed["loss_tokens"] == 2
    assert "ref" not in failed["microbatches"][0]
    assert first["dataset"] == explicit
    assert first["microbatches"][0]["ref"] == {
        "indices": [8], "dataset_revision": "<redacted:credential>",
        "dataset_config": "gs://bucket/data", "dataset_split": "train",
        "dataset_name": "<redacted:private_path>", "dataset": explicit,
    }
    assert "hidden" not in str(sink.records)
    assert reference["dataset"] is hostile and hostile["sample"] == "hidden"
    assert second["dataset"] == second["microbatches"][0]["ref"]["dataset"] == {
        "name": "org/books", "revision": "hf", "config": "first", "split": "train",
        "origin": "observed", "name_origin": "declared",
    }
    assert "dataset" not in last and last["microbatches"][0]["ref"] == {"indices": [10]}
    with pytest.warns(RuntimeWarning, match="dataset reader registry") as caught:
        assert dataset_info(Samples(), dataset_readers=[Refuse], name="public") == {
            "name": "public", "origin": "declared",
        }
    assert "hidden" not in str(caught[0].message)


def test_late_dataset_and_checkpoint_privacy_survive_flight(tmp_path):
    import json
    from test_run_manifest import real_server, reports_current

    store = tmp_path / "store"
    folder = tmp_path / "private-checkpoint"
    folder.mkdir()
    signed = "s3://user:hidden@bucket/archive;hidden?signature=hidden#hidden"
    expected = {"revision": "s3://bucket/archive", "name": "org/books", "origin": "observed"}
    server = real_server(store)
    try:
        for run, options in (("private", {}), ("opted", {"record_folder": True})):
            path = tmp_path / f"{run}.rank0.jsonl"
            source = SimpleNamespace(name="org/books")
            with tq.init(torch.nn.Linear(1, 1), auto_step=False, start_step=12479, run_id=run,
                         endpoint=server.endpoint, config={"checkpoint": str(folder)}, quiet=True,
                         sink=tq.JsonlSink(path)) as session:
                session.data([7], dataset=dataset_info(source, session=session), batch_ref=True)
                session.step()
                session.checkpoint_files(folder, **options)
                session.checkpoint_files(signed, event="load", after_step=12479, **options)
                source.revision = signed
                session.data([8], dataset=dataset_info(source, session=session), batch_ref=True)
                session.step()
            reports_current(store, [run])
            remote = store / "runs" / run
            for manifest in (tmp_path / f"{run}.run.json", remote / "run.json"):
                setup = json.loads(manifest.read_text())
                assert "dataset" not in setup and "datasets" not in setup
                assert setup["config"]["checkpoint"] == {"_tq_redacted": "redacted_private_path"}
            local = [json.loads(line) for line in path.read_text().splitlines()]
            assert "hidden" not in path.read_text()
            assert tq.load_records(remote, all_attempts=True) == local
            first, late = local
            assert first["step"] == 12479 and late["step"] == 12480
            assert first["data"]["dataset"] == {"name": "org/books", "origin": "observed"}
            assert "dataset_revision" not in first["data"]
            assert late["data"]["dataset"] == late["data"]["microbatches"][0]["ref"]["dataset"] == expected
            save, load = first["checkpoint"]["save"], late["checkpoint"]["load"]
            assert save["after_step"] == load["saved_after_step"] == 12479
            assert save["contents"] == {"state": "unavailable", "why": "layout"}
            assert load["contents"] == {"state": "unavailable", "why": "remote"}
            if options:
                assert save["folder"] == str(folder)
                assert load["folder"] == "s3://bucket/archive"
                assert load["folder_removed"] == ["userinfo", "params", "query", "fragment"]
            else:
                assert str(folder) not in path.read_text()
                assert all("folder" not in event and "folder_removed" not in event for event in (save, load))
    finally:
        assert server.terminate() == 0
