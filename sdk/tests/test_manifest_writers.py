"""Competing rank-zero writers cannot replace or undo another session's manifest."""

import json
from pathlib import Path

import pytest
import torch

import tensorquill as tq


def start(path, label):
    return tq.init(torch.nn.Linear(1, 1), run_id="trial", quiet=True,
                   auto_step=False, sink=tq.JsonlSink(path), config={"owner": label})


def test_a_writer_forced_to_share_a_locked_file_cannot_publish_setup(tmp_path, monkeypatch):
    path = tmp_path / "trial.rank0.jsonl"
    setup = tmp_path / "trial.run.json"
    open_file = Path.open

    def deny_alternate(file, *args, **kwargs):
        if file.name.startswith("trial.rank0.") and file != path and file.suffix == ".jsonl":
            raise PermissionError("no alternate file")
        return open_file(file, *args, **kwargs)

    with start(path, "first") as owner:
        owner.step()
        before = setup.read_bytes()
        monkeypatch.setattr(Path, "open", deny_alternate)
        with pytest.warns(RuntimeWarning, match="unlocked"), start(path, "second") as contender:
            contender.step()
            assert contender.manifest is None
        assert setup.read_bytes() == before
        assert not (tmp_path / "trial.rank0.settings.json").exists()
    assert {json.loads(line)["attempt"] for line in path.read_text().splitlines()} == {owner.attempt, contender.attempt}

    # A raw records-file holder need not be publishing its own manifest.
    from contextlib import closing

    with closing(tq.JsonlSink(path)), pytest.warns(RuntimeWarning, match="unlocked"):
        with start(path, "third") as third:
            assert third.manifest is None
    assert setup.read_bytes() == before

    class Unrelated(tq.MemorySink):
        @property
        def shared_with_another(self):
            raise RuntimeError("unrelated descriptor")

    with tq.init(torch.nn.Linear(1, 1), sink=Unrelated()) as custom:
        assert custom.manifest is not None


def test_different_files_contend_for_the_same_setup_without_waiting(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    setup = tmp_path / "trial.run.json"
    waiting, release = Event(), Event()
    read = Path.read_bytes

    def pause_before_publication(file):
        if file == setup and not waiting.is_set():
            waiting.set()
            assert release.wait(15)
        return read(file)

    monkeypatch.setattr(Path, "read_bytes", pause_before_publication)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(start, tmp_path / "left.jsonl", "first")
        try:
            assert waiting.wait(10)
            with pytest.warns(RuntimeWarning, match="another writer of this run manifest"):
                with pool.submit(start, tmp_path / "right.jsonl", "second").result(5) as second:
                    second.step()
                    assert second.manifest is None
            with start(tmp_path / "elsewhere" / "right.jsonl", "independent") as separate:
                assert separate.manifest["config"] == {"owner": "independent"}
        finally:
            release.set()
        with first.result(5) as owner:
            assert owner.manifest["config"] == {"owner": "first"}
            with pytest.warns(RuntimeWarning, match="another writer"), start(tmp_path / "late.jsonl", "late") as late:
                assert late.manifest is None
            assert json.loads(setup.read_text()) == owner.manifest
    assert tq.load_records(tmp_path / "right.jsonl")[0]["attempt"] == second.attempt
    with start(tmp_path / "next.jsonl", "next") as after:
        assert after.manifest["numerical_settings"]["origin_start"] == 2
        assert after.manifest["config"] == {"owner": "next"}


def test_rollback_keeps_ownership_until_the_previous_setup_is_restored(tmp_path):
    setup = tmp_path / "trial.run.json"
    with start(tmp_path / "before.jsonl", "before"):
        pass
    previous = setup.read_bytes()

    class Broken(torch.nn.Linear):
        def register_forward_hook(self, *args, **kwargs):
            assert json.loads(setup.read_text())["config"] == {"owner": "broken"}
            with pytest.warns(RuntimeWarning, match="another writer"), start(tmp_path / "other.jsonl", "other") as other:
                assert other.manifest is None
            raise RuntimeError("hook registration failed")

    from contextlib import closing

    with pytest.raises(RuntimeError, match="hook registration failed"):
        with closing(tq.JsonlSink(tmp_path / "broken.jsonl")) as sink:
            tq.init(torch.nn.Sequential(Broken(1, 1)), sink=sink, run_id="trial",
                    layers=["0"], quiet=True, config={"owner": "broken"})
    assert setup.read_bytes() == previous
    with start(tmp_path / "after.jsonl", "after") as after:
        assert after.manifest["numerical_settings"]["origin_start"] == 2


def test_a_guard_failure_cannot_raise_into_training_or_replace_the_previous_manifest(tmp_path, monkeypatch):
    import warnings

    monkeypatch.chdir(tmp_path)
    with start(Path("before.jsonl"), "before"):
        pass
    setup = tmp_path / "trial.run.json"
    before = setup.read_bytes()
    absolute = Path.absolute

    def unavailable(self):
        if self.name == setup.name:
            raise PermissionError("PRIVATE")
        return absolute(self)

    monkeypatch.setattr(Path, "absolute", unavailable)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with start(Path("other.jsonl"), "other") as contender:
            assert contender.manifest is None
            contender.step()
    assert setup.read_bytes() == before
    assert tq.load_records(tmp_path / "other.jsonl")[0]["attempt"] == contender.attempt


def test_a_custom_sink_key_is_never_asked_about_file_ownership():
    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            raise RuntimeError("custom key compared")

    sink = tq.MemorySink()
    sink.__dict__[Key("shared_with_another")] = True
    with tq.init(torch.nn.Linear(1, 1), sink=sink, quiet=True, auto_step=False) as session:
        assert session.manifest is not None
        session.step()
    assert sink.records[0]["attempt"] == session.attempt


@pytest.mark.parametrize("cause", ["training", "contention", "invalid"])
def test_a_guard_close_failure_does_not_change_training_or_cleanup(tmp_path, monkeypatch, cause):
    import os

    from tensorquill.sink import read_end_marker

    original = os.fdopen
    path = tmp_path / "trial.rank0.jsonl"
    guard = tmp_path / ".trial.run.json.lock"

    class CloseFail:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def close(self):
            self.handle.close()
            raise OSError("close failed")

    def fail_close(fd, mode, *args, **kwargs):
        handle = original(fd, mode, *args, **kwargs)
        return CloseFail(handle) if mode == "r+b" else handle

    monkeypatch.setattr(os, "fdopen", fail_close)
    if cause == "training":
        error = ValueError("training")
        with pytest.raises(ValueError) as raised, start(path, "trial") as session:
            session.step()
            raise error
        assert raised.value is error
        assert read_end_marker(path)["outcome"] == "raised"
    elif cause == "contention":
        with start(tmp_path / "owner.jsonl", "owner") as owner:
            with pytest.warns(RuntimeWarning, match="another writer"), start(path, "trial") as session:
                assert session.manifest is None
                session.step()
            assert json.loads((tmp_path / "trial.run.json").read_bytes()) == owner.manifest
    else:
        guard.write_bytes(b"not a guard")
        with pytest.warns(RuntimeWarning, match="could not secure"), start(path, "trial") as session:
            assert session.manifest is None
            session.step()
        assert guard.read_bytes() == b"not a guard"
        guard.unlink()
    assert read_end_marker(path)["attempt"] == session.attempt
    assert not guard.exists()
    with start(tmp_path / "next.jsonl", "next") as after:
        assert after.manifest["config"] == {"owner": "next"}
