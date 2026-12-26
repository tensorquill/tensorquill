"""A stop warning keeps the error's message on the console alone, and reading it never raises into training.

Where capture catches an error in a hook or on the optimizer step's path and stops (an optimizer's hooks, the step end,
`session.step()`, `record_grads()`, a flush, `not_a_step()`, `Session.stop(error)` as the framework integrations call it
from the optimizer step's callbacks, and the sink failing at `close()`), its one warning says the error's type and
message on the console. Nothing of the message is kept in the records, the run manifest, the stop notice, the end
marker or the beat file, nor in `build_evidence` of the records. The message is read once, guarded: an error whose
`__str__` raises an `Exception` is named by its type's name alone, nothing is raised into training (also under
`python -W error`), and capture stops or goes on exactly as it does for a printable error there. An error whose
`__str__` raises a `KeyboardInterrupt` is not swallowed: the interrupt comes out into training. Each site is reached by
the real path, with the error raised where the site catches it.
"""

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill as tq
from tensorquill import capture_step
from tensorquill.capture import Session
from tensorquill.capture_step import NotAStep, _StepAccount

_MESSAGE = ("cannot open /Users/alice-private/secret-project/shard.bin with api_key=planted-value-123 from "
            "https://alice:hunter-planted@example.com/data")
_PLANTED = ("cannot open /Users", "alice-private", "planted-value", "hunter-planted", "secret-project")


class PlantedError(ValueError):
    """An error whose message holds a private path, a credential-like text and a URL with a user and password."""

    def __init__(self, *args, **kwargs):
        super().__init__(_MESSAGE)


class UnprintableError(ValueError):
    """An error whose text cannot be made: asking for it raises."""

    def __init__(self, *args, **kwargs):
        super().__init__(_MESSAGE)

    def __str__(self):
        raise RuntimeError("this error's text cannot be made")

    __repr__ = __str__


class InterruptingError(ValueError):
    """An error whose text is asked for while the job is interrupted."""

    def __init__(self, *args, **kwargs):
        super().__init__(_MESSAGE)

    def __str__(self):
        raise KeyboardInterrupt

    __repr__ = __str__


def _raising(error):
    def raising(*args, **kwargs):
        raise error()

    return raising


_MADE = []


@pytest.fixture(autouse=True)
def _no_beat_thread_is_left_running():
    """An interrupt that comes out of `close()` leaves the session's beat file thread running, and a later test of
    the same process would find it. Each session a test made has its beat file closed here, and a test whose
    session's thread still runs after that fails."""
    _MADE.clear()
    yield
    beats = [session._beat_file for session in _MADE if session._beat_file is not None]
    for beat in beats:
        beat.close()
    assert not [beat for beat in beats if beat._thread.is_alive()], "a beat file's thread was left running"


def _start(folder, auto_step=True, scaler=None):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    os.makedirs(folder, exist_ok=True)
    session = tq.init(model, sink=tq.JsonlSink(Path(folder) / "said.rank0.jsonl"), heartbeat_seconds=60.0, every=2,
                      auto_step=auto_step, quiet=True, scaler=scaler)
    _MADE.append(session)
    return model, optimizer, session


def _train(model, optimizer, session, steps, manual=False, grads=False):
    for _ in range(steps):
        optimizer.zero_grad()
        model(torch.randn(2, 4)).sum().backward()
        if grads:
            session.record_grads()
        optimizer.step()
        if manual:
            session.step()


def _scaled(model, optimizer, scaler, steps):
    for _ in range(steps):
        optimizer.zero_grad()
        scaler.scale(model(torch.randn(2, 4)).sum()).backward()
        scaler.step(optimizer)
        scaler.update()


def _closure(model, optimizer, steps):
    def closure():
        optimizer.zero_grad()
        loss = model(torch.randn(2, 4)).sum()
        loss.backward()
        return loss

    for _ in range(steps):
        optimizer.step(closure)


def _session_stop(error, patch, folder):
    model, optimizer, session = _start(folder)
    _train(model, optimizer, session, 3)
    session.stop(error())
    _train(model, optimizer, session, 2)
    return session


def _pre_step_hook(error, patch, folder):
    patch(Session, "_read_lead_grads", _raising(error))
    model, optimizer, session = _start(folder)
    _train(model, optimizer, session, 3)
    return session


def _post_step_hook(error, patch, folder):
    model, optimizer, session = _start(folder)
    _train(model, optimizer, session, 3)
    patch(capture_step, "_learning_rates", _raising(error))
    _train(model, optimizer, session, 2)
    return session


def _session_step(error, patch, folder):
    model, optimizer, session = _start(folder, auto_step=False)
    _train(model, optimizer, session, 3, manual=True)
    patch(_StepAccount, "commit", _raising(error))
    _train(model, optimizer, session, 2, manual=True)
    return session


def _record_grads(error, patch, folder):
    model, optimizer, session = _start(folder, auto_step=False)
    _train(model, optimizer, session, 3, manual=True, grads=True)
    patch(Session, "_read_grads", _raising(error))
    _train(model, optimizer, session, 2, manual=True, grads=True)
    return session


def _flush(error, patch, folder):
    model, optimizer, session = _start(folder)
    _train(model, optimizer, session, 3)
    patch(Session, "_flush_ring", _raising(error))
    session.flush()
    _train(model, optimizer, session, 2)
    return session


def _not_a_step_begin(error, patch, folder):
    model, optimizer, session = _start(folder)
    _train(model, optimizer, session, 3)
    patch(NotAStep, "_begin", _raising(error))
    with session.not_a_step():
        pass
    _train(model, optimizer, session, 2)
    return session


def _not_a_step_end(error, patch, folder):
    model, optimizer, session = _start(folder)
    _train(model, optimizer, session, 3)
    patch(NotAStep, "_put_back", _raising(error))
    with session.not_a_step():
        pass
    _train(model, optimizer, session, 2)
    return session


def _closure_grads(error, patch, folder):
    model, optimizer, session = _start(folder)
    _closure(model, optimizer, 3)
    patch(Session, "_read_grads", _raising(error))
    _closure(model, optimizer, 2)
    return session


def _sink_write(error, patch, folder):
    model, optimizer, session = _start(folder)
    _train(model, optimizer, session, 3)
    patch(tq.JsonlSink, "write", _raising(error))
    _train(model, optimizer, session, 4)
    return session


def _scaler_before_update(error, patch, folder):
    scaler = torch.amp.GradScaler("cpu")
    model, optimizer, session = _start(folder, scaler=scaler)
    _scaled(model, optimizer, scaler, 3)
    patch(_StepAccount, "record_scaler", _raising(error))
    _scaled(model, optimizer, scaler, 2)
    return session


def _scaler_after_update(error, patch, folder):
    scaler = torch.amp.GradScaler("cpu")
    model, optimizer, session = _start(folder, scaler=scaler)
    _scaled(model, optimizer, scaler, 3)
    patch(_StepAccount, "commit", _raising(error))
    _scaled(model, optimizer, scaler, 2)
    return session


def _sink_close(error, patch, folder):
    model, optimizer, session = _start(folder)
    _train(model, optimizer, session, 3)
    patch(tq.JsonlSink, "close", _raising(error))
    return session


_SITES = {
    "session-stop": (_session_stop, "the code around it raised"),
    "optimizer-pre-step-hook": (_pre_step_hook, "its hook before an optimizer's step raised"),
    "optimizer-post-step-hook": (_post_step_hook, "its hook after an optimizer's step raised"),
    "session-step": (_session_step, "session.step() raised"),
    "record-grads": (_record_grads, "reading the gradients raised"),
    "flush": (_flush, "moving a block of steps off the device raised"),
    "not-a-step-begin": (_not_a_step_begin, "session.not_a_step() raised"),
    "not-a-step-end": (_not_a_step_end, "ending session.not_a_step() raised"),
    "sink-close": (_sink_close, "stopped capturing for this session"),
    "optimizer-closure-grads": (_closure_grads, "its read of the gradients in an optimizer's closure raised"),
    "sink-write": (_sink_write, "its sink raised"),
    "scaler-before-update": (_scaler_before_update, "its hook before the scaler's update raised"),
    "scaler-after-update": (_scaler_after_update, "its hook after the scaler's update raised"),
}


def _run(site, error, patch, folder):
    """The site's training and `close()`, with every warning taken: whether capture stopped, and TensorQuill's
    warnings."""
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        session = _SITES[site][0](error, patch, folder)
        session.close()
    return session._stopped, [str(w.message) for w in shown if "TensorQuill" in str(w.message)]


def _named(said, site):
    found = [text for text in said if _SITES[site][1] in text and "stopped capturing" in text]
    assert len(found) == 1, said
    return found[0]


@pytest.mark.parametrize("site", sorted(_SITES))
def test_an_error_whose_text_raises_is_named_by_its_type_and_capture_stops_as_for_a_printable_one(
        site, monkeypatch, tmp_path):
    stopped, said = _run(site, PlantedError, monkeypatch.setattr, tmp_path / "printable")
    monkeypatch.undo()
    stopped_too, said_too = _run(site, UnprintableError, monkeypatch.setattr, tmp_path / "unprintable")
    assert stopped is True and stopped_too is True
    printed, unprinted = _named(said, site), _named(said_too, site)
    assert unprinted == printed.replace(f"PlantedError: {_MESSAGE}", "UnprintableError").replace(
        _MESSAGE, "UnprintableError")
    assert "cannot be made" not in " ".join(said_too)


@pytest.mark.parametrize("site", sorted(_SITES))
def test_the_message_is_on_the_console_alone(site, monkeypatch, tmp_path):
    folder = tmp_path / "planted"
    _, said = _run(site, PlantedError, monkeypatch.setattr, folder)
    assert _MESSAGE in _named(said, site)
    files = sorted(path.name for path in folder.iterdir())
    assert "said.rank0.jsonl" in files and "said.rank0.stop.json" in files and any(
        name.endswith(".run.json") for name in files), files
    blobs = {path.name: path.read_text(encoding="utf-8", errors="replace") for path in folder.iterdir()}
    records = [json.loads(line) for line in blobs["said.rank0.jsonl"].splitlines() if line.strip()]
    blobs["build_evidence"] = json.dumps(tq.build_evidence(records))
    for name, blob in blobs.items():
        for planted in _PLANTED:
            assert planted not in blob, (name, planted)


@pytest.mark.parametrize("site", sorted(_SITES))
def test_an_interrupt_raised_while_the_text_is_read_comes_out_into_training(site, monkeypatch, tmp_path):
    """The interrupt is not swallowed. Where the text is read before capture stops (every site but the sink's own
    failure, whose text is read inside the stop), capture has not stopped and `close()` then closes the file as usual;
    where the sink failed, capture has stopped when the interrupt comes out, with no warning given."""
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        with pytest.raises(KeyboardInterrupt):
            _SITES[site][0](InterruptingError, monkeypatch.setattr, tmp_path / "interrupted").close()
    [session] = _MADE
    assert not [w for w in shown if "stopped capturing" in str(w.message)]
    if site in ("sink-close", "sink-write"):
        assert session._stopped is True
    else:
        assert session._stopped is False
        monkeypatch.undo()
        session.close()
        assert session.closed and not session._stopped


_CHILD = """
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, {tests!r})
import pytest
import test_a_stop_warning_reads_the_errors_message_guarded as t
out = {{}}
for site in sorted(t._SITES):
    for error in (t.PlantedError, t.UnprintableError):
        with pytest.MonkeyPatch.context() as mp:
            try:
                session = t._SITES[site][0](error, mp.setattr, Path({folder!r}) / (site + error.__name__))
                session.close()
                out[site + " " + error.__name__] = session._stopped
            except BaseException as raised:
                out[site + " " + error.__name__] = "raised " + type(raised).__name__
print(json.dumps(out))
"""


def test_under_python_w_error_nothing_is_raised_and_capture_stops_as_for_a_printable_error(tmp_path):
    tests = str(Path(__file__).resolve().parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(Path(tq.__file__).parents[1]),
                                                                       os.environ.get("PYTHONPATH")]))}
    done = subprocess.run(
        [sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c",
         _CHILD.format(tests=tests, folder=str(tmp_path))],
        capture_output=True, text=True, env=env, timeout=600, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    for site in _SITES:
        assert out[f"{site} PlantedError"] is True, (site, out, done.stderr[-3000:])
        assert out[f"{site} UnprintableError"] is True, (site, out, done.stderr[-3000:])
    assert "UnprintableError" in done.stderr and "cannot be made" not in done.stderr
