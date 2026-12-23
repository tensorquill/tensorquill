"""What a session puts on a model and on PyTorch, over more than one session: the `clip_grad_norm_` watch, and the
forward hooks a closed session leaves for the next one.

Each test here failed on `6164625f` (findings CS-1 to CS-4 of the Dec 20, 2026 bug hunt) before its fix.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.utils as nn_utils
import torch.nn.utils.clip_grad as clip_module
from torch import nn

import tensorquill


def _open(model, **kwargs):
    return tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None, **kwargs)


def _steps(session) -> list[dict]:
    return [r for r in session._sink.records if "step" in r]


@pytest.fixture
def clip_names():
    """Both of PyTorch's names for `clip_grad_norm_`, put back as they were after the test."""
    before = nn_utils.clip_grad_norm_, clip_module.clip_grad_norm_
    yield before
    nn_utils.clip_grad_norm_, clip_module.clip_grad_norm_ = before


def test_a_clip_function_put_in_between_two_sessions_is_called_and_left_in_place(clip_names):
    """CS-4: a library that replaces `torch.nn.utils.clip_grad_norm_` after one session closed is the one the
    next session's watch calls, the norm it returns is recorded, and the next close leaves it where it was, on
    the name it was put on and on no other."""
    torchs, by_module = clip_names
    model = nn.Linear(4, 2)
    _open(model).close()
    assert nn_utils.clip_grad_norm_ is torchs

    calls = []

    def mine(parameters, max_norm, *args, **kwargs):
        calls.append(max_norm)
        return torchs(parameters, max_norm, *args, **kwargs)

    nn_utils.clip_grad_norm_ = mine
    session = _open(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.ones(3, 4)).sum().backward()
    norm = float(torch.linalg.vector_norm(torch.cat([p.grad.reshape(-1) for p in model.parameters()])))
    nn_utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    session.close()

    assert calls == [1.0]
    assert [r["clip_grad_norm"] for r in _steps(session)] == [pytest.approx(norm)]
    assert nn_utils.clip_grad_norm_ is mine
    assert clip_module.clip_grad_norm_ is by_module


def test_a_function_wrapped_around_the_watch_during_a_session_is_called_once_and_recorded_once(clip_names):
    """A library that wraps `torch.nn.utils.clip_grad_norm_` while a session is open wraps the watch's own
    wrapper, and its function stays in place after the close. The next session's watch calls that function, which
    calls the earlier wrapper and so torch's: one call of each, one norm recorded, and the function still in
    place after the second close."""
    torchs, _ = clip_names
    model = nn.Linear(4, 2)
    first = _open(model)
    inner = nn_utils.clip_grad_norm_
    assert inner is not torchs
    calls = []

    def outer(parameters, max_norm, *args, **kwargs):
        calls.append(max_norm)
        return inner(parameters, max_norm, *args, **kwargs)

    nn_utils.clip_grad_norm_ = outer
    first.close()
    assert nn_utils.clip_grad_norm_ is outer

    session = _open(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.ones(3, 4)).sum().backward()
    norm = float(torch.linalg.vector_norm(torch.cat([p.grad.reshape(-1) for p in model.parameters()])))
    nn_utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    session.close()

    assert calls == [1.0]
    assert [r["clip_grad_norm"] for r in _steps(session)] == [pytest.approx(norm)]
    assert nn_utils.clip_grad_norm_ is outer


def test_sessions_that_find_the_same_clip_function_install_the_same_wrapper(clip_names):
    """Compiled code that calls `clip_grad_norm_` is guarded on which function the name holds, so every session
    that finds torch's own function there puts the same wrapper in its place."""
    torchs, _ = clip_names
    model = nn.Linear(4, 2)
    seen = []
    for _ in range(3):
        session = _open(model)
        seen.append((nn_utils.clip_grad_norm_, clip_module.clip_grad_norm_))
        session.close()
        assert (nn_utils.clip_grad_norm_, clip_module.clip_grad_norm_) == (torchs, torchs)
    assert all(pair == seen[0] and pair[0] is pair[1] and pair[0] is not torchs for pair in seen)
