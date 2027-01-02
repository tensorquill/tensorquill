"""What a session puts on a model and on PyTorch, over more than one session: the `clip_grad_norm_` watch, and the
forward hooks a closed session leaves for the next one.

Findings CS-1 to CS-4 of the Dec 20, 2026 bug hunt. Twenty-four of the cases here failed on `6164625f` before
the fix; the other nine hold what the fix must leave as it was.
"""

from __future__ import annotations

import copy
import gc
import io
import logging
import warnings
import weakref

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


class Net(nn.Module):
    """Three blocks and a head, as the bug hunt's scripts used."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(8, 8), nn.Tanh()) for _ in range(3)])
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def _hook_tables(model: nn.Module) -> dict[str, tuple]:
    """Every forward hook and pre-hook on every module of `model`: the keys PyTorch gave them and which objects
    they are, in order."""
    return {
        name: tuple((table, tuple((key, id(hook)) for key, hook in getattr(module, table).items()))
                    for table in ("_forward_pre_hooks", "_forward_hooks"))
        for name, module in model.named_modules()
    }


def _count_hooks(model: nn.Module) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


class _Operations(torch.utils._python_dispatch.TorchDispatchMode):
    """Counts the tensor operations made while it is on."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += 1
        return func(*args, **(kwargs or {}))


def _forward_operations(model: nn.Module, x: torch.Tensor) -> int:
    with _Operations() as counted:
        model(x)
    return counted.count


def test_ten_sessions_on_one_model_leave_one_set_of_hooks_that_does_nothing_after_close():
    """CS-3: a closed session's forward hooks stay on the model (taking one off a compiled module compiles it
    again) and the next session with the same options takes them over, so ten sessions leave the hooks of one. After
    a close a forward makes the tensor operations it makes on a model no session ever watched; with a session
    open it makes more. Each session records every block's statistics, the first as the tenth."""
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    bare = _forward_operations(model, x)
    assert _count_hooks(model) == 0
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    tables, peaks = [], []
    for _ in range(10):
        session = _open(model)
        tables.append(_hook_tables(model))
        assert _forward_operations(model, x) > bare
        opt.zero_grad()
        hidden = model.blocks[0](x)
        peak = float(hidden.detach().abs().max())
        model.head(model.blocks[2](model.blocks[1](hidden))).pow(2).mean().backward()
        opt.step()
        session.close()
        assert _forward_operations(model, x) == bare
        [record] = _steps(session)
        assert sorted(record["layers"]) == ["blocks.0", "blocks.1", "blocks.2"]
        peaks.append((record["layers"]["blocks.0"]["abs_max"], peak))

    assert all(table == tables[0] for table in tables)
    assert _count_hooks(model) == 3
    assert [got for got, _ in peaks] == [pytest.approx(want, rel=1e-6) for _, want in peaks]


def _counting(backend: str = "aot_eager"):
    """`backend` with a count of the graphs it compiled and of the calls made into what it compiled."""
    from torch._dynamo.backends.registry import lookup_backend

    inner = lookup_backend(backend)
    count = {"graphs": 0, "calls": 0}

    def compile_graph(gm, example_inputs):
        count["graphs"] += 1
        run = inner(gm, example_inputs)

        def call(*args):
            count["calls"] += 1
            return run(*args)

        return call

    return compile_graph, count


class _DynamoLog:
    """What `torch._dynamo` logs while it is open, where PyTorch says it hit its limit of compiled entries."""

    def __enter__(self):
        self.stream = io.StringIO()
        self.handler = logging.StreamHandler(self.stream)
        logging.getLogger("torch._dynamo").addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        logging.getLogger("torch._dynamo").removeHandler(self.handler)

    def limit_hits(self) -> list[str]:
        return [line for line in self.stream.getvalue().splitlines() if "hit config." in line]


def _peaks(model: nn.Module, x: torch.Tensor, steps: int) -> list[list[float]]:
    """The largest magnitude of each block's output on each of `steps` SGD steps of an uncompiled copy of
    `model`, read by plain hooks of the test's own."""
    twin = copy.deepcopy(model)
    opt = torch.optim.SGD(twin.parameters(), lr=0.01)
    seen: list[list[float]] = [[] for _ in twin.blocks]
    for block, into in zip(twin.blocks, seen):
        block.register_forward_hook(lambda m, a, out, into=into: into.append(float(out.detach().abs().max())))
    for _ in range(steps):
        opt.zero_grad()
        twin(x).pow(2).mean().backward()
        opt.step()
    return [[into[step] for into in seen] for step in range(steps)]


SESSIONS, STEPS = 11, 2


@pytest.mark.parametrize("form", ("Module.compile", "torch.compile"))
def test_eleven_sessions_on_one_compiled_model_compile_it_once_and_each_records_its_blocks(form):
    """CS-1: a new session on a compiled model adds no hook, so PyTorch compiles nothing again: over eleven
    sessions (PyTorch's limit of compiled entries is 8) the graphs compiled are the first session's, every
    forward of every session goes through compiled code, the limit is never hit, no module's hooks change after
    the first `init`, and each session's records hold every block's statistics, equal to an uncompiled copy's."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    want = _peaks(model, x, SESSIONS * STEPS)
    compile_graph, count = _counting()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    call = None
    tables, graphs, calls, got = [], [], [], []
    with _DynamoLog() as log:
        for _ in range(SESSIONS):
            session = _open(model)
            if call is None:
                if form == "Module.compile":
                    model.compile(backend=compile_graph)
                    call = model
                else:
                    call = torch.compile(model, backend=compile_graph)
            tables.append(_hook_tables(model))
            for _ in range(STEPS):
                opt.zero_grad()
                call(x).pow(2).mean().backward()
                opt.step()
            session.close()
            graphs.append(count["graphs"])
            calls.append(count["calls"])
            got += [[r["layers"][f"blocks.{i}"]["abs_max"] for i in range(3)] for r in _steps(session)]
            tables.append(_hook_tables(model))

    assert graphs == [graphs[0]] * SESSIONS and graphs[0] >= 1
    per_session = calls[0]
    assert per_session >= STEPS and calls == [per_session * (k + 1) for k in range(SESSIONS)]
    assert log.limit_hits() == []
    assert all(table == tables[0] for table in tables)
    assert len(got) == SESSIONS * STEPS
    for step, (have, expected) in enumerate(zip(got, want)):
        assert have == pytest.approx(expected, rel=1e-5), step


def _step(model, opt, x) -> None:
    opt.zero_grad()
    model(x).pow(2).mean().backward()
    opt.step()


def test_a_users_own_hooks_stay_where_they_are_and_run_once_a_forward():
    """Hooks the user put on the model, before the first session, between two and while one is open, are never
    taken off or put on again by a session starting or closing, and a session still takes the closed one's
    hooks over with them there."""
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    ran = {"before": 0, "between": 0, "during": 0}
    handles = {"before": model.blocks[0].register_forward_hook(lambda *a: ran.__setitem__("before", ran["before"] + 1))}
    first = _open(model)
    ours = {name: [key for _, keys in tables for key in keys] for name, tables in _hook_tables(model).items()}
    _step(model, opt, x)
    first.close()
    handles["between"] = model.blocks[0].register_forward_hook(
        lambda *a: ran.__setitem__("between", ran["between"] + 1))
    second = _open(model)
    handles["during"] = model.head.register_forward_pre_hook(lambda *a: ran.__setitem__("during", ran["during"] + 1))
    _step(model, opt, x)
    second.close()

    assert ran == {"before": 2, "between": 1, "during": 1}
    assert [handle.id in handle.hooks_dict_ref() for handle in handles.values()] == [True, True, True]
    after = {name: [key for _, keys in tables for key in keys] for name, tables in _hook_tables(model).items()}
    users = {(handle.id, id(handle.hooks_dict_ref()[handle.id])) for handle in handles.values()}
    assert {name: [key for key in keys if key not in users] for name, keys in after.items()} == {
        name: [key for key in keys if key not in users] for name, keys in ours.items()}
    assert sorted(_steps(second)[0]["layers"]) == ["blocks.0", "blocks.1", "blocks.2"]


def test_a_session_watching_other_modules_takes_the_closed_sessions_hooks_off_and_puts_its_own_on():
    """Hooks do not pile up when the options change: a session that would put other hooks on leaves the model
    with exactly the hooks it would have put on a model no session ever watched, and records its own modules."""
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(3):
        _open(model).close()
        session = _open(model, layers=["head", "blocks.1"])
        _step(model, opt, x)
        session.close()
        assert sorted(_steps(session)[0]["layers"]) == ["blocks.1", "head"]
        assert {name: len(tables[1][1]) for name, tables in _hook_tables(model).items() if tables[1][1]} == {
            "blocks.1": 1, "head": 1}
    _open(model).close()
    assert {name: len(tables[1][1]) for name, tables in _hook_tables(model).items() if tables[1][1]} == {
        "blocks.0": 1, "blocks.1": 1, "blocks.2": 1}


def test_a_block_replaced_between_sessions_is_watched_by_the_next_session():
    """The closed session's hooks are taken over only while every one is still on the module it was put on: a
    block the user replaced has none, so the next session puts hooks on the model as it is now."""
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    _open(model).close()
    model.blocks[1] = nn.Sequential(nn.Linear(8, 8), nn.Tanh())
    session = _open(model)
    _step(model, opt, x)
    session.close()
    assert sorted(_steps(session)[0]["layers"]) == ["blocks.0", "blocks.1", "blocks.2"]
    assert _count_hooks(model) == 3


def test_an_init_that_fails_late_leaves_a_fresh_model_bare_and_a_closed_sessions_hooks_as_they_were(monkeypatch):
    """A session that is not made leaves nothing behind (the last thing `init` puts in place, the data-loader
    timer, fails here): on a model no session watched, no hook; on a model a closed session's hooks are on, those
    very hooks, still doing nothing, and still taken over by the next session."""
    from tensorquill import datawait

    def late(session: object) -> None:
        raise RuntimeError("late")

    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    bare = _forward_operations(model, x)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    monkeypatch.setattr(datawait, "watch", late)
    with pytest.raises(RuntimeError, match="late"):
        _open(model, data_wait=True)
    assert _count_hooks(model) == 0
    monkeypatch.undo()

    _open(model, data_wait=True).close()
    kept = _hook_tables(model)
    monkeypatch.setattr(datawait, "watch", late)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="late"):
            _open(model, data_wait=True)
        assert _hook_tables(model) == kept
        assert _forward_operations(model, x) == bare
    monkeypatch.undo()

    session = _open(model, data_wait=True)
    assert _hook_tables(model) == kept
    _step(model, opt, x)
    session.close()
    assert sorted(_steps(session)[0]["layers"]) == ["blocks.0", "blocks.1", "blocks.2"]


def test_closing_a_session_again_after_the_next_one_took_its_hooks_leaves_them_at_work():
    """`close()` called again on a closed session (a callback and a `with` block both closing it, the exit
    close) changes nothing for the session that has its hooks now."""
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    first = _open(model)
    first.close()
    first.close()
    second = _open(model)
    first.close()
    _step(model, opt, x)
    first.close()
    _step(model, opt, x)
    second.close()
    second.close()
    assert [sorted(r["layers"]) for r in _steps(second)] == [["blocks.0", "blocks.1", "blocks.2"]] * 2
    assert _count_hooks(model) == 3


def test_two_sessions_open_at_once_each_record_and_later_sessions_add_no_hook():
    """Two sessions open on one model at the same time have a set of hooks each, as before; once both are
    closed, later sessions take those over, one at a time or two at once, and the model keeps the hooks of two."""
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(3):
        pair = [_open(model), _open(model)]
        _step(model, opt, x)
        for session in pair:
            session.close()
            assert sorted(_steps(session)[0]["layers"]) == ["blocks.0", "blocks.1", "blocks.2"]
        assert _count_hooks(model) == 6
        alone = _open(model)
        _step(model, opt, x)
        alone.close()
        assert sorted(_steps(alone)[0]["layers"]) == ["blocks.0", "blocks.1", "blocks.2"]
        assert _count_hooks(model) == 6


ACTIVATION_KINDS = ("activation_spike", "activation_drift", "dead_activations")


def _late(warned) -> list[str]:
    return [str(w.message) for w in warned if "before tensorquill.init" in str(w.message)]


@pytest.mark.parametrize("form", ("Module.compile", "torch.compile"))
def test_init_after_the_first_compiled_call_warns_and_says_which_blocks_it_does_not_read(form):
    """CS-2: compiled code made before `init` holds none of its hooks, so no block is read. The session says so
    once, the first record names every block under `layers_not_read`, and the reader then reports the three
    activation checks as unavailable and the run as degraded (they read not configured, and the run healthy)."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    if form == "Module.compile":
        model.compile(backend="aot_eager")
        call = model
    else:
        call = torch.compile(model, backend="aot_eager")
    call(x)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=2, heartbeat_seconds=None)
        for _ in range(6):
            opt.zero_grad()
            call(x).pow(2).mean().backward()
            opt.step()
        session.close()
    records = _steps(session)

    assert [r.get("layers") for r in records] == [{}] * 6
    assert sorted(records[0]["layers_not_read"]) == ["blocks.0", "blocks.1", "blocks.2"]
    assert all("layers_not_read" not in r for r in records[1:])
    assert all("before tensorquill.init" in why for why in records[0]["layers_not_read"].values())
    [said] = _late(warned)
    assert "blocks.0" in said and "blocks.2" in said
    evidence = tensorquill.build_evidence(records)
    assert {kind: evidence["kind_checks"][kind]["value"] for kind in ACTIVATION_KINDS} == dict.fromkeys(
        ACTIVATION_KINDS, "unavailable")
    assert evidence["run_state"]["state"] == "degraded"


def test_init_after_blocks_compiled_one_by_one_were_called_names_the_layers_inside_them_and_reads_the_rest():
    """With every layer watched and each block compiled on its own and called before `init`, the head, outside
    the blocks, is read, and no layer inside a block is left both unread and unnamed. Where PyTorch does not run
    a hook put on after a block's code was made (2.15), the record names those layers, the reader judges the
    head and lists the others as not judged, and one warning says it. Where it compiles the block again for the
    new hook (2.6), they are read, and nothing is named or said."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    for block in model.blocks:
        block.compile(backend="aot_eager")
    model(x)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=2, heartbeat_seconds=None,
                                   layers="all")
        for _ in range(4):
            _step(model, opt, x)
        session.close()
    records = _steps(session)
    inside = ["blocks.0.0", "blocks.1.0", "blocks.2.0"]
    read = sorted(records[0]["layers"])
    named = sorted(records[0].get("layers_not_read", {}))

    assert read in (["head"], [*inside, "head"]) and sorted(read + named) == [*inside, "head"]
    assert [sorted(r["layers"]) for r in records] == [read] * 4
    assert all("layers_not_read" not in r for r in records[1:])
    assert len(_late(warned)) == (1 if named else 0)
    evidence = tensorquill.build_evidence(records)
    if named:
        [entry] = [item for item in evidence["not_checked"] if item.get("check") == "layers"]
        assert entry["coverage"] == "partial" and entry["modules"] == inside
        assert evidence["kind_checks"]["dead_activations"]["modules_not_judged"] == inside
        assert evidence["run_state"]["state"] == "degraded"
    else:
        assert not [item for item in evidence.get("not_checked", []) if item.get("check") == "layers"]


def test_a_model_that_is_read_names_no_block_whatever_was_compiled_before():
    """Nothing is named and nothing said for a session whose blocks are read: in the documented order (`init`,
    then the first compiled call), on a second session over the same compiled code, and on an uncompiled model
    of a class another model of which was compiled and called earlier."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    compiled, plain = Net(), Net()
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        sessions = [_open(compiled)]
        compiled.compile(backend="aot_eager")
        opt = torch.optim.SGD(compiled.parameters(), lr=0.01)
        _step(compiled, opt, x)
        sessions[-1].close()
        sessions.append(_open(compiled))
        _step(compiled, opt, x)
        sessions[-1].close()
        sessions.append(_open(plain))
        _step(plain, torch.optim.SGD(plain.parameters(), lr=0.01), x)
        sessions[-1].close()
    for session in sessions:
        [record] = _steps(session)
        assert sorted(record["layers"]) == ["blocks.0", "blocks.1", "blocks.2"]
        assert "layers_not_read" not in record
    assert _late(warned) == []


class Routed(nn.Module):
    """Two blocks, each with a gate whose output is the logits over four experts."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.ModuleDict({"gate": nn.Linear(8, 4), "mix": nn.Linear(4, 8)})
                                     for _ in range(2)])
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        for block in self.blocks:
            x = torch.tanh(block["mix"](torch.softmax(block["gate"](x), dim=-1)))
        return self.head(x)


@pytest.mark.parametrize("compiled", (False, True))
def test_routers_are_counted_by_every_session_that_takes_the_hooks_over(compiled):
    """A router's counts are written by the hook into a buffer the next session takes over with the hook: each
    of four sessions records every token of its own steps, no more (none left from the session before, none
    from the forward made between two sessions), and no hook is added. The watched blocks here are containers
    the model never calls: no session names them as not read, the later ones over compiled code neither."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    model, x = Routed(), torch.randn(6, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    routers = {"blocks.0.gate": tensorquill.Router(4), "blocks.1.gate": tensorquill.Router(4)}
    tables = []
    for number in range(4):
        session = _open(model, capture="full", routers=dict(routers), token_entropy=True)
        if compiled and number == 0:
            model.compile(backend="aot_eager")
        tables.append(_hook_tables(model))
        for _ in range(2):
            _step(model, opt, x)
        session.close()
        model(x)
        records = _steps(session)
        assert [{name: sum(counts) for name, counts in r["moe"].items()} for r in records] == [
            {"blocks.0.gate": 6, "blocks.1.gate": 6}] * 2
        assert all("moe_refused" not in r and "layers_not_read" not in r for r in records)
        assert [sorted(r["token_entropy"]) for r in records] == [["blocks.0.gate", "blocks.1.gate"]] * 2
    assert all(table == tables[0] for table in tables)


def test_the_probe_reads_every_block_in_each_session_that_takes_the_hooks_over():
    """The probe's hooks close over one state, which the next session takes over with them: each of three
    sessions' probes reads every block's histogram, and no hook is added."""
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    tables = []
    for _ in range(3):
        session = _open(model, probe=torch.randn(3, 8), probe_every=1)
        tables.append(_hook_tables(model))
        _step(model, opt, x)
        session.close()
        [record] = _steps(session)
        assert sorted(record["probe"]["histograms"]) == ["blocks.0", "blocks.1", "blocks.2"]
        assert "error" not in record["probe"]
    assert all(table == tables[0] for table in tables)


class NestedBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inner = nn.Linear(8, 8)

    def forward(self, x):
        return {"h": {"x": torch.tanh(self.inner(x))}}


class NestedNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([NestedBlock() for _ in range(3)])
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)["h"]["x"]
        return self.head(x)


@pytest.mark.parametrize("compiled", (False, True))
def test_a_block_no_hook_can_read_is_named_by_every_session_that_takes_the_hooks_over(compiled):
    """A block whose output is refused is named with the hook's reason by each session, not only the one whose
    hooks first found it: under `torch.compile` the reason is a constant of the trace, which no later session
    traces again."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    model, x = NestedNet(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for number in range(3):
        session = _open(model)
        if compiled and number == 0:
            model.compile(backend="aot_eager")
        _step(model, opt, x)
        session.close()
        [record] = _steps(session)
        assert record.get("layers") == {}
        assert sorted(record["layers_not_read"]) == ["blocks.0", "blocks.1", "blocks.2"]
        assert all("no real floating-point tensor" in why for why in record["layers_not_read"].values())


@pytest.mark.parametrize("compiled", (False, True))
def test_a_router_no_hook_can_count_is_refused_by_every_session_that_takes_the_hooks_over(compiled):
    """A router's refusal is found by the hook, which the next session takes over: each of three sessions writes
    it in its own first record, with the hook's reason."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    tables = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for number in range(3):
            session = _open(model, routers={"blocks.0.0": tensorquill.Router(5)})
            if compiled and number == 0:
                model.compile(backend="aot_eager")
            tables.append(_hook_tables(model))
            _step(model, opt, x)
            session.close()
            [record] = _steps(session)
            assert list(record["moe_refused"]) == ["blocks.0.0"]
            assert "moe" not in record or "blocks.0.0" not in record["moe"]
    assert all(table == tables[0] for table in tables)


def _hook_tensors(model: nn.Module) -> list[torch.Tensor]:
    """Every tensor a forward hook on `model` closes over, itself or through a function it closes over: the
    buffers a session's hooks write into."""
    found: dict[int, torch.Tensor] = {}
    seen: set[int] = set()

    def walk(function: object) -> None:
        if id(function) in seen:
            return
        seen.add(id(function))
        for cell in getattr(function, "__closure__", None) or ():
            held = cell.cell_contents
            if isinstance(held, torch.Tensor):
                found[id(held)] = held
            elif callable(held):
                walk(held)

    for module in model.modules():
        for hook in module._forward_hooks.values():
            walk(hook)
    return list(found.values())


@pytest.mark.parametrize("case", ("layers", "probe", "a router function that holds the model"))
def test_nothing_of_a_closed_session_outlives_its_model(case):
    """The hooks a closed session leaves stay with the model and go with it: once the model and the session are
    let go of, the model is collected, and so is every buffer its hooks wrote into, with no later `init` needed
    to clear them out. Also when what the user gave the session holds the model itself (a router's `indices`
    function), or the probe is on."""

    def run() -> list[weakref.ref]:
        torch.manual_seed(0)
        if case == "a router function that holds the model":
            model, x = Routed(), torch.randn(6, 8)
            routers = {"blocks.0.gate": tensorquill.Router(4, indices=lambda out, model=model: out.argmax(-1)),
                       "blocks.1.gate": tensorquill.Router(4)}
            session = _open(model, capture="full", routers=routers)
        elif case == "probe":
            model, x = Net(), torch.randn(4, 8)
            session = _open(model, probe=torch.randn(3, 8), probe_every=1)
        else:
            model, x = Net(), torch.randn(4, 8)
            session = _open(model)
        _step(model, torch.optim.SGD(model.parameters(), lr=0.01), x)
        session.close()
        buffers = _hook_tensors(model)
        assert buffers
        return [weakref.ref(model), weakref.ref(session), *(weakref.ref(buffer) for buffer in buffers)]

    refs = run()
    gc.collect()
    assert [ref() is not None for ref in refs] == [False] * len(refs)


class _Refuses(RuntimeError):
    pass


def _refuse_hooks(module: nn.Module) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise _Refuses("no hook here")

    module.register_forward_hook = refuse  # type: ignore[method-assign]


@pytest.mark.parametrize("where", ("blocks.1", "blocks.2", "blocks.0.0"))
def test_an_init_that_fails_while_putting_its_hooks_on_takes_off_those_already_on(where):
    """A module that refuses its hook part of the way through (the second or the last watched block, or the
    router after every block) ends `init` with that error and leaves no hook on any module: those put on before
    it are taken off. A closed session's hooks on the model stay as they were, and the next session that fits
    them takes them over."""
    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    options = {"capture": "full", "routers": {"blocks.0.0": tensorquill.Router(8)}}

    _refuse_hooks(model.get_submodule(where))
    with pytest.raises(_Refuses):
        _open(model, **options)
    assert _count_hooks(model) == 0
    del model.get_submodule(where).register_forward_hook

    _open(model).close()
    kept = _hook_tables(model)
    _refuse_hooks(model.get_submodule(where))
    with pytest.raises(_Refuses):
        _open(model, **options)
    assert _hook_tables(model) == kept
    del model.get_submodule(where).register_forward_hook

    session = _open(model)
    assert _hook_tables(model) == kept
    _step(model, opt, x)
    session.close()
    assert sorted(_steps(session)[0]["layers"]) == ["blocks.0", "blocks.1", "blocks.2"]


@pytest.mark.parametrize("form", ("torch.compile", "a compiled function"))
def test_init_after_a_compiled_call_of_a_model_that_shows_no_sign_of_it_names_every_layer(form):
    """A model of PyTorch's own class (`nn.Sequential`) compiled from outside and called before `init` carries
    nothing that says so, and neither does one called by a compiled function. The session reports what it sees,
    an optimizer at work on the model and no watched layer read: one warning, every layer under
    `layers_not_read` with that (not a compilation it did not see), the three activation checks unavailable and
    the run degraded (it read healthy with no layer and no word)."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    model, x = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1)), torch.randn(4, 4)
    if form == "torch.compile":
        call = torch.compile(model, backend="aot_eager")
    else:
        call = torch.compile(lambda x: model(x), backend="aot_eager")
    call(x)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=2, heartbeat_seconds=None,
                                   layers="all")
        for _ in range(6):
            opt.zero_grad()
            call(x).sum().backward()
            opt.step()
        session.close()
    records = _steps(session)

    assert session.layer_names and [r.get("layers") for r in records] == [{}] * 6
    assert sorted(records[0]["layers_not_read"]) == sorted(session.layer_names)
    assert all("layers_not_read" not in r for r in records[1:])
    for why in records[0]["layers_not_read"].values():
        assert "none of the first 2 steps" in why and "before tensorquill.init" in why
        assert "was compiled in place" not in why and "held compiled code" not in why
    assert len(_late(warned)) == 1
    evidence = tensorquill.build_evidence(records)
    assert {kind: evidence["kind_checks"][kind]["value"] for kind in ACTIVATION_KINDS} == dict.fromkeys(
        ACTIVATION_KINDS, "unavailable")
    assert evidence["run_state"]["state"] == "degraded"


class Branching(nn.Module):
    """Three blocks, the last of which the forward never calls."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(8, 8), nn.Tanh()) for _ in range(3)])
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        return self.head(self.blocks[1](self.blocks[0](x)))


def test_a_model_that_leaves_a_block_out_and_a_session_asked_for_no_layer_name_nothing():
    """What the rule for a session that read no watched module must leave alone: a model that does not call one
    of its watched blocks (the others are read, so the hooks run), and a session asked to watch no layer, whose
    model is not even called."""
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        model = Branching()
        session = _open(model)
        _step(model, torch.optim.SGD(model.parameters(), lr=0.01), x)
        session.close()
        [record] = _steps(session)
        assert sorted(record["layers"]) == ["blocks.0", "blocks.1"] and "layers_not_read" not in record

        session = _open(Net(), layers=(), auto_step=False)
        session.step()
        session.close()
        [record] = _steps(session)
        assert "layers_not_read" not in record
    assert _late(warned) == []


def test_steps_made_with_no_optimizer_at_work_and_modules_the_user_listed_name_nothing():
    """What else the rule leaves alone, as the records promised before it. Steps counted by hand on a model that
    is never called, with no optimizer seen, say nothing of a forward: no block is named. And modules listed in
    `layers=` are the reader's: compiled from outside and called before `init`, the session names none, and the
    reader names each one no record carries, so the run still reads degraded."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        session = _open(Net(), auto_step=False)
        for _ in range(3):
            session.step()
        session.close()
        assert all("layers_not_read" not in r for r in _steps(session))

        model, x = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1)), torch.randn(4, 4)
        call = torch.compile(model, backend="aot_eager")
        call(x)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        session = _open(model, layers=["0", "2"])
        for _ in range(3):
            opt.zero_grad()
            call(x).sum().backward()
            opt.step()
        session.close()
    records = _steps(session)
    assert len(records) == 3 and all("layers_not_read" not in r for r in records)
    assert _late(warned) == []
    evidence = tensorquill.build_evidence(records)
    [entry] = [item for item in evidence["not_checked"] if item.get("check") == "layers"]
    assert entry["coverage"] == "none" and entry["modules"] == ["0", "2"]
    assert evidence["run_state"]["state"] == "degraded"


def test_an_init_that_fails_between_a_probe_blocks_two_hooks_takes_the_first_off():
    """The probe puts a pre-hook and then a hook on each block. A block that takes the first and refuses the
    second ends `init` with that error and leaves no hook of the session's on any module, the pre-hook just
    put on among them; the user's own hooks on that block stay as they were."""
    torch.manual_seed(0)
    model = Net()
    block = model.blocks[1]
    block.register_forward_pre_hook(lambda module, args: None)
    block.register_forward_hook(lambda module, args, output: None)
    mine = _hook_tables(model)
    register, pre_hooks_on = block.register_forward_hook, []

    def refuse_the_probes(*args: object, **kwargs: object) -> object:
        pre_hooks_on.append(len(block._forward_pre_hooks))
        if len(pre_hooks_on) == 2:
            raise _Refuses("no hook here")
        return register(*args, **kwargs)

    block.register_forward_hook = refuse_the_probes  # type: ignore[method-assign]
    with pytest.raises(_Refuses):
        _open(model, probe=torch.randn(3, 8), probe_every=1)
    del block.register_forward_hook
    assert pre_hooks_on == [1, 2]  # the layer hook went on; the probe's pre-hook was on when its hook was refused
    assert _hook_tables(model) == mine


@pytest.mark.parametrize("phase", ["pre", "post"])
@pytest.mark.parametrize("opening", [True, False], ids=["start-peer", "close-peer"])
def test_overlapping_sessions_do_not_interrupt_an_optimizer_hook_iteration(phase, opening):
    """PyTorch walks live hook dictionaries. Starting or retiring a peer cannot resize either one."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from torch.optim import optimizer as hooks

    paused, release = threading.Event(), threading.Event()
    current, peer = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    first = torch.optim.SGD(current.parameters(), lr=.5)
    second = torch.optim.SGD(peer.parameters(), lr=.25)
    order = []

    def pause(optimizer, args, kwargs):
        if optimizer is first:
            order.append(phase)
            paused.set()
            assert release.wait(10)

    def installed():
        return tuple(hooks._global_optimizer_pre_hooks), tuple(hooks._global_optimizer_post_hooks)

    baseline = installed()
    register = hooks.register_optimizer_step_pre_hook if phase == "pre" else hooks.register_optimizer_step_post_hook
    handle = register(pause)
    try:
        with _open(current) as active, ThreadPoolExecutor(max_workers=1) as worker:
            other = None if opening else _open(peer)
            try:
                before = current.weight.detach().clone()
                current(torch.tensor([[2.]])).sum().backward()
                task = worker.submit(first.step)
                try:
                    assert paused.wait(10)
                    if opening:
                        other = _open(peer)
                    peer(torch.tensor([[3.]])).sum().backward()
                    second.step()
                    if not opening:
                        other.close()
                finally:
                    release.set()
                task.result(timeout=10)
            finally:
                if other is not None:
                    other.close()
        assert order == [phase]
        assert torch.equal(current.weight, before - 1)
        assert [row["grad_norm"] for row in _steps(active)] == [2.]
        assert [row["grad_norm"] for row in _steps(other)] == [3.]
    finally:
        handle.remove()
    assert installed() == baseline


def test_a_failed_writer_leaves_other_optimizer_subscribers_active():
    from test_capture_sink_failure import _stopped_by_a_failing_sink

    failing, healthy = nn.Linear(4, 4), nn.Linear(1, 1)
    optimizer = torch.optim.SGD(healthy.parameters(), lr=.1)
    with _open(healthy) as live:
        with pytest.warns(RuntimeWarning, match="disk gone"):
            stopped = _stopped_by_a_failing_sink(failing, torch.optim.SGD(failing.parameters(), lr=.1))
        try:
            healthy(torch.ones(1, 1)).sum().backward()
            optimizer.step()
        finally:
            stopped.close()
        optimizer.step()
    assert [row["step"] for row in _steps(live)] == [0, 1]
