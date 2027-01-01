"""An error raised while training is kept by its type's name alone.

Where capture catches an error inside a hook (a module's forward hook, a router's, the probe's block, head and attention
hooks) or on the optimizer step's path (the step end, the update readers, the gradients' reading, the replica
observation, the probe's pass and its FSDP2 units, the frozen-parameter check at a step end), the reason it keeps says the
error's type and nothing after it. No message text of the error is kept in a record, the evidence, the evidence
command's report or a warning, and the message is never asked for there: an error whose `__str__` and `__repr__` count
their calls is never asked, and one whose `__str__` raises leaves training going on. Each site is reached by the real
path, as a script would meet it, with the error raised where the site catches it.
"""

import contextlib
import json
import warnings
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import tensorquill as tq
from _reader_helpers import write
from test_error_texts_cleaned_before_the_cut import _observed, group_of_one  # noqa: F401 a fixture
from test_reader_evidence import _cli

_MESSAGE = ("cannot open /Users/alice-private/secret-project/shard.bin with api_key=planted-value-123 from "
            "https://alice:hunter-planted@example.com/data")
_PLANTED = ("alice-private", "planted-value", "hunter-planted", "secret-project")


class CountedError(ValueError):
    """An error whose message holds a private path, a credential and a URL with a user and password, and which counts
    every time its text is asked for."""

    asked = 0

    def __init__(self, *args, **kwargs):
        super().__init__(_MESSAGE)

    def __str__(self):
        CountedError.asked += 1
        return _MESSAGE

    def __repr__(self):
        CountedError.asked += 1
        return f"CountedError({_MESSAGE!r})"


class UnprintableError(ValueError):
    """An error whose text cannot be made: asking for it raises."""

    def __init__(self, *args, **kwargs):
        super().__init__(_MESSAGE)

    def __str__(self):
        raise RuntimeError("this error's text cannot be made")

    __repr__ = __str__


def _raising(error):
    def raising(*args, **kwargs):
        raise error()

    return raising


def _probe_records(sink):
    return [row["probe"] for row in sink.records if "probe" in row]


# ---- in a hook -------------------------------------------------------------------------------------------------


def _router_refusal(records, said):
    """The router's refusal as the record keeps it, up to its fix; the warning `pytest.warns` took holds no planted
    text either."""
    text = said if isinstance(said, str) else " ".join(str(getattr(w, "message", w)) for w in said)
    for planted in _PLANTED:
        assert planted not in text
    [why] = [r["moe_refused"]["router"] for r in records if "moe_refused" in r]
    return records, why.split(". To count it")[0]


def _router_indices(error, monkeypatch, request, tmp_path):
    from test_router_guard import _refused_by_indices

    records, said = _refused_by_indices(tmp_path, _raising(error))
    return _router_refusal(records, said)


def _router_counting(error, monkeypatch, request, tmp_path):
    from tensorquill import capture_routers
    from test_router_guard import _refused_by_indices

    monkeypatch.setattr(capture_routers, "_not_indices", _raising(error))
    records, said = _refused_by_indices(tmp_path, lambda out: out)
    return _router_refusal(records, said)


def _module_output(error, monkeypatch, request, tmp_path):
    from test_capture_tensors import Watched, _train

    class Raises(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func in (torch.Tensor.detach, torch.Tensor.numel) or getattr(func, "__name__", "") in (
                "__get__", "is_nested", "layout", "device", "is_complex", "is_floating_point", "dtype",
            ):
                return super().__torch_function__(func, types, args, kwargs or {})
            raise error()

    records, problems = _train(tmp_path, Watched(lambda out: out.detach().as_subclass(Raises)), capture="full")
    [why] = problems["blocks.1"]
    kept = [r["layers_not_read"]["blocks.1"] for r in records if "blocks.1" in r.get("layers_not_read", {})]
    assert kept == [why], kept
    return records, why


def _replica_block(error, monkeypatch, request, tmp_path):
    from tensorquill import probe

    sink = tq.MemorySink()
    _observed(request.getfixturevalue("group_of_one"), lambda: monkeypatch.setattr(probe, "fold64_sum",
                                                                                     _raising(error)), sink)
    kept = {why for row in sink.records if "replica_probe" in row for why in row["replica_probe"]["unread"].values()}
    assert len(kept) == 1, kept
    return sink.records, kept.pop()


def _replica_buffers(error, monkeypatch, request, tmp_path):
    """Asked of the function the probe's pass calls at its start, as no model of the real path reaches it alone."""
    from tensorquill import probe

    class Buffered(nn.Linear):
        def named_buffers(self, *args, **kwargs):
            raise error()

    state = probe.ProbeState()
    probe._note_buffers(state, Buffered(2, 1))
    assert state.compare_buffers == []
    return [], state.compare_buffers_unread


def _probe_head(error, monkeypatch, request, tmp_path):
    from tensorquill import probe
    from test_probe import Toy, _train

    torch.manual_seed(0)
    model = Toy()
    sink = tq.MemorySink()
    monkeypatch.setattr(probe, "_head_logit_sums", _raising(error))
    session = tq.init(model, sink=sink, every=1, probe=torch.randint(0, 32, (2, 12)), probe_every=2, probe_head="head",
                      heartbeat_seconds=None)
    _train(model, session, 4, torch.randint(0, 32, (2, 12)))
    session.close()
    kept = {probe["head"]["not_read"] for probe in _probe_records(sink)}
    assert len(kept) == 1, kept
    return sink.records, kept.pop()


def _attention_call(error, monkeypatch, request, tmp_path):
    from _attention_kernels import SdpaKernel
    from tensorquill import probe
    from test_attention_reader import PROBE, Toy

    monkeypatch.setattr(probe, "_attention_stats", _raising(error))
    sink = tq.MemorySink()
    with tq.init(Toy(SdpaKernel), run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None,
                 probe=PROBE, probe_every=2) as session:
        for _ in range(2):
            session.step()
    [probe_record] = _probe_records(sink)
    assert probe_record["attention"] == {}
    assert set(probe_record["attention_not_read"]) == {"blocks.0", "blocks.1"}
    kept = set(probe_record["attention_not_read"].values())
    assert len(kept) == 1, kept
    return sink.records, kept.pop()


def _observed_call(error, monkeypatch, request, tmp_path):
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from test_attention_reader import Toy
    from test_flash_attention_reader import _dense, _package

    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    q = torch.randn(2, 4, 3, 8)
    monkeypatch.setattr(FlashAttentionReader, "_arguments", _raising(error))
    sink = tq.MemorySink()
    with tq.init(Toy(), sink=sink, auto_step=False, probe=lambda model: mod.flash_attn_func(q, q, q), probe_every=1,
                 attention_readers=[FlashAttentionReader()], heartbeat_seconds=None) as session:
        session.step()
    [probe_record] = _probe_records(sink)
    return sink.records, probe_record["attention_not_read"]["attention"]


# ---- on the optimizer step's path -------------------------------------------------------------------------------


def _update_reader(how):
    def run(error, monkeypatch, request, tmp_path):
        from test_update_readers_contract import Plain, _run, _said

        if how == "raises":
            readers = {"reader": _raising(error)}
        elif how == "unreadable":
            class Values(dict):
                def items(self):
                    raise error()

            readers = {"reader": lambda optimizer: Values(a=1)}
        else:
            class Before:
                reads_before_step = True

                def before(self, optimizer):
                    raise error()

                def after(self, optimizer, before):
                    return {}

            readers = {"reader": Before()}
        records, _, _ = _run(lambda m: Plain(m.parameters()), steps=3,
                             readers=lambda opt: {opt: readers["reader"]})
        said = _said(records)
        assert list(said) == ["Plain"], said
        return records, said["Plain"]

    return run


def _update_state(error, monkeypatch, request, tmp_path):
    from test_update_readers_contract import _model, _said

    class State(defaultdict):
        def get(self, *args):
            raise error()

    model = _model()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    opt.state = State(dict, opt.state)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, updates=True, weights=False, layers=()):
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
    said = _said(sink.records)
    assert list(said) == ["Adam"], said
    return sink.records, said["Adam"]


def _gradient(where):
    def run(error, monkeypatch, request, tmp_path):
        if where == "layout":
            class Unreadable(torch.Tensor):
                @property
                def is_nested(self):
                    raise error()
        else:
            class Unreadable(torch.Tensor):
                @classmethod
                def __torch_function__(cls, func, types, args=(), kwargs=None):
                    if func is torch.linalg.vector_norm or getattr(func, "__name__", "") == "_foreach_norm":
                        raise error()
                    return super().__torch_function__(func, types, args, kwargs or {})

        model = nn.Linear(2, 1, bias=False)
        sink = tq.MemorySink()
        with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False,
                     heartbeat_seconds=None) as session:
            model.weight.grad = torch.ones(1, 2).as_subclass(Unreadable)
            session.record_grads()
            session.step()
        return sink.records, sink.records[0]["grads_not_read"]["weight"]

    return run


def _gradient_reader(where):
    def run(error, monkeypatch, request, tmp_path):
        class Raising:
            name = "planted"

            def __init__(self, model):
                pass

            def begin_read(self, parameters, *, shard_view):
                if where == "begin":
                    raise error()

            def read(self, parameter):
                raise error()

        model = nn.Linear(2, 1, bias=False)
        sink = tq.MemorySink()
        with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None,
                     gradient_readers=[Raising]) as session:
            session.record_grads()
            session.step()
        return sink.records, sink.records[0]["grads_not_read"]["weight"]

    return run


def _megatron(error, monkeypatch, request, tmp_path):
    from tensorquill.readers.megatron import MegatronGradientReader

    class Offloaded(nn.Parameter):
        @property
        def main_grad(self):
            raise error()

    model = nn.Linear(2, 1, bias=False)
    model.weight = Offloaded(model.weight.detach())
    sink = tq.MemorySink()
    with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None,
                 gradient_readers=[MegatronGradientReader]) as session:
        session.record_grads()
        session.step()
    return sink.records, sink.records[0]["grads_not_read"]["weight"]


def _failed_probe(error, monkeypatch, request, tmp_path):
    model = nn.Linear(2, 1)
    sink = tq.MemorySink()
    with tq.init(model, run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None,
                 probe=_raising(error), probe_every=1) as session:
        session.step()
    [probe_record] = _probe_records(sink)
    assert list(probe_record) == ["error"], probe_record
    return sink.records, probe_record["error"]


def _attention_reader(how):
    def run(error, monkeypatch, request, tmp_path):
        from _attention_kernels import KernelReader
        from test_attention_reader import PROBE, Toy

        class Raising(KernelReader):
            name = "planted"

            def modules(self, model):
                if how == "lists":
                    raise error()
                return super().modules(model)

            def switch(self, module, unread):
                if how == "switches":
                    raise error()
                put_back = super().switch(module, unread)
                if how == "restores":
                    return _raising(error)
                if how == "reason":
                    class Unsayable:
                        def __str__(self):
                            raise error()

                    unread(Unsayable())
                return put_back

            if how == "notes":
                @property
                def note(self):
                    raise error()

        sink = tq.MemorySink()
        with tq.init(Toy(), run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None, probe=PROBE,
                     probe_every=2, attention_readers=[Raising()]) as session:
            for _ in range(2):
                session.step()
        [probe_record] = _probe_records(sink)
        key = {"lists": "attention_reader_failed", "switches": "attention_not_read", "notes": "attention_note_failed",
               "restores": "attention_restore_failed", "reason": "attention_not_read"}[how]
        kept = set(probe_record[key].values())
        assert len(kept) == 1, probe_record
        return sink.records, kept.pop()

    return run


def _frozen_check(error, monkeypatch, request, tmp_path):
    from tensorquill import capture_frozen

    monkeypatch.setattr(capture_frozen.FrozenWatch, "_check", _raising(error))
    model = nn.Linear(2, 1)
    model.bias.requires_grad_(False)
    sink = tq.MemorySink()
    with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None,
                 frozen_check=True) as session:
        session.step()
    [kept] = [row["frozen_weights"]["unavailable"] for row in sink.records if "frozen_weights" in row]
    return sink.records, kept


_DET = "torch.are_deterministic_algorithms_enabled()"


def _observation(module, name, read):
    def run(error, monkeypatch, request, tmp_path):
        import importlib

        sink = tq.MemorySink()
        _observed(request.getfixturevalue("group_of_one"),
                  lambda: monkeypatch.setattr(importlib.import_module(module), name, _raising(error)), sink)
        monkeypatch.undo()
        kept = [read(row) for row in sink.records if "replica" in row or "replica_probe" in row or "probe" in row]
        kept = [value for value in kept if value is not None]
        assert kept and all(value == kept[0] for value in kept), kept
        return sink.records, kept[0]

    return run


def _failed_probe_compared(error, monkeypatch, request, tmp_path):
    from tensorquill import capture

    sink = tq.MemorySink()
    _observed(request.getfixturevalue("group_of_one"),
              lambda: monkeypatch.setattr(capture.Session, "_run_probe", _raising(error)), sink)
    monkeypatch.undo()
    kept = {(row["probe"]["error"], row["replica_probe"]["error"]) for row in sink.records if "replica_probe" in row}
    assert len(kept) == 1, kept
    [(own, copy)] = kept
    assert own == copy, kept
    return sink.records, copy


def _fsdp2(where):
    def run(error, monkeypatch, request, tmp_path):
        from tensorquill import probe

        model = nn.Sequential(nn.Linear(2, 2))
        if where == "units":
            monkeypatch.setattr(probe, "fsdp_units", _raising(error))
        elif where == "unshard":
            model[0].unshard = _raising(error)
            monkeypatch.setattr(probe, "fsdp_units", lambda model: [model[0]])
        else:
            monkeypatch.setattr(probe, "fsdp_units", lambda model: [])
            monkeypatch.setattr(probe, "_hold", _raising(error))
        with probe._units_held_gathered(model) as why:
            return [], why

    return run


def _gather(error, monkeypatch, request, tmp_path):
    from tensorquill import distributed

    group = request.getfixturevalue("group_of_one")
    monkeypatch.setattr(type(group), "_get_backend", _raising(error))
    why = distributed._gather_problem(group, torch.device("cpu"))
    monkeypatch.undo()
    return [], why


_SITES = {
    "hook-router-indices": (_router_indices, lambda kind: f"its indices= function raised {kind}"),
    "hook-router-counting": (_router_counting, lambda kind: f"counting its output raised {kind}"),
    "hook-module-output": (_module_output, lambda kind: f"reading its output raised {kind}"),
    "hook-replica-probe-block": (_replica_block, lambda kind: f"reading it raised {kind}"),
    "probe-buffers": (_replica_buffers, lambda kind: f"reading a buffer raised {kind}"),
    "hook-probe-head": (_probe_head, lambda kind: kind),
    "hook-attention-call": (_attention_call, lambda kind: f"SDPA: {kind}"),
    "hook-observed-call": (_observed_call, lambda kind: f"flash_attn flash_attn_func: {kind}"),
    "step-update-reader-raises": (_update_reader("raises"), lambda kind: f"its update reader raised {kind}"),
    "step-update-reader-before": (_update_reader("before"), lambda kind: f"its update reader raised {kind}"),
    "step-update-reader-unreadable": (_update_reader("unreadable"),
                                      lambda kind: f"what its update reader gave could not be read ({kind})"),
    "step-update-state": (_update_state, lambda kind: f"reading its state failed ({kind})"),
    "step-gradient-layout": (_gradient("layout"), lambda kind: f"reading it raised {kind}"),
    "step-gradient-norm": (_gradient("norm"), lambda kind: f"reading it raised {kind}"),
    "step-gradient-reader-read": (_gradient_reader("read"), lambda kind: f"gradient reader planted: {kind}"),
    "step-gradient-reader-begin": (_gradient_reader("begin"), lambda kind: f"gradient reader planted: {kind}"),
    "step-megatron-main-grad": (_megatron, lambda kind: f"reading its main_grad raised {kind}"),
    "step-failed-probe": (_failed_probe, lambda kind: kind),
    "step-failed-probe-replica-copy": (_failed_probe_compared, lambda kind: kind),
    "step-attention-reader-lists": (_attention_reader("lists"), lambda kind: f"its modules() raised {kind}"),
    "step-attention-reader-switches": (_attention_reader("switches"),
                                       lambda kind: f"attention reader planted: switching it raised {kind}"),
    "step-attention-reader-restores": (_attention_reader("restores"), lambda kind: f"attention reader planted: {kind}"),
    "step-attention-reader-notes": (_attention_reader("notes"), lambda kind: f"its note raised {kind}"),
    "step-attention-reader-reason": (_attention_reader("reason"), lambda kind: (
        f"attention reader planted: it was not read, and its reader's reason could not be read as text: {kind}")),
    "step-frozen-check": (_frozen_check, lambda kind: f"the check raised {kind}"),
    "step-observation-fingerprint": (_observation("tensorquill.distributed", "_rows",
                                                  lambda row: row.get("replica", {}).get("unread", {}).get("0.weight")),
                                     lambda kind: f"reading it raised {kind}"),
    "step-observation-signature": (_observation("tensorquill.distributed", "fold64_sum",
                                                lambda row: row.get("replica", {}).get("unread", {}).get("0.weight")),
                                   lambda kind: f"reading it raised {kind}"),
    "step-observation-setting": (_observation("tensorquill.manifest", "_setting_value",
                                              lambda row: row.get("replica", {}).get("settings", {}).get(_DET)),
                                 lambda kind: {"not_read": f"reading it raised {kind}"}),
    "step-observation-settings": (_observation("tensorquill.manifest", "_read_numerical_settings",
                                               lambda row: row.get("replica", {}).get("settings")),
                                  lambda kind: {"not_read": {"not_read": f"reading them raised {kind}"}}),
    "step-observation-device-name": (_observation("platform", "machine",
                                                  lambda row: row.get("replica", {}).get("settings", {}).get(
                                                      "device_name")),
                                     lambda kind: {"not_read": f"reading it raised {kind}"}),
    "step-probe-input": (_observation("tensorquill.probe", "_tensor_signature",
                                      lambda row: row.get("replica_probe", {}).get("input")),
                         lambda kind: {"not_read": f"reading it raised {kind}"}),
    "step-replica-probe": (_observation("tensorquill.probe", "_replica_probe_result",
                                        lambda row: row.get("probe", {}).get("replica_probe_error")),
                           lambda kind: kind),
    "step-fsdp2-units": (_fsdp2("units"), lambda kind: f"gathering the FSDP2 unit (the model's units) raised {kind}"),
    "step-fsdp2-unshard": (_fsdp2("unshard"), lambda kind: f"gathering the FSDP2 unit 0 raised {kind}"),
    "step-fsdp2-hold": (_fsdp2("hold"), lambda kind: f"holding the gathered FSDP2 units raised {kind}"),
    "step-replica-spread-gather": (_gather, lambda kind: (
        f"the replica group (backend 'gloo') has no backend for cpu tensors, where the session builds the check's "
        f"table ({kind}); under NCCL that is a session whose parameters are not on CUDA")),
}


@pytest.mark.parametrize("error", [CountedError, UnprintableError], ids=["counted", "unprintable"])
@pytest.mark.parametrize("site", sorted(_SITES))
def test_an_error_raised_in_a_hook_or_on_the_steps_path_is_kept_by_its_type_alone(request, monkeypatch, tmp_path,
                                                                                    site, error):
    run, said = _SITES[site]
    CountedError.asked = 0
    with contextlib.ExitStack() as stack:
        shown = stack.enter_context(warnings.catch_warnings(record=True))
        warnings.simplefilter("always")
        records, kept = run(error, monkeypatch, request, tmp_path)
    assert kept == said(error.__name__)
    assert CountedError.asked == 0
    blobs = [json.dumps(records), " ".join(str(w.message) for w in shown)]
    if records:
        path = write(tmp_path / "said.rank0.jsonl", records)
        printed, cli = _cli(path)
        blobs += [json.dumps(tq.build_evidence(records)), json.dumps(cli), printed]
    for blob in blobs:
        for planted in _PLANTED:
            assert planted not in blob, (planted, blob[:2000])


def test_the_probes_warning_of_its_failure_names_the_type_alone():
    CountedError.asked = 0
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        _failed_probe(CountedError, None, None, None)
    said = [str(w.message) for w in shown if "probe failed" in str(w.message)]
    assert said == ["TensorQuill probe failed and was skipped: CountedError"], said
    assert CountedError.asked == 0


def test_an_observers_name_is_cleaned_once_where_it_is_registered(monkeypatch):
    """A script's subclass of a shipped observer can rename it. Its name passes the cleaner once, when the readers are
    registered at `init`, and never during a hooked call or the probe's pass; the record holds the cleaned name."""
    from tensorquill import probe as probe_module
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from test_attention_reader import Toy
    from test_flash_attention_reader import _dense, _package

    name = "flash /Users/alice-private/reader"
    handed: list[tuple[str, str]] = []
    real = probe_module.sanitize_text
    phase = SimpleNamespace(now="init")

    def counted(text):
        handed.append((phase.now, text))
        return real(text)

    monkeypatch.setattr(probe_module, "sanitize_text", counted)
    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    q = torch.randn(2, 4, 3, 8)
    CountedError.asked = 0
    monkeypatch.setattr(probe_module, "_materialize", _raising(CountedError))
    renamed = type("Renamed", (FlashAttentionReader,), {"name": name})
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tq.init(Toy(), sink=sink, auto_step=False, probe=lambda model: mod.flash_attn_func(q, q, q), probe_every=1,
                     attention_readers=[renamed()], heartbeat_seconds=None) as session:
            phase.now = "training"
            for _ in range(2):
                session.step()
    assert [now for now, text in handed if text == name] == ["init"], handed
    assert len(_probe_records(sink)) == 2
    assert CountedError.asked == 0
    for row in _probe_records(sink):
        assert row["attention"] == {}
        assert row["attention_not_read"] == {"attention": "<redacted:private_path> flash_attn_func: CountedError"}
    assert not any(planted in json.dumps(sink.records) for planted in _PLANTED)


@pytest.mark.parametrize("how", ["raises", "unreadable"])
def test_the_optimizers_class_name_keys_its_update_reason_as_before(how):
    """The key of `update_not_read` is the optimizer's class name, as it was, also a name the cleaner would change."""
    from test_update_readers_contract import Plain, _model, _said

    named = type("Plain_/Users/someone/v2", (Plain,), {})
    model = _model()
    opt = named(model.parameters())
    reader = _raising(CountedError) if how == "raises" else (lambda optimizer: 5)
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tq.init(model, sink=sink, updates=True, weights=False, layers=(), update_readers={opt: reader}):
            for _ in range(2):
                opt.zero_grad()
                model(torch.randn(8, 4)).pow(2).mean().backward()
                opt.step()
    assert list(_said(sink.records)) == ["Plain_/Users/someone/v2"]


def _raises_text(text):
    def raising(*args, **kwargs):
        raise ValueError(text)

    return raising


_Q = torch.randn(2, 4, 3, 8)
_PACKED = _Q.flatten(0, 1)
_OFFSETS = torch.tensor([0, 4, 8], dtype=torch.int32)


def _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.,
            softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0., alibi_slopes=None,
            deterministic=False, return_attn_probs=False, block_table=None):
    return q


def _observer_probe(monkeypatch, name, how):
    """The probe record of one probe with a binding attention observer (a subclass of the shipped FlashAttention
    reader, renamed by the script) that sees no call, refuses its call, or reads a call whose numbers the writer then
    cannot read."""
    from tensorquill import probe as probe_module
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from test_attention_reader import Toy
    from test_flash_attention_reader import _dense, _package

    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    mod.flash_attn_varlen_func = _varlen
    calls = {
        "none": lambda: None,
        "refused": lambda: mod.flash_attn_varlen_func(_PACKED, _PACKED, _PACKED, _OFFSETS, _OFFSETS, 4, 4,
                                                       block_table=_OFFSETS),
        "unread": lambda: mod.flash_attn_func(_Q, _Q, _Q),
    }[how]
    if how == "unread":
        monkeypatch.setattr(probe_module, "_materialize", _raises_text("the numbers are gone"))
    renamed = type("Renamed", (FlashAttentionReader,), {"name": name})
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tq.init(Toy(), sink=sink, auto_step=False, probe=lambda model: calls(), probe_every=1,
                     attention_readers=[renamed()], heartbeat_seconds=None) as session:
            session.step()
    [probe_record] = _probe_records(sink)
    assert probe_record["attention"] == {}
    return sink, probe_record["attention_not_read"]


_OBSERVER_SAID = {
    "none": lambda name: {name: f"{name}: no call seen through a supported function"},
    "refused": lambda name: {"attention.packed": f"{name} flash_attn_varlen_func: ValueError: unsupported block_table"},
    "unread": lambda name: {"attention": f"{name} flash_attn_func: ValueError"},
}


@pytest.mark.parametrize("how", sorted(_OBSERVER_SAID))
@pytest.mark.parametrize("planted", ["path", "credential", "plain"])
def test_a_renamed_attention_observers_name_is_cleaned_where_it_is_registered(monkeypatch, planted, how):
    """A shipped observer's name is clean; a script's subclass can rename it. The name is cleaned once where the
    observer is registered, and each label of `attention_not_read` uses that name; an ordinary name reads as it did.
    The call it refused in the probe's forward is said by the observer's own sentence; the numbers the writer could
    not read keep only the error type."""
    name, shown = {"path": ("flash /Users/alice-private/reader", "<redacted:private_path>"),
                   "credential": ("flash api_key=planted-value-123", "<redacted:credential>"),
                   "plain": ("flash_renamed", "flash_renamed")}[planted]
    sink, said = _observer_probe(monkeypatch, name, how)
    assert said == _OBSERVER_SAID[how](shown)
    for blob in (json.dumps(sink.records), json.dumps(tq.build_evidence(sink.records))):
        assert not any(text in blob for text in (*_PLANTED, "the numbers are gone")), blob


@pytest.mark.parametrize("where", ["unread-fingerprint", "unread-signature"])
def test_two_error_types_with_one_text_each_keep_their_own_type_in_one_table(request, monkeypatch, where):
    """Each parameter whose read raises keeps its own error's type, also where two types carry one text."""
    import importlib
    import itertools

    calls = itertools.count()

    def raising(*args, **kwargs):
        raise (ValueError if next(calls) % 2 else TypeError)("one text for two types")

    plant = {"unread-fingerprint": "_rows", "unread-signature": "fold64_sum"}[where]
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _observed(request.getfixturevalue("group_of_one"), lambda: monkeypatch.setattr(importlib.import_module("tensorquill.distributed"), plant,
                                                            raising), sink)
    tables = [row["replica"]["unread"] for row in sink.records if "replica" in row]
    assert tables and all(set(unread.values()) == {f"reading it raised {kind}" for kind in ("ValueError", "TypeError")}
                          for unread in tables), tables


# ---- a shipped reader's own refusal keeps its own fixed sentence -----------------------------------------------------

_FLASH_REFUSALS = {
    "varlen": (lambda mod: mod.flash_attn_varlen_func(_PACKED, _PACKED, _PACKED, _OFFSETS, _OFFSETS, 3, 4),
               "flash_attn_varlen_func", "invalid document boundaries"),
    "kvcache": (lambda mod: mod.flash_attn_with_kvcache(_Q), "flash_attn_with_kvcache", "cached keys are unavailable"),
    "signature": (lambda mod: mod.flash_attn_func(_Q, _Q, _Q), "flash_attn_func", "unsupported signature"),
    "dropout": (lambda mod: mod.flash_attn_func(_Q, _Q, _Q, dropout_p=.2), "flash_attn_func", "unsupported dropout_p"),
    "alibi": (lambda mod: mod.flash_attn_func(_Q, _Q, _Q, alibi_slopes=_Q), "flash_attn_func",
              "unsupported alibi_slopes"),
    "window": (lambda mod: mod.flash_attn_func(_Q, _Q, _Q, window_size=(-2, 0)), "flash_attn_func",
               "unsupported window_size"),
    "scale": (lambda mod: mod.flash_attn_func(_Q, _Q, _Q, softmax_scale=torch.tensor(3.)), "flash_attn_func",
              "invalid scale"),
    "layout": (lambda mod: mod.flash_attn_func(_Q, _Q[..., :4], _Q), "flash_attn_func", "unsupported layout"),
    "incompatible": (lambda mod: mod.flash_attn_func(_Q[0], _Q, _Q), "flash_attn_func",
                     "incompatible query, key or value"),
    "heads": (lambda mod: mod.flash_attn_func(_Q[:, :, :2], _Q, _Q), "flash_attn_func", "incompatible heads"),
    "causal": (lambda mod: mod.flash_attn_func(_Q, _Q, _Q, causal=1), "flash_attn_func", "invalid causal flag"),
}


@pytest.fixture
def refusal_text_asked(monkeypatch):
    """How often the text of TensorQuill's own refusal class is asked for (its `__str__` and `__repr__`)."""
    from tensorquill import readers

    asked = []
    for name in ("__str__", "__repr__"):
        own = getattr(readers._Refused, name)

        def counted(self, own=own):
            asked.append(1)
            return own(self)

        monkeypatch.setattr(readers._Refused, name, counted)
    return asked


@pytest.mark.parametrize("refusal", sorted(_FLASH_REFUSALS))
def test_each_refusal_of_the_flashattention_observer_keeps_its_own_sentence(monkeypatch, refusal_text_asked, refusal):
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from test_flash_attention_reader import _dense, _package, _probe

    call, name, sentence = _FLASH_REFUSALS[refusal]
    mod = _package(monkeypatch)
    mod.flash_attn_func = (lambda *args: _Q) if refusal == "signature" else _dense
    mod.flash_attn_varlen_func = _varlen
    mod.flash_attn_with_kvcache = lambda *a: a[0]
    result = _probe(lambda: call(mod), [FlashAttentionReader()])
    label = "attention.packed" if refusal == "varlen" else "attention"
    assert result["attention"] == {}
    assert result["attention_not_read"] == {label: f"flash_attn {name}: ValueError: {sentence}"}
    assert refusal_text_asked == []


def _huggingface_refusal(how):
    """Hugging Face's reader on a model whose config asks for FlashAttention 2: one whose setting cannot be set, or one
    with a sub-config whose setting is not text."""
    from tensorquill.readers.huggingface import HuggingFaceAttentionReader
    from test_attention_reader import PROBE, Toy

    class Stuck:
        sub_configs = {}

        @property
        def _attn_implementation(self):
            return "flash_attention_2"

        @_attn_implementation.setter
        def _attn_implementation(self, value):
            pass

    model = Toy()
    if how == "set":
        model.config = Stuck()
    else:
        model.config = SimpleNamespace(_attn_implementation="flash_attention_2", sub_configs={"text_config": None},
                                       text_config=SimpleNamespace(_attn_implementation=5))
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tq.init(model, sink=sink, every=1, auto_step=False, heartbeat_seconds=None, probe=PROBE, probe_every=2,
                     attention_readers=[HuggingFaceAttentionReader()]) as session:
            for _ in range(2):
                session.step()
    [probe_record] = _probe_records(sink)
    return probe_record["attention_not_read"]["model"]


@pytest.mark.parametrize("how, said", [
    ("set", "attention reader huggingface: switching it raised RuntimeError: could not set the attention implementation"),
    ("setting", "attention reader huggingface: switching it raised ValueError: unsupported attention implementation "
                "setting"),
], ids=["set", "setting"])
def test_hugging_faces_own_refusals_keep_their_own_sentence(refusal_text_asked, how, said):
    assert _huggingface_refusal(how) == said
    assert refusal_text_asked == []


# OLMo-core's refusals, raised by a stand-in reader here (OLMo-core is not needed): its switch's and a restore's.
_OLMO_SENTENCE = "its backend runs context parallelism, which the probe's PyTorch backend does not"


@pytest.mark.parametrize("how, said", [
    ("switches", f"attention reader planted: switching it raised RuntimeError: {_OLMO_SENTENCE}"),
    ("restores", f"attention reader planted: RuntimeError: {_OLMO_SENTENCE}"),
], ids=["switch", "restore"])
def test_a_shipped_readers_refusal_raised_at_a_switch_or_a_restore_keeps_its_own_sentence(
        monkeypatch, request, tmp_path, refusal_text_asked, how, said):
    from tensorquill.readers import _Refused

    _, kept = _attention_reader(how)(lambda: _Refused(RuntimeError, _OLMO_SENTENCE), monkeypatch, request, tmp_path)
    assert kept == said
    assert refusal_text_asked == []


class _Refused(ValueError):
    """A script's own error class with the very name of TensorQuill's refusal class, a `said` of its own, a planted
    message and a counted text: it is not taken for TensorQuill's."""

    said = f"ValueError: {_MESSAGE}"

    def __init__(self, *args, **kwargs):
        super().__init__(_MESSAGE)

    def __str__(self):
        CountedError.asked += 1
        return _MESSAGE

    __repr__ = __str__


@pytest.mark.parametrize("site", ["hook-observed-call", "step-attention-reader-switches",
                                  "step-attention-reader-restores"])
def test_a_scripts_class_named_as_tensorquills_refusal_is_kept_by_its_type_alone(request, monkeypatch, tmp_path, site):
    run, said = _SITES[site]
    CountedError.asked = 0
    records, kept = run(_Refused, monkeypatch, request, tmp_path)
    assert kept == said("_Refused")
    assert CountedError.asked == 0
    assert not any(planted in json.dumps(records) for planted in _PLANTED)


@pytest.mark.parametrize("name", ["run\n  a", "b" * 230], ids=["newline", "long"])
def test_a_meta_buffers_sentence_is_folded_and_cut_as_before(name):
    from tensorquill import probe
    from test_error_texts_cleaned_before_the_cut import _base_short_error

    model = nn.Linear(2, 1)
    model.register_buffer(name, torch.empty(3, device="meta"))
    state = probe.ProbeState()
    probe._note_buffers(state, model)
    assert state.compare_buffers == []
    assert state.compare_buffers_unread == (
        f"reading a buffer raised {_base_short_error(ValueError(f'{name!r} is a meta tensor'))}")


def _sub(asked):
    from tensorquill import readers

    class Sub(readers._Refused):
        @property
        def said(self):
            asked.append(1)
            return "ValueError: api_key=planted-value-123 /Users/carol-hidden/x"

        @said.setter
        def said(self, value):
            pass

    return Sub


def test_a_subclass_of_the_refusal_class_is_kept_by_its_type_alone():
    from tensorquill import readers

    asked = []
    assert readers._refusal_or_type(_sub(asked)(ValueError, "x")) == "Sub"
    assert asked == []


def test_a_subclass_of_the_refusal_class_at_the_observed_call(request, monkeypatch, tmp_path):
    asked = []
    sub = _sub(asked)
    run, said = _SITES["hook-observed-call"]
    records, kept = run(lambda: sub(ValueError, "x"), monkeypatch, request, tmp_path)
    assert kept == said("Sub")
    assert asked == []
    assert "planted-value" not in str(records)
