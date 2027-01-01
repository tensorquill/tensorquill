"""Per-call evidence captured before an attempted update."""

import functools
import json
import math
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn

import tensorquill as tq
from tensorquill.flight import record_to_row, row_to_record
from tensorquill.sink import JsonlSink, MemorySink


def _session(model, sink, **options):
    return tq.init(model, sink=sink, clip_details=True, auto_step=False, grads=False, weights=False,
                   quiet=True, **options)


def test_groups_with_the_same_total_clip_opposite_gradients():
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink) as session:
        for norms in ((0.5, 2.0), (2.0, 0.5)):
            for group, (p, norm) in enumerate(zip(model.parameters(), norms)):
                p.grad = torch.full_like(p, norm)
                returned = torch.nn.utils.clip_grad_norm_(iter([p]), max_norm=1)
                assert returned == norm
                assert p.grad.item() == pytest.approx(min(norm, norm / (norm + 1e-6)))
                session.record_clip_call(returned, optimizer=0, group=group, unscale="after")
                returned.fill_(99)
            session.step(skipped=True)
    for record, norms in zip(sink.records, ([0.5, 2], [2, 0.5]), strict=True):
        assert record["clip_grad_norm"] == pytest.approx(math.hypot(*norms))
        assert record["clip_calls"] == 2 and record["step_skipped"] is True
        data = record["clipping"]
        assert data["version"] == 1 and data["omitted"] == 0
        assert [(c["ordinal"], c["parameters"], c["optimizer"], c["group"], c["norm"])
                for c in data["calls"]] == [(1, [0], 0, 0, norms[0]), (2, [1], 0, 1, norms[1])]
        for c in data["calls"]:
            version = torch.__version__.split("+")[0]
            assert c["source"] == "torch"
            if all(part.isdecimal() for part in version.split(".")):
                assert c["source_version"] == version
            else:
                assert "source_version" not in c
            assert c["algorithm"] == "norm" and c["outcome"] == "completed"
            assert c["limit"] == 1 and c["norm_type"] == 2 and c["dtype"] == "float32"
            assert c["scope"] == "rank" and c["unscale"] == "after"
            assert "changed" not in c and "coefficient" not in c


def test_no_gradients_zero_and_nonfinite_are_distinct_on_disk(tmp_path):
    model = nn.Linear(1, 1)
    p = model.weight
    path = tmp_path / "r.rank0.jsonl"
    with _session(model, JsonlSink(path), run_id="r") as session:
        torch.nn.utils.clip_grad_norm_(p, 1)
        p.grad = torch.zeros_like(p)
        torch.nn.utils.clip_grad_norm_(p, 1)
        p.grad.fill_(math.inf)
        with pytest.raises(RuntimeError, match="non-finite"):
            torch.nn.utils.clip_grad_norm_(p, 1, error_if_nonfinite=True)
        assert p.grad.item() == math.inf
        assert torch.nn.utils.clip_grad_norm_(p, 1, norm_type="inf") == math.inf
        session.step()
        session.log({"x": 1}, step=42)
    row, scalar = map(json.loads, path.read_text().splitlines())
    assert "clipping" not in scalar
    assert row["clip_calls"] == 2 and row["clip_grad_norm"] == 0
    first, zero, failed, infinite = row["clipping"]["calls"]
    assert first["gradients"] == "none" and zero["gradients"] == "present"
    assert first["norm"] == zero["norm"] == 0
    assert failed["outcome"] == "failed" and "norm" not in failed
    assert infinite["outcome"] == "completed" and infinite["norm"] == infinite["norm_type"] == "inf"
    assert all("coefficient" not in call and "optimizer" not in call for call in (first, zero, failed, infinite))
    assert row_to_record(record_to_row(row))["clipping"] == row["clipping"]


def test_manual_norm_and_explicit_evidence_stay_separate(monkeypatch):
    model = nn.Linear(1, 1)
    sink = MemorySink()
    original = torch.nn.utils.clip_grad_norm_
    norm = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    observed = torch.tensor(0.5)
    changed = torch.tensor(False)
    owner = threading.get_ident()
    reads = []
    with _session(model, sink, clip_norm=False, every=1, layers=()) as session:
        assert torch.nn.utils.clip_grad_norm_ is original
        with monkeypatch.context() as patch:
            def watch(method):
                def checked(value, *args, **kwargs):
                    reads.append(threading.get_ident())
                    return method(value, *args, **kwargs)
                return checked

            for name in ("item", "cpu", "tolist", "__float__", "__bool__"):
                patch.setattr(torch.Tensor, name, watch(getattr(torch.Tensor, name)))
            session.record_grad_norm(norm[1], whole=True)
            session.record_clip_call(norm[0], limit=1, algorithm="norm", norm_type=2, coefficient=observed,
                                     gradients="present", scope="rank", changed=changed, comparison="sample")
            observed.zero_()
            changed.fill_(True)
            norm.detach().zero_()
            session.step()
            session.flush()
            session.step()
            session.close()
    assert reads and owner not in reads
    record, next_record = sink.records
    assert record["clip_grad_norm"] == 3 and record["clip_grad_norm_whole"] and "clip_calls" not in record
    manual, explicit = record["clipping"]["calls"]
    assert manual["source"] == "manual" and manual["outcome"] == "norm_only"
    assert manual["norm"] == 3 and manual["scope"] == "whole" and "coefficient" not in manual
    assert explicit["source"] == "explicit" and explicit["norm"] == 2 and explicit["dtype"] == "float64"
    assert explicit["coefficient"] == 0.5 and explicit["changed"] is False and explicit["comparison"] == "sample"
    assert next_record["clipping"] == {"version": 1, "calls": [], "omitted": 0}


def test_explicit_call_retains_neither_a_return_nor_untrusted_labels():
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink) as session:
        returned = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        session.record_clip_call(returned.clone(), algorithm="value", coefficient=0.5, group=3)
        ref = weakref.ref(returned)
        del returned
        assert ref() is None
        session.record_clip_call(torch.empty((), device="meta"), group="private", unscale=["private"],
                                 optimizer=True, norm_type=torch.tensor(2), limit=object(), changed=True)
        session.record_clip_call(5, outcome="failed", coefficient=0.5, scope="private")
        session.step()
    automatic, value, refused, failed = sink.records[0]["clipping"]["calls"]
    assert "group" not in automatic and value["group"] == 3
    assert "coefficient" not in value and "coefficient" not in failed
    assert not {"norm", "changed", "group", "optimizer", "limit", "unscale"} & refused.keys()
    assert "private" not in json.dumps(sink.records)


def test_clip_detail_bound_resets_per_update_and_excludes_not_a_step():
    model = nn.Linear(1, 1)
    sink = MemorySink()
    counts = (31, 32, 33, 35)
    with _session(model, sink, every=2) as session:
        for count in counts:
            with session.not_a_step():
                session.record_grad_norm(99)
            for i in range(count):
                session.record_grad_norm(i)
            session.step()
    for record, count in zip(sink.records, counts, strict=True):
        assert record["clip_calls"] == count
        data = record["clipping"]
        assert [c["norm"] for c in data["calls"]] == list(range(min(32, count)))
        assert data["omitted"] == max(0, count - 32)


def test_a_full_clip_buffer_counts_omissions_instead_of_waiting():
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink, every=100) as session:
        for _ in range(65):
            for _ in range(32):
                session.record_clip_call(1)
            session.step()
    rows = [r["clipping"] for r in sink.records]
    assert sum(len(r["calls"]) for r in rows) == 2048
    assert rows[-1] == {"version": 1, "calls": [], "omitted": 32, "incomplete": "buffer"}


@pytest.mark.parametrize("raised", [False, True])
def test_an_inflight_call_cannot_reach_the_next_attempt(monkeypatch, raised):
    model = nn.Linear(1, 1)
    a, b = MemorySink(), MemorySink()
    entered, release = threading.Event(), threading.Event()
    result = RuntimeError("private") if raised else torch.tensor(3.0)
    invocations = []

    def clip(params, limit):
        invocations.append((list(params), limit))
        entered.set()
        assert release.wait(10)
        if raised:
            raise result
        return result

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    with ThreadPoolExecutor(1) as worker:
        with _session(model, a) as first:
            future = worker.submit(torch.nn.utils.clip_grad_norm_, model.parameters(), 1)
            assert entered.wait(5)
            first.step()
        with _session(model, b) as second:
            release.set()
            if raised:
                with pytest.raises(RuntimeError) as exc:
                    future.result(5)
                assert exc.value is result
            else:
                assert future.result(5) is result
            second.step()
    assert invocations == [(list(model.parameters()), 1)]
    (attempted,) = a.records[0]["clipping"]["calls"]
    assert attempted["outcome"] == "attempted" and attempted["source"] == "custom"
    assert "norm" not in attempted and "source_version" not in attempted
    assert "clip_grad_norm" not in b.records[0] and b.records[0]["clipping"]["calls"] == []


def test_details_are_opt_in_and_disabled_capture_remains_inert(toy_moe):
    sink = MemorySink()
    original = torch.nn.utils.clip_grad_norm_
    with tq.init(toy_moe, enabled=False, clip_details=True) as off:
        assert torch.nn.utils.clip_grad_norm_ is original
        off.record_clip_call(object())
    with tq.init(toy_moe, sink=sink, routers={"router": 4}, auto_step=False) as ordinary:
        assert "clip_details" not in ordinary.manifest["capture"]
        ordinary.record_clip_call(1)
        ordinary.step()
    with _session(toy_moe, sink, routers={"router": 4}) as session:
        assert session.manifest["capture"]["clip_details"] is True
        toy_moe(torch.randn(16, 8)).sum().backward()
        params = list(toy_moe.parameters())
        marker = session.before_clip(params)
        marker.record(torch.nn.utils.clip_grad_norm_(params, 1))
        session.step()
    ordinary_row, router_row = sink.records
    assert "clipping" not in ordinary_row
    assert router_row["grad_norm"] is None and len(router_row["clipping"]["calls"]) == 1


def test_compiled_clip_with_details_keeps_the_aggregate_without_claiming_complete_calls():
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    model = nn.Linear(1, 1)
    sink = MemorySink()

    @torch.compile(backend="eager")
    def clip():
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)

    with _session(model, sink) as session:
        counters.clear()
        graphs = []
        for _ in range(3):
            model.weight.grad = torch.full_like(model.weight, 2)
            clip()
            session.step()
            graphs.append(counters["stats"]["unique_graphs"])
    assert graphs == [graphs[0]] * 3
    torch._dynamo.reset()
    for record in sink.records:
        assert record["clip_grad_norm"] == 2
        assert record["clipping"]["calls"] == [] and record["clipping"]["incomplete"] == "compiled"


def test_clip_snapshots_never_keep_the_input_buffer_or_graph():
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink) as session:
        source = torch.ones(65536, requires_grad=True)
        view = (source * 2)[1]
        reference = weakref.ref(view)
        session.record_clip_call(view)
        del view
        assert reference() is None
        snapshot = session._clip_details.calls[0].facts["norm"].tensor
        assert snapshot.grad_fn is None and not snapshot.requires_grad
        assert snapshot.untyped_storage().nbytes() == snapshot.element_size()
        session.step()
    assert sink.records[0]["clipping"]["calls"][0]["norm"] == 2


def test_capture_failure_never_swallows_the_original_clip_or_its_error(monkeypatch):
    from tensorquill.capture_clipping import ClipDetails

    def broken(*args, **kwargs):
        raise RuntimeError("private")

    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink) as session:
        model.weight.grad = torch.full_like(model.weight, 2)
        monkeypatch.setattr(ClipDetails, "begin", broken)
        assert torch.nn.utils.clip_grad_norm_(model.weight, 1) == 2
        model.weight.grad.fill_(math.inf)
        with pytest.raises(RuntimeError, match="non-finite"):
            torch.nn.utils.clip_grad_norm_(model.weight, 1, error_if_nonfinite=True)
        monkeypatch.setattr(ClipDetails, "explicit", broken)
        session.record_clip_call(3)
        session.step()
    record = sink.records[0]
    assert record["clip_grad_norm"] == 2
    assert record["clipping"]["omitted"] == 3
    assert "private" not in json.dumps(record)


def test_cpu_optimizer_and_rng_agree_with_capture_off():
    def train(enabled):
        torch.manual_seed(12)
        model = nn.Linear(4, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        sink = MemorySink()
        with tq.init(model, enabled=enabled, sink=sink, clip_details=True, quiet=True):
            for _ in range(2):
                optimizer.zero_grad()
                model(torch.randn(3, 4)).sum().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        assert len(sink.records) == (2 if enabled else 0)
        return [torch.get_rng_state(), *(tensor for p in model.parameters()
                                         for tensor in (p.grad, p, optimizer.state[p]["momentum_buffer"]))]

    for a, b in zip(train(True), train(False), strict=True):
        assert torch.equal(a, b)


def test_clip_snapshot_is_read_only_by_the_writer(monkeypatch):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = nn.Linear(1, 1)
    sink = MemorySink()
    source = torch.tensor(2.5, device=device)
    owner = threading.get_ident()
    readers = []

    def watch(method):
        def checked(value, *args, **kwargs):
            if value.device.type == device:
                readers.append(threading.get_ident())
            return method(value, *args, **kwargs)
        return checked

    with _session(model, sink, layers=()) as session:
        for name in ("item", "cpu", "tolist", "__float__", "__bool__", "to"):
            monkeypatch.setattr(torch.Tensor, name, watch(getattr(torch.Tensor, name)))
        session.record_clip_call(source)
        source.zero_()
        session.step()
    assert readers and owner not in readers
    assert sink.records[0]["clipping"]["calls"][0]["norm"] == 2.5


def test_annotating_an_omitted_clip_never_counts_the_same_call_twice():
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink) as session:
        for group in range(35):
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            session.record_clip_call(norm, group=group)
        session.step()
    record = sink.records[0]
    assert record["clip_calls"] == 35
    assert [call["group"] for call in record["clipping"]["calls"]] == list(range(32))
    assert record["clipping"]["omitted"] == 3


def test_auto_clip_retains_only_a_complete_bounded_parameter_set():
    model = nn.ParameterList(nn.Parameter(torch.ones(())) for _ in range(65))
    params = list(model.parameters())
    sink = MemorySink()
    with _session(model, sink) as session:
        torch.nn.utils.clip_grad_norm_(params[:64], 1)
        torch.nn.utils.clip_grad_norm_(params, 1)
        torch.nn.utils.clip_grad_norm_([params[0], nn.Parameter(torch.ones(()))], 1)
        session.step()
    known, oversized, mixed = sink.records[0]["clipping"]["calls"]
    assert known["parameters"] == list(range(64))
    assert "parameters" not in oversized and "parameters" not in mixed


@pytest.mark.parametrize("manual", [False, True])
def test_a_norm_snapshot_finishing_after_the_step_cannot_supply_the_next_total(monkeypatch, manual):
    model = nn.Linear(1, 1)
    model.weight.grad = torch.full_like(model.weight, 7)
    sink = MemorySink()
    entered, release = threading.Event(), threading.Event()
    clone = torch.Tensor.clone
    owner = threading.get_ident()

    def paused(value, *args, **kwargs):
        if value.numel() == 1 and threading.get_ident() != owner:
            entered.set()
            assert release.wait(10)
        return clone(value, *args, **kwargs)

    with _session(model, sink) as session, ThreadPoolExecutor(1) as worker:
        monkeypatch.setattr(torch.Tensor, "clone", paused)
        if manual:
            future = worker.submit(session.record_grad_norm, torch.tensor(7.0))
        else:
            future = worker.submit(torch.nn.utils.clip_grad_norm_, model.weight, 1)
        try:
            assert entered.wait(5)
            session.step()
        finally:
            release.set()
        result = future.result(5)
        if not manual:
            assert result.item() == 7
        session.step()
    first, second = sink.records
    assert "clip_grad_norm" not in first and "clip_grad_norm" not in second
    assert "norm" not in first["clipping"]["calls"][0]
    assert second["clipping"]["calls"] == []


@pytest.mark.parametrize("prior", [0, 30, 32])
def test_only_the_next_watched_entry_forgets_the_annotation_target(prior):
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink) as session:
        for _ in range(prior):
            session.record_grad_norm(1)
        value = torch.nn.utils.clip_grad_norm_(model.weight, 1)
        session.record_grad_norm(3)
        session.record_clip_call(4)
        session.record_clip_call(value, group=7, scope="whole")
        session.step()
        session.record_clip_call(value, group=8)
        session.step()
    data, next_row = [r["clipping"] for r in sink.records]
    assert len(data["calls"]) + data["omitted"] == prior + 3
    if prior < 32:
        watched = data["calls"][prior]
        assert watched["group"] == 7 and watched["scope"] == "whole"
    (new,) = next_row["calls"]
    assert new["source"] == "explicit" and new["group"] == 8


def test_an_immediate_whole_declaration_overrides_the_automatic_rank_scope():
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink) as session:
        value = torch.nn.utils.clip_grad_norm_(model.weight, 1)
        session.record_clip_call(value, scope="whole")
        session.step()
    (watched,) = sink.records[0]["clipping"]["calls"]
    assert watched["scope"] == "whole"


@pytest.mark.parametrize("action", ["always", "error"])
def test_nonleaf_parameters_keep_torch_warnings_and_one_observation(action):
    import warnings

    model = nn.Linear(1, 1)

    def run():
        model.weight.grad = torch.ones_like(model.weight)
        failure = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter(action)
            try:
                torch.nn.utils.clip_grad_norm_([model.weight * 1, model.weight], 1)
            except Warning as error:
                failure = type(error), str(error)
        return failure, [str(w.message) for w in caught], model.weight.grad.item()

    control = run()
    sink = MemorySink()
    with _session(model, sink) as session:
        assert run() == control
        session.step()
    data = sink.records[0]["clipping"]
    (call,) = data["calls"]
    assert call["outcome"] == ("failed" if control[0] else "completed")
    assert data["omitted"] == 0


def test_a_decoded_block_no_longer_occupies_the_pending_clip_buffer():
    ready = threading.Event()

    class Sink(MemorySink):
        def write(self, records):
            super().write(records)
            ready.set()

    sink = Sink()
    with _session(nn.Linear(1, 1), sink, every=100) as session:
        for _ in range(64):
            for _ in range(32):
                session.record_clip_call(2.)
            session.step()
        session.flush()
        assert ready.wait(10)
        session.record_clip_call(3.)
        session.step()
    last = sink.records[64]["clipping"]
    assert last["omitted"] == 0 and last["calls"][0]["norm"] == 3


def test_empty_and_overflow_steps_keep_distinct_omissions_beyond_a_full_buffer():
    sink = MemorySink()
    with _session(nn.Linear(1, 1), sink, every=100) as session:
        for _ in range(64):
            for _ in range(32):
                session.record_clip_call(2.)
            session.step()
        for count in (0, 1, 32, 33, 2048, 2049):
            for _ in range(count):
                session.record_clip_call(1.)
            session.step()
    empty, *missed = [row["clipping"] for row in sink.records[64:]]
    assert empty == {"version": 1, "calls": [], "omitted": 0}
    assert all(item["calls"] == [] and item["incomplete"] == "buffer" for item in missed)
    assert [item.get("omitted") for item in missed] == [1, 32, 33, 2048, 2049]


def test_a_full_omission_pool_keeps_repeated_counts_and_marks_new_counts_unknown():
    sink = MemorySink()
    counts = [*range(1, 257), 257, 35]
    with _session(nn.Linear(1, 1), sink, every=400) as session:
        for _ in range(64):
            for _ in range(32):
                session.record_clip_call(2.)
            session.step()
        for count in counts:
            for _ in range(count):
                session.record_clip_call(1.)
            session.step()
    missed = [row["clipping"] for row in sink.records[64:]]
    assert [item["omitted"] for item in missed[:256]] == list(range(1, 257))
    assert missed[-2] == {"version": 1, "calls": [], "incomplete": "buffer"}
    assert missed[-1] == {"version": 1, "calls": [], "incomplete": "buffer", "omitted": 35}


@pytest.mark.parametrize("details", [False, True])
@pytest.mark.parametrize("manual", [False, True])
def test_an_inflight_clip_sum_cannot_change_the_next_step(monkeypatch, details, manual):
    from tensorquill import capture

    model = nn.Linear(1, 1)
    model.weight.grad = torch.full_like(model.weight, 7)
    sink = MemorySink()
    entered, release = threading.Event(), threading.Event()
    add = capture._add_square
    owner = threading.get_ident()

    def paused(*args):
        if threading.get_ident() != owner:
            entered.set()
            assert release.wait(10)
        return add(*args)

    with tq.init(model, sink=sink, auto_step=False, clip_details=details) as session, ThreadPoolExecutor(1) as worker:
        monkeypatch.setattr(capture, "_add_square", paused)
        if manual:
            future = worker.submit(session.record_grad_norm, torch.tensor(7.0))
        else:
            future = worker.submit(torch.nn.utils.clip_grad_norm_, model.weight, 1)
        try:
            assert entered.wait(5)
            session.step()
            session.record_grad_norm(3)
        finally:
            release.set()
        result = future.result(5)
        if not manual:
            assert result.item() == 7
        session.step()
        session.step()
    first, second, third = sink.records
    assert "clip_grad_norm" not in first and "clip_grad_norm" not in third
    assert second["clip_grad_norm"] == 3 and "clip_calls" not in second
    if details:
        assert [c["norm"] for c in second["clipping"]["calls"]] == [3]


@pytest.mark.parametrize("details", [False, True])
def test_marker_checks_safe_orders_and_withholds_only_an_actual_unknown_contribution(details):
    import warnings

    class L2(float):
        pass

    class Unknown:
        def __float__(self):
            pytest.fail("the marker tried to convert an opaque order")

    model = nn.Linear(1, 1)
    sink = MemorySink()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tq.init(model, sink=sink, auto_step=False, clip_details=details) as session:
            for order, value in ((L2(2), 4), (1, 4), (Unknown(), None), (Unknown(), 4)):
                session.record_grad_norm(3)
                marker = session.before_clip([model.weight], norm_type=order)
                marker.record(value)
                marker.record(9)
                session.step()
            nested = session.before_clip([model.weight], norm_type=Unknown())
            model.weight.grad = torch.full_like(model.weight, 6)
            nested.record(torch.nn.utils.clip_grad_norm_(model.weight, 1))
            session.step()
            closed = session.before_clip([model.weight], norm_type=Unknown())
        closed.record(4)
    known, other, absent, unknown, inner = sink.records
    assert known["clip_grad_norm"] == 5 and known["clip_calls"] == 2
    assert other["clip_grad_norm"] == absent["clip_grad_norm"] == 3
    assert "clip_grad_norm" not in unknown and "clip_calls" not in unknown
    assert inner["clip_grad_norm"] == 6 and "clip_calls" not in inner
    assert len([w for w in caught if "norm type" in str(w.message)]) == 1
    if details:
        assert unknown["clipping"]["omitted"] == 1
        assert absent["clipping"]["omitted"] == inner["clipping"]["omitted"] == 0


@pytest.mark.parametrize("details", [False, True])
def test_custom_clip_is_watched_for_a_list_iterator_and_a_chain(monkeypatch, details):
    import itertools

    model = nn.Linear(1, 1)
    sink = MemorySink()
    result = torch.tensor(4.)
    seen = []

    @functools.wraps(torch.nn.utils.clip_grad_norm_)
    def custom(params, limit):
        seen.append(list(params))
        return result

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", custom)
    with tq.init(model, sink=sink, auto_step=False, clip_details=details) as session:
        for params in ([model.weight], iter([model.weight]), itertools.chain([model.weight])):
            session.record_grad_norm(3)
            assert torch.nn.utils.clip_grad_norm_(params, 1) is result
            session.step()
    assert seen == [[model.weight]] * 3
    assert len(sink.records) == 3
    for record in sink.records:
        assert record["clip_grad_norm"] == 5 and record["clip_calls"] == 2
        if details:
            manual, watched = record["clipping"]["calls"]
            assert manual["source"] == "manual" and watched["source"] == "custom"
            assert watched["outcome"] == "completed" and watched["norm"] == 4


@pytest.mark.parametrize("custom", [False, True])
def test_a_failing_iterator_reports_one_failure_only_after_a_watched_parameter(monkeypatch, custom):
    import itertools

    model = nn.Linear(1, 1)
    sink = MemorySink()
    failure = ValueError("input failure")
    foreign = nn.Parameter(torch.ones(1))
    consumed = []

    def broken(p):
        consumed.append(p)
        yield p
        raise failure

    def clip(params, limit):
        list(params)

    if custom:
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    with _session(model, sink) as session:
        for params in (broken(model.weight), itertools.chain(broken(model.weight)), broken(foreign)):
            with pytest.raises(ValueError) as caught:
                torch.nn.utils.clip_grad_norm_(params, 1)
            assert caught.value is failure
            session.step()
    assert consumed == [model.weight, model.weight, foreign]
    for record in sink.records[:2]:
        data = record["clipping"]
        (attempt,) = data["calls"]
        assert data["omitted"] == 0 and attempt["outcome"] == "failed"
        assert not {"norm", "parameters", "coefficient"} & attempt.keys()
        assert "input failure" not in json.dumps(record)
    assert sink.records[2]["clipping"] == {"version": 1, "calls": [], "omitted": 0}


@pytest.mark.parametrize("details", [False, True])
def test_large_clip_writes_bound_decoded_rows_and_preserve_scalar_order(details):
    batches = []
    observed = []
    independent = []

    class Sink:
        def write(self, records):
            calls = [r["clipping"]["calls"] for r in records if "clipping" in r]
            batches.append((len(records), sum(map(len, calls))))
            independent.append(len({id(c) for c in calls}) == len(calls))
            observed.extend((r["step"], "seq" in r, "clipping" in r) for r in records)

        def close(self):
            pass

    with tq.init(nn.Linear(1, 1), sink=Sink(), every=2048, layers=(), auto_step=False,
                 grads=False, weights=False, clip_details=details, quiet=True) as session:
        for i in range(1024):
            if i < 8:
                for _ in range(32):
                    session.record_clip_call(i)
            session.step()
        session.log({"later": 1}, step=5000)
    assert observed == [(i, False, details) for i in range(1024)] + [(5000, True, False)]
    if details:
        assert all(rows <= 64 and calls <= 128 for rows, calls in batches)
        assert sum(calls for _, calls in batches) == 256
        assert all(independent)
    else:
        assert batches == [(1025, 0)]


def test_an_error_in_a_later_clip_write_reports_only_the_last_successful_step(tmp_path):
    from tensorquill.sink import end_marker_path, stop_notice_path

    path = tmp_path / "r.rank0.jsonl"
    failed = OSError("sink unavailable")
    writes = []

    class Sink(JsonlSink):
        def write(self, records):
            writes.append(len(records))
            if len(writes) == 2:
                raise failed
            super().write(records)

    with pytest.warns(RuntimeWarning, match="stopped capturing") as caught:
        with _session(nn.Linear(1, 1), Sink(path), run_id="r", every=512, layers=()) as session:
            for _ in range(180):
                session.step()
            session.log({"late": 4}, step=5000)
    assert len(caught) == 1 and session.writer_error is failed
    assert writes == [64, 64]
    assert not end_marker_path(path).exists()
    notice = json.loads(stop_notice_path(path).read_text())
    assert notice["step"] == 63 and notice["reason"] == "sink_error"
    assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == list(range(64))


@pytest.mark.parametrize("fail_second", [False, True])
def test_call_limited_writes_keep_names_system_and_the_last_successful_step(tmp_path, fail_second):
    import warnings
    from tensorquill.sink import end_marker_path, stop_notice_path

    writes = []
    path = tmp_path / "calls.rank0.jsonl"

    class Sink(JsonlSink):
        def write(self, records):
            writes.append(len(records))
            if fail_second and len(writes) == 2:
                raise OSError("second write")
            super().write(records)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _session(nn.Linear(1, 1), Sink(path), run_id="calls", system=True, every=64) as session:
            for i in range(8):
                for _ in range(32):
                    session.record_clip_call(i)
                session.log({"/Users/alice/metric": i})
                session.step()
            session.log({"/Users/alice/metric": 8}, step=5000)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    stops = [w for w in caught if "stopped capturing" in str(w.message)]
    assert writes == [4, 5]
    assert "alice" not in path.read_text()
    assert [row["scalars"] for row in rows] == [
        {"<redacted:private_path>": i} for i in range(4 if fail_second else 9)
    ]
    if fail_second:
        assert len(stops) == 1 and not end_marker_path(path).exists()
        assert json.loads(stop_notice_path(path).read_text())["step"] == 3
        assert not any("system" in row for row in rows)
    else:
        assert not stops and end_marker_path(path).exists()
        assert [r["step"] for r in rows if "system" in r] == [7]
        assert rows[-1]["step"] == 5000 and "seq" in rows[-1] and "clipping" not in rows[-1]


@pytest.mark.parametrize("inner", [False, True])
def test_an_opaque_order_is_missing_only_without_an_inner_observation(inner):
    class Order:
        reads = 0

        def __float__(self):
            self.reads += 1
            return 2.0

    model = nn.Linear(1, 1)
    model.weight.grad = torch.full_like(model.weight, 3)
    order = Order()
    sink = MemorySink()
    with _session(model, sink) as session:
        outer = session.before_clip(model.weight, norm_type=order)
        marker = session.before_clip(model.weight, norm_type=order)
        result = torch.nn.utils.clip_grad_norm_(model.weight, 1, order) if inner else 3.
        marker.record(result)
        outer.record(result)
        with pytest.warns(RuntimeWarning, match="norm type"):
            session.step()
    assert order.reads == int(inner)
    (row,) = sink.records
    assert "clip_grad_norm" not in row
    data = row["clipping"]
    if inner:
        (call,) = data["calls"]
        assert call["outcome"] == "completed" and call["norm"] == 3
        assert data["omitted"] == 0 and "incomplete" not in data
    else:
        assert data == {"version": 1, "calls": [], "omitted": 1, "incomplete": "unobserved"}


@pytest.mark.parametrize("details", [False, True])
@pytest.mark.parametrize("opaque", [False, True])
def test_a_marker_cannot_follow_a_step_boundary(details, opaque):
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with tq.init(model, sink=sink, auto_step=False, clip_details=details) as session:
        marker = session.before_clip(model.weight, norm_type=object() if opaque else 2)
        session.step()
        marker.record(4)
        session.record_grad_norm(3)
        session.step()
    first, second = sink.records
    assert "clip_grad_norm" not in first
    assert second["clip_grad_norm"] == 3 and "clip_calls" not in second
    if details:
        assert second["clipping"]["omitted"] == 0
        assert len(second["clipping"]["calls"]) == 1


@pytest.mark.parametrize("details", [False, True])
@pytest.mark.parametrize("source", ["sized", "values", "parameters", "foreign"])
def test_a_custom_clip_gets_the_original_opaque_source_without_publishing_a_partial_total(
    monkeypatch, details, source,
):
    class Sized:
        def __init__(self, parameter):
            self.items = [parameter]

        def __len__(self):
            return len(self.items)

        def __iter__(self):
            return self

        def __next__(self):
            if not self.items:
                raise StopIteration
            return self.items.pop()

    model = nn.Linear(1, 1, bias=False)
    parameter = nn.Parameter(torch.ones(1)) if source == "foreign" else model.weight
    result = torch.tensor(4.)
    failure = LookupError("clip failed")
    seen = []

    def custom(params, limit):
        assert len(params) == 1
        assert next(iter(params)) is parameter
        seen.append(params)
        if not limit:
            raise failure
        return result

    sink = MemorySink()
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", custom)
    with tq.init(model, sink=sink, auto_step=False, clip_details=details) as session:
        for limit in (1, 0):
            params = {"sized": Sized(parameter), "values": dict(model.named_parameters()).values(),
                      "parameters": nn.ParameterList([parameter]), "foreign": Sized(parameter)}[source]
            session.record_grad_norm(3)
            marker = session.before_clip(model.weight)
            if limit:
                returned = torch.nn.utils.clip_grad_norm_(params, limit)
                assert returned is result
                marker.record(returned)
            else:
                with pytest.raises(LookupError) as caught:
                    torch.nn.utils.clip_grad_norm_(params, limit)
                assert caught.value is failure
            assert seen[-1] is params
            if limit:
                with pytest.warns(RuntimeWarning, match="the clipping parameters could not be observed without changing the call"):
                    session.step()
            else:
                session.step()
        session.record_grad_norm(5)
        session.step()
    assert len(seen) == 2
    first, failed, last = sink.records
    assert last["clip_grad_norm"] == 5
    for row in (first, failed):
        assert "clip_grad_norm" not in row and "clip_calls" not in row
        if details:
            data = row["clipping"]
            assert data["incomplete"] == "unobserved" and "omitted" not in data
            (manual,) = data["calls"]
            assert manual["norm"] == 3 and manual["source"] == "manual"


def test_opaque_clipping_across_watches_cannot_move_a_gap_into_the_next_step(monkeypatch):
    model, other = nn.Linear(1, 1), nn.Linear(1, 1)
    a, b = MemorySink(), MemorySink()
    params = dict(model.named_parameters()).values()
    result = torch.tensor(4.)

    def custom(given, limit):
        assert given is params
        with pytest.warns(RuntimeWarning, match="clipping parameters"):
            first.step()
            second.step()
        first.record_grad_norm(3)
        second.close()
        return result

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", custom)
    with _session(model, a) as first, _session(other, b) as second:
        assert torch.nn.utils.clip_grad_norm_(params, 1) is result
        first.step()
    for row in (a.records[0], b.records[0]):
        assert row["clipping"] == {"version": 1, "calls": [], "incomplete": "unobserved"}
        assert "clip_grad_norm" not in row
    assert a.records[1]["clip_grad_norm"] == 3
    assert a.records[1]["clipping"]["omitted"] == 0
    assert len(b.records) == 1


@pytest.mark.parametrize("source", ["generator", "chain", "iterator"])
def test_compiled_custom_clip_consumes_its_own_iterator(monkeypatch, source, recwarn):
    import itertools

    original = torch.nn.utils.clip_grad_norm_

    @functools.wraps(original)
    def custom(params, limit):
        if source == "iterator":
            return original(next(params), limit)
        return original(params, limit)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", custom)

    def run(enabled):
        torch._dynamo.reset()
        model = nn.Linear(1, 1)
        model.weight.grad = torch.full_like(model.weight, 2)
        model.bias.grad = torch.full_like(model.bias, 4)
        modes = []

        def parameters():
            modes.append(torch.is_grad_enabled())
            yield model.bias if torch.is_grad_enabled() else model.weight

        @torch.compile(backend="eager")
        def clip():
            if source == "iterator":
                params = iter([model.weight])
            elif source == "chain":
                params = itertools.chain(parameters())
            else:
                params = parameters()
            return torch.nn.utils.clip_grad_norm_(params, 1.)

        sink = MemorySink()
        with _session(model, sink, enabled=enabled) as session:
            session.record_grad_norm(3)
            norm = clip()
            session.step()
        torch._dynamo.reset()
        return (norm.item(), modes, model.weight.grad.item(), model.bias.grad.item()), sink.records

    expected, _ = run(False)
    actual, records = run(True)
    assert actual == expected
    norm, modes, weight, bias = expected
    assert len(modes) == (0 if source == "iterator" else 1)
    # The uncaptured generator runs with gradients enabled on PyTorch 2.6 and disabled on 2.8.
    clipped = (4., 2., pytest.approx(1.)) if modes == [True] else (2., pytest.approx(1.), 4.)
    assert (norm, weight, bias) == clipped
    assert any("clipping parameters" in str(w.message) for w in recwarn if w.category is RuntimeWarning)
    row, = records
    assert "clip_grad_norm" not in row and "clip_calls" not in row
    data = row["clipping"]
    assert data["incomplete"] == "compiled" and "omitted" not in data
    manual, = data["calls"]
    assert manual["source"] == "manual" and manual["norm"] == 3


def test_compiled_custom_clip_keeps_the_parameter_list_and_withholds_the_total(monkeypatch):
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    model = nn.Linear(1, 1)
    parameters = nn.ParameterList([model.weight])
    sink = MemorySink()

    def custom(params, limit):
        return params[0].detach() + (limit if isinstance(params, nn.ParameterList) else 0)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", custom)
    expected = custom(parameters, 1)

    @torch.compile(backend="eager")
    def clip():
        return torch.nn.utils.clip_grad_norm_(parameters, 1)

    with _session(model, sink) as session:
        counters.clear()
        for index in range(3):
            session.record_grad_norm(3)
            assert torch.equal(clip(), expected)
            if not index:
                graphs = counters["stats"]["unique_graphs"]
                with pytest.warns(RuntimeWarning, match="clipping parameters"):
                    session.step()
            else:
                session.step()
    assert graphs == counters["stats"]["unique_graphs"] > 0
    for row in sink.records:
        assert "clip_grad_norm" not in row
        data = row["clipping"]
        assert data["incomplete"] == "compiled"
        assert "omitted" not in data
        assert [call["norm"] for call in data["calls"]] == [3]


def test_a_marker_created_inside_a_compiled_call_does_not_specialize_on_the_step():
    from torch._dynamo.utils import counters

    def run(advance):
        torch._dynamo.reset()
        model = nn.Linear(1, 1)
        sink = MemorySink()
        with _session(model, sink) as session:
            @torch.compile(backend="eager", dynamic=False)
            def clip():
                marker = session.before_clip([model.weight])
                norm = model.weight.detach().norm()
                marker.record(norm)
                return norm

            counters.clear()
            graphs = []
            for _ in range(4):
                expected = clip().item()
                if advance:
                    session.step()
                graphs.append(counters["stats"]["unique_graphs"])
            if not advance:
                session.step()
        if advance:
            assert [row["clip_grad_norm"] for row in sink.records] == pytest.approx([expected] * 4)
        else:
            assert sink.records[0]["clip_grad_norm"] == pytest.approx(expected * 2)
        return graphs

    control = run(False)
    assert control[-1] > 0
    assert run(True) == control
    torch._dynamo.reset()


def test_excluded_markers_cannot_cross_a_step_cut():
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with _session(model, sink) as session:
        outer = session.before_clip(model.weight)
        with session.not_a_step():
            session.before_clip(model.weight, norm_type=object()).record(7)
        outer.record(3)
        expired = session.before_clip(model.weight)
        with session.not_a_step():
            excluded = session.before_clip(model.weight, norm_type=object())
            with pytest.warns(RuntimeWarning, match="ended inside session.not_a_step"):
                session.step()
        expired.record(4)
        excluded.record(6)
        session.step()
    first, second = sink.records
    assert first["clip_grad_norm"] == 3 and first["clipping"]["omitted"] == 0
    assert [call["norm"] for call in first["clipping"]["calls"]] == [3]
    assert "clip_grad_norm" not in second
    assert second["clipping"] == {"version": 1, "calls": [], "omitted": 0}


@pytest.mark.parametrize("details", [False, True])
@pytest.mark.parametrize("outcome", ["fallback", "finite", "propagated"])
def test_only_a_returned_inner_norm_consumes_the_outer_clip_marker(details, outcome):
    model = nn.Linear(1, 1, bias=False)
    p = model.weight
    p.grad = torch.full_like(p, 4. if outcome == "finite" else math.inf)
    before = p.grad.clone()
    sink = MemorySink()
    with tq.init(model, sink=sink, clip_details=details, auto_step=False) as session:
        session.record_grad_norm(3)
        marker = session.before_clip([p])
        if outcome == "finite":
            total = torch.nn.utils.clip_grad_norm_([p], 1., error_if_nonfinite=True)
            assert total == 4 and p.grad.item() == pytest.approx(4 / (4 + 1e-6))
            marker.record(total)
        else:
            with pytest.raises(RuntimeError, match="non-finite"):
                torch.nn.utils.clip_grad_norm_([p], 1., error_if_nonfinite=True)
            assert torch.equal(p.grad, before)
            if outcome == "fallback":
                total = p.grad.norm()
                p.grad.zero_()
                marker.record(total)
        session.step()
    (row,) = sink.records
    assert row["clip_grad_norm"] == {"fallback": math.inf, "finite": 5, "propagated": 3}[outcome]
    assert row.get("clip_calls") == (None if outcome == "propagated" else 2)
    if details:
        expected = [("manual", "norm_only", 3)]
        expected.append(("torch", "completed", 4) if outcome == "finite" else ("torch", "failed", None))
        if outcome == "fallback":
            expected.append(("manual", "norm_only", "inf"))
        data = row["clipping"]
        assert [(c["source"], c["outcome"], c.get("norm")) for c in data["calls"]] == expected
        assert data["omitted"] == 0 and "incomplete" not in data
