"""Structured observations crossing a session, its write queue and the typed row reader."""

import json

import torch

import tensorquill as tq
from tensorquill.flight import flight_schema, row_to_record, rows_to_send


def session(sink, **options):
    return tq.init(torch.nn.Linear(1, 1), run_id="values", sink=sink, auto_step=False,
                   layers=(), weights=False, grads=False, heartbeat_seconds=None,
                   stack_seconds=None, **options)


def read(row):
    from tensorquill.measurements import read_measurements
    return read_measurements(row)


def test_a_late_sample_keeps_its_own_time_and_repeated_keys_across_flight():
    sink = tq.MemorySink()
    sample = dict(source="host", version=1, kind="sample",
                  value=dict(host_id=1, origin="supplied", observed_ns=42, busy_fraction=0.0))
    with session(sink) as run:
        run.step()
        run.flush()
        run.record_measurement("host_cpu", sample)
        sample["value"]["busy_fraction"] = 0.25
        run.flush()
        run.record_measurement("host_cpu", sample)
        run.step()
        run.step()
    batch, steps, refused = rows_to_send(sink.records, flight_schema())
    assert (steps, refused) == ([0, 1, 2], 0)
    a, b, c = map(row_to_record, batch.to_pylist())
    assert read(a).state == read(b).state == "absent"
    result = read(c)
    assert result.state == "present" and result.overflow == 0 and not result.omissions
    first, last = result.entries
    assert first["value"] == dict(host_id=1, origin="supplied", observed_ns=42, busy_fraction=0.0)
    assert last == {"name": "host_cpu", **sample}
    assert result == read(sink.records[-1])


def test_similar_names_and_incompatible_descriptors_remain_distinct_in_order():
    sink = tq.MemorySink()
    base = dict(kind="scalar", value=1.5, units="ms", population="active", cadence="update",
                reduction="mean", dimensions={"head": 3}, entity="encoder", metadata={"epoch": 7})
    items = [base, {**base, "source": "other"}, {**base, "units": "s"},
             {**base, "dimensions": {"head": 2}}, {**base, "reduction": "sum"},
             {**base, "entity": "decoder"}, {**base, "population": "all"}]
    phase = dict(kind="span", source="phases", version=1,
                 value=dict(rank=0, process=1, phase="wait", operation=1, batch=3, start_ns=50, end_ns=60))
    loader = dict(kind="event", value=dict(rank=0, process=2, operation=1, batch=3, origin_pass=1,
                                          action="consume", group=2, purpose="training", at_ns=61))
    with session(sink) as run:
        for item in items:
            run.record_measurement("train/loss", item)
        run.record_measurement("phase", phase)
        run.record_measurement("loader", loader)
        run.step()
    result = read(sink.records[0])
    assert result.entries == tuple(
        {"name": name, "source": "plain", "version": 1, **item}
        for name, item in [*(("train/loss", i) for i in items), ("phase", phase), ("loader", loader)]
    )


def test_typed_refusals_never_expose_private_content_or_invoke_user_conversions():
    class NotReadable:
        def __getattribute__(self, key):
            raise AssertionError

        __str__ = __repr__ = __float__ = __bool__ = __int__ = __hash__ = lambda self: touched.append(self)

    touched = []
    sink = tq.MemorySink()
    bad = NotReadable()
    with session(sink) as run:
        for key in ("<markup>", "/Users/hidden", "https://host", "bad\u202e", "sk-" + "a" * 32,
                    "prompt", "sample_id", "token", "secret", "x" * 65, bad):
            run.record_measurement(key, {"kind": "scalar", "value": 0})
        for value in (True, None, bad, 1 << 65, "1", torch.ones(1)):
            run.record_measurement("loss", {"kind": "scalar", "value": value})
        for supplied in ({"name": "ambiguous"}, {"source": "secret"}, {"entity": "host.local"},
                         {"metadata": {"sample_id": 9}}, {"dimensions": {"prompt": 2}},
                         {"value": {"rank": 1, "at_ns": 7}}, {"value": {"at_ns": 2, "pid": 42}},
                         {"value": {"at_ns": 5, "phase": "hidden"}}, {"version": True}):
            run.record_measurement("phase", {"kind": "event", "value": {"at_ns": 2}, **supplied})
        run.record_measurement("loss", {"kind": "scalar", "value": 0, "version": 2})
        run.record_measurement("ok", {"kind": "scalar", "value": 0})
        run.step()
    assert not touched
    result = read(sink.records[0])
    assert result.state == "partial"
    assert [entry["name"] for entry in result.entries] == ["ok"]
    assert result.omissions[:11] == ({"reason": "unsafe_name"},) * 11
    assert [entry["reason"] for entry in result.omissions[11:]] == ["invalid"] * 15 + ["unsupported_version"]
    assert "hidden" not in json.dumps(sink.records)
    assert "secret" not in json.dumps(sink.records)


def test_typed_omissions_differ_from_absent_and_zero():
    sink = tq.MemorySink()
    reasons = ("pending", "disabled", "denied", "inapplicable", "unavailable", "unsupported", "stale")
    with session(sink) as run:
        for reason in reasons:
            run.record_measurement("ram", dict(kind="sample", value=None, reason=reason))
        run.step()
    result = read(sink.records[0])
    assert result.state == "omitted" and not result.entries
    assert result.omissions == tuple(dict(name="ram", source="plain", reason=r) for r in reasons)


def vector(size):
    return dict(kind="vector", value=list(range(size)), mask=[True] * size,
                shape=[size], axes=["expert"], dtype="int64", population="routed")


def test_vectors_and_matrices_keep_mask_shape_and_nonfinite_categories():
    sink = tq.MemorySink()
    matrix = dict(kind="matrix", value=[None, float("nan"), float("inf"), -float("inf"), 0, -1.5],
                  mask=[False, True, True, True, True, True], shape=[2, 3], axes=["row", "col"],
                  population="all", dtype="float32")
    with session(sink) as run:
        for size in (4095, 4096, 4097):
            run.record_measurement("route", vector(size))
            run.step()
            run.flush()
        run.record_measurement("map", matrix)
        run.record_measurement("mean", dict(kind="scalar", value=float("inf")))
        for bad in ({"shape": [3, 1]}, {"axes": ["a", "a"]}, {"mask": [True] * 6}, {"mask": [0] * 6},
                    {"mask": [False] * 6}, {"dtype": ""}, {"value": [0.0]}, {"population": None}):
            run.record_measurement("bad", {**matrix, **bad})
        run.step()
    a, b, c, d = map(read, sink.records)
    for sample, size in ((a, 4095), (b, 4096)):
        assert sample.entries == (dict(name="route", source="plain", version=1, **vector(size)),)
    assert not c.entries and c.omissions == (dict(name="route", source="plain", reason="array_limit"),)
    assert [e["kind"] for e in d.entries] == ["matrix", "scalar"]
    assert d.entries[0]["value"] == [None, "nan", "inf", "-inf", 0, -1.5]
    assert d.entries[1]["value"] == "inf"
    assert len(d.omissions) == 8
    assert read(json.loads(json.dumps(sink.records[-1], allow_nan=False))) == d


def histogram(bins):
    return dict(edges=list(range(bins + 1)), counts=[1] * bins, underflow=3, overflow=2,
                finite=bins + 5, nan=2, posinf=1, neginf=0)


def test_histogram_never_truncates_bins_tails_or_nonfinite_counts():
    sink = tq.MemorySink()
    with session(sink) as run:
        for n in (127, 128, 129):
            run.record_measurement("grad", dict(kind="distribution", value=histogram(n)))
        for bad in ({"edges": [0]}, {"edges": [0, 1, 1]}, {"edges": [3, 1, 2]},
                    {"edges": [0, 1, float("inf")]}, {"counts": [-1, 3]}, {"counts": [True, 1]},
                    {"finite": 6}, {"underflow": 9}, {"overflow": 0}, {"nan": False}, {"posinf": -1}):
            run.record_measurement("broken", dict(kind="distribution", value={**histogram(2), **bad}))
        run.step()
    result = read(sink.records[0])
    assert [e["value"] for e in result.entries] == [histogram(127), histogram(128)]
    assert result.omissions[0] == dict(name="grad", reason="bin_limit", source="plain")
    assert len(result.omissions) == 12


def test_calls_preserve_each_position_or_refuse_the_entire_measurement():
    sink = tq.MemorySink()
    calls = [{"ordinal": i, "value": i % 3} for i in range(33)]
    with session(sink) as run:
        for n in (31, 32, 33):
            run.record_measurement("ops", dict(kind="calls", value=calls[:n]))
        run.step()
    result = read(sink.records[0])
    assert [e["value"] for e in result.entries] == [calls[:31], calls[:32]]
    assert result.omissions == (dict(name="ops", reason="call_limit", source="plain"),)


def encoded(obj):
    return len(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode())


def boundary(amount):
    item = vector(4096)
    item["value"] = [0] * 4096
    candidate = dict(name="μ", version=1, source="plain", **item)
    size = encoded({"measurements": dict(version=1, entries=[candidate], omissions=[], overflow=0)})
    digits, extra = divmod(amount - size, 4096)
    item["value"] = [10 ** (digits + (i < extra)) for i in range(4096)]
    return item


def test_exact_byte_bound_includes_escaped_keys_and_preserves_whole_small_siblings():
    sink = tq.MemorySink()
    with session(sink) as run:
        for amount in (65535, 65536, 65537):
            run.record_measurement("μ", boundary(amount))
            run.step()
            run.flush()
        run.record_measurement("first", dict(kind="scalar", value=1))
        run.record_measurement("μ", boundary(65536))
        run.record_measurement("last", dict(kind="scalar", value=2))
        run.step()
    a, b, c, d = sink.records
    assert [encoded({"measurements": r["measurements"]}) for r in (a, b)] == [65535, 65536]
    assert read(a).entries[0]["value"] == boundary(65535)["value"]
    assert read(b).entries[0]["value"] == boundary(65536)["value"]
    assert not read(c).entries
    assert read(c).omissions == read(d).omissions == (dict(source="plain", name="μ", reason="byte_limit"),)
    assert [e["name"] for e in read(d).entries] == ["first", "last"]


def test_a_full_clip_list_shares_the_budget_without_losing_calls():
    sink = tq.MemorySink()
    with session(sink, clip_details=True) as run:
        for i in range(33):
            run.record_clip_call(float(i))
        run.record_measurement("μ", boundary(65536))
        run.record_measurement("metric", dict(kind="scalar", value=0))
        run.step()
    row, = sink.records
    assert encoded({k: row[k] for k in ("clipping", "measurements")}) <= 65536
    assert len(row["clipping"]["calls"]) == 32 and row["clipping"]["omitted"] == 1
    assert read(row).omissions[0]["reason"] == "byte_limit"
    assert read(row).entries[0]["value"] == 0


def test_explicit_scalars_share_sequence_but_never_training_progress_even_on_rollback(tmp_path):
    from tensorquill import evidence

    path = tmp_path / "observations.jsonl"
    with session(tq.JsonlSink(path)) as run:
        run.record_measurement("noise", dict(kind="scalar", value=0))
        run.log({"score": 3}, step=99)
        run.record_measurement("score", dict(source="eval", kind="scalar", value=2), step=99)
        run.record_measurement("score", dict(kind="scalar", value=1), step=99)
        run.log({"more": 4}, step=99)
        run.flush()
        run.step()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r.get("seq") for r in rows] == [0, 1, 2, 3, None]
    assert read(rows[-1]).entries[0]["name"] == "noise"
    assert read(rows[1]).entries[0]["source"] == "eval"
    assert evidence.scalar_series(rows)["score"] == [[99, 1]]
    assert evidence.load_records(path) == [rows[-1]]
    batch, steps, refused = rows_to_send(rows, flight_schema())
    assert steps == [0] and not refused
    assert [read(row_to_record(row)) for row in batch.to_pylist()] == list(map(read, rows))
    new = {**rows[-1], "attempt": rows[-1]["attempt"] + 1, "step": 1}
    assert evidence.resolve_attempts(rows + [new]) == [rows[-1], new]


def test_omission_only_and_nonfinite_scalars_survive_without_any_training_row():
    sink = tq.MemorySink()
    with session(sink) as run:
        run.record_measurement("metric", dict(kind="scalar", value=True), step=11)
        run.record_measurement("metric", dict(kind="scalar", value=float("nan")), step=11)
        run.record_measurement("bad", vector(2), step=11)
    assert [r["seq"] for r in sink.records] == [0, 1, 2]
    batch, steps, refused = rows_to_send(sink.records, flight_schema())
    assert not steps and not refused
    bad, point, other = map(row_to_record, batch.to_pylist())
    assert read(bad).state == "omitted" and not bad.get("scalars")
    assert read(point).entries[0]["value"] == point["scalars"]["metric"] == "nan"
    assert read(other).omissions[0]["reason"] == "invalid_step"


def test_invalid_steps_never_make_progress_and_disabled_capture_is_inert():
    sink = tq.MemorySink()
    with session(sink, enabled=False) as run:
        run.record_measurement(object(), object(), step=object())
    assert not sink.records
    with session(sink) as run:
        for step in (False, -1, 1 << 63, "3"):
            run.record_measurement("bad", dict(kind="scalar", value=1), step=step)
        run.step()
    row, = sink.records
    assert [e["reason"] for e in read(row).omissions] == ["invalid_step"] * 4


def test_wire_validation_limits_unknown_versions_and_redacts_malformed_siblings():
    sink = tq.MemorySink()
    with session(sink) as run:
        run.record_measurement("metric", dict(kind="scalar", value=0))
        run.step()
    row, = sink.records
    data = row["measurements"]
    good, = data["entries"]
    for mutation in (None, {}, {**data, "version": True}, {**data, "version": 2},
                     {**data, "overflow": False}, {**data, "entries": [good] * 513},
                     {**data, "omissions": None}):
        assert read({**row, "measurements": mutation}).state == "unreadable"
    for bad in ({**good, "name": "/hidden"}, {**good, "version": 2}, {**good, "value": True},
                {**good, "value": float("nan")}, {**good, **boundary(65537), "name": "μ"},
                {**good, "source": "hidden.local"}, {**good, "dimensions": {"sample_id": 3}},
                {**good, "kind": "distribution", "value": {**histogram(1), "finite": 1}},
                {**good, "kind": "span", "value": {"rank": 1, "start_ns": 1, "end_ns": 2}}):
        damaged = {**row, "measurements": {**data, "entries": [bad, good]}}
        result = read(damaged)
        assert result.state == "partial" and result.entries == (good,)
        assert result.omissions[0]["reason"] == "unreadable"
        assert "hidden" not in repr(result)
    damaged = {**row, "measurements": {**data, "omissions": [{"reason": "hidden"}]}}
    assert read(damaged).omissions == ({"reason": "unreadable"},)
    batch, _, _ = rows_to_send([row], flight_schema())
    broken = row_to_record({**batch.to_pylist()[0], "extra_json": "["})
    assert read(broken).state == "unreadable"


def test_scalar_extension_must_agree_with_the_typed_column_and_identity():
    sink = tq.MemorySink()
    with session(sink) as run:
        run.record_measurement("value", dict(kind="scalar", value=1), step=3)
    row, = sink.records
    for bad in ({"seq": False}, {"seq": -1}, {"scalars": {"other": 1}}, {"scalars": {"value": 2}},
                {"scalars": {"value": True}}, {"scalars": {}}, {"record": "other"}):
        assert read({**row, **bad}).state == "unreadable"


def test_stalled_sink_limits_pending_and_queued_data_and_reports_every_lost_item():
    import threading

    started, resume = threading.Event(), threading.Event()

    class Stalled(tq.MemorySink):
        def write(self, records):
            started.set()
            if not resume.wait(10):
                raise TimeoutError
            super().write(records)

    sink = Stalled()
    with session(sink, every=1) as run:
        try:
            run.step()
            run.flush()
            assert started.wait(10)
            for j in range(9):
                for i in range(64):
                    run.record_measurement("small", dict(kind="scalar", value=j * 64 + i))
                run.step()
                run.flush()
            for i in range(8):
                run.record_measurement("score", dict(kind="scalar", value=i), step=70)
            run.log({"independent": 42}, step=80)
            run.flush()
        finally:
            resume.set()
    training = [read(r) for r in sink.records if "seq" not in r]
    assert [e["value"] for row in training for e in row.entries] == list(range(512))
    assert sum(row.overflow for row in training) == 64
    rows = [r for r in sink.records if "seq" in r]
    assert sum(read(r).overflow for r in rows) == 8
    assert rows[-1]["scalars"] == {"independent": 42}


def test_scalar_payload_retention_is_bounded_even_without_a_training_step():
    sink = tq.MemorySink()
    with session(sink) as run:
        for i in range(134):
            run.record_measurement("explicit", dict(kind="scalar", value=i), step=i)
    results = [read(r) for r in sink.records]
    assert [e["value"] for r in results for e in r.entries] == list(range(128))
    assert sum(r.overflow for r in results) == 6
    assert all("seq" in row for row in sink.records)


def test_repeated_large_values_leave_room_for_a_small_observation():
    sink = tq.MemorySink()
    with session(sink) as run:
        for i in range(10):
            run.record_measurement(f"value{i}", boundary(60000))
        run.record_measurement("small", dict(kind="scalar", value=1))
        run.step()
    result = read(sink.records[0])
    assert [e["name"] for e in result.entries] == ["value0", "small"]
    assert [e["reason"] for e in result.omissions] == ["byte_limit"] + ["buffer_limit"] * 8


def test_interruption_before_offer_retries_the_whole_prefix_after_offer_keeps_it_once():
    import queue
    import sys

    class Interrupt(BaseException):
        pass

    for moment in ("call", "return"):
        sink = tq.MemorySink()
        with session(sink, every=1) as run:
            run.step()
            run.record_measurement("first", dict(kind="scalar", value=1))
            run.record_measurement("score", dict(kind="scalar", value=2), step=80)

            def interrupt(frame, event, arg):
                if event == moment and frame.f_code is queue.Queue._put.__code__:
                    raise Interrupt

            previous = sys.getprofile()
            try:
                sys.setprofile(interrupt)
                run.flush()
                raise AssertionError("missed interrupt")
            except Interrupt:
                pass
            finally:
                sys.setprofile(previous)
            run.record_measurement("second", dict(kind="scalar", value=3))
            run.flush()
            run.step()
        assert [(r["step"], r.get("seq")) for r in sink.records] == [(0, None), (80, 0), (1, None)]
        names = [[e["name"] for e in read(row).entries] for row in sink.records]
        assert names == ([["first", "second"], ["score"], []] if moment == "call" else
                         [["first"], ["score"], ["second"]])


def test_an_overflow_count_can_grow_without_crossing_the_row_limit():
    sink = tq.MemorySink()
    with session(sink) as run:
        run.record_measurement("μ", boundary(65536 - encoded({"reason": "unsafe_name"})))
        for i in range(15):
            run.record_measurement(f"too_large_{i}", {"kind": "scalar", "value": 1})
        run.record_measurement("/private", {"kind": "scalar", "value": 1})
        run.step()
    row, = sink.records
    assert encoded({"measurements": row["measurements"]}) <= 65536
    result = read(row)
    assert result.entries[0]["name"] == "μ"
    assert result.overflow + len(result.omissions) == 16


def with_system_fields(monkeypatch, added):
    from tensorquill import capture
    from tensorquill.system import SystemPart

    class SimulatedReadings:
        def __init__(self, device, run_id):
            pass

        def flush(self):
            return SystemPart()

        def write(self, part):
            return {**added, "cuda": {"allocated": 1024, "reserved": 2048, **added.get("cuda", {})},
                    "nvml": {"temperature_c": 50, **added.get("nvml", {})}}

        def close(self):
            pass

    monkeypatch.setattr(capture, "SystemReadings", SimulatedReadings)
    sink = tq.MemorySink()
    cost = encoded({"system": added}) - 1
    with session(sink, system=True) as run:
        for size in (65536 - cost, 65537 - cost):
            run.record_measurement("μ", boundary(size))
            run.step()
            run.flush()
    return sink.records


def test_activity_keeps_its_measured_zero_and_charges_only_new_system_material(monkeypatch):
    sample = dict(version=1, gpu_busy_pct=0, memory_activity_pct=20, sample_id=2,
                  source="nvml", scope="shared", clock="unix_seconds", observed_at=10)
    added = {"activity_version": 1, "nvml": {"activity": sample}}

    a, b = with_system_fields(monkeypatch, added)
    assert all(r["system"]["nvml"]["activity"] == sample for r in (a, b))
    assert read(a).state == "present"
    assert encoded({"measurements": a["measurements"], "system": added}) == 65536
    assert read(b).omissions == (dict(name="μ", source="plain", reason="byte_limit"),)


def test_competing_flushes_deliver_an_earlier_sample_once_and_only_writable_steps_change(monkeypatch):
    import threading
    from tensorquill import capture
    from test_pinned_flush import FakeCopies

    for pinned in (False, True):
        with monkeypatch.context() as patch:
            if pinned:
                patch.setattr(capture, "_pinned_backend", lambda device: FakeCopies())
            sink = tq.MemorySink()
            with session(sink, every=3, pinned_flush=pinned) as run:
                run.record_measurement("first", dict(kind="sample", value={"observed_ns": 1, "busy_fraction": 0}))
                run.step()
                start = threading.Barrier(3)
                errors = []

                def flush():
                    try:
                        start.wait(10)
                        run.flush()
                    except BaseException as error:
                        errors.append(error)

                threads = [threading.Thread(target=flush) for _ in range(2)]
                for thread in threads:
                    thread.start()
                start.wait(10)
                for thread in threads:
                    thread.join(10)
                    assert not thread.is_alive()
                assert not errors
                run.record_measurement("later", dict(kind="span", value={"start_ns": 2, "end_ns": 3}))
                run.record_measurement("score", dict(kind="scalar", value=5), step=33)
                run.flush()
                run.step()
            assert [r["step"] for r in sink.records] == [0, 33, 1]
            assert [[x["name"] for x in read(r).entries] for r in sink.records] == [["first"], ["score"], ["later"]]


def test_compiled_forward_and_updates_keep_device_inputs_untouched():
    def train(report):
        torch.manual_seed(5)
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        sink = tq.MemorySink()
        graphs = []

        def backend(graph, inputs):
            graphs.append(graph)
            return graph.forward

        with tq.init(model, sink=sink, quiet=True) as run:
            def forward(x):
                if report:
                    run.record_measurement("inside", dict(kind="scalar", value=x))
                return model(x)

            compiled = torch.compile(forward, fullgraph=True, backend=backend)
            for i in range(4):
                opt.zero_grad()
                loss = compiled(torch.randn(3, 2)).sum()
                loss.backward()
                if report:
                    run.record_measurement("loss", dict(kind="scalar", value=loss))
                    run.record_measurement("updates", dict(kind="scalar", value=i))
                opt.step()
        assert len(graphs) == 1
        return (model.state_dict(), torch.get_rng_state()), sink.records

    control, _ = train(False)
    actual, rows = train(True)
    torch.testing.assert_close(actual, control, rtol=0, atol=0)
    assert [e["value"] for row in rows for e in read(row).entries] == list(range(4))
    assert [o["name"] for row in rows for o in read(row).omissions] == ["loss"] * 4


def test_no_delivery_after_close_or_stop_and_sink_failure_preserves_training_error():
    import warnings

    class Failed(tq.MemorySink):
        def write(self, records):
            raise OSError("full")

    error = ValueError("training")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            with session(Failed()) as broken:
                broken.record_measurement("first", dict(kind="scalar", value=1))
                broken.step()
                raise error
        except ValueError as captured:
            assert captured is error
        assert isinstance(broken.writer_error, OSError)
        sink = tq.MemorySink()
        with session(sink) as stopped:
            stopped.record_measurement("stopped", dict(kind="scalar", value=1), step=12)
            stopped.stop(RuntimeError("injected"))
            stopped.record_measurement("later", dict(kind="scalar", value=2), step=12)
        with session(sink) as replacement:
            stopped.record_measurement("after", dict(kind="scalar", value=3), step=12)
            replacement.step()
    row, = sink.records
    assert read(row).state == "absent"


def test_a_scalar_paused_before_publication_cannot_follow_a_higher_wire_sequence(monkeypatch):
    import threading
    import time
    from tensorquill import capture

    for first_structured in (True, False):
        entered, release = threading.Event(), threading.Event()
        sink = tq.MemorySink()
        with session(sink) as run:
            def send(structured, value):
                if structured:
                    run.record_measurement("score", dict(kind="scalar", value=value), step=99)
                else:
                    run.log({"score": value}, step=99)

            producer = threading.Thread(target=send, args=(first_structured, 1))

            class Clock:
                def time(self):
                    if threading.current_thread() is producer:
                        entered.set()
                        assert release.wait(10)
                    return time.time()

                def __getattr__(self, name):
                    return getattr(time, name)

            with monkeypatch.context() as patch:
                patch.setattr(capture, "time", Clock())
                producer.start()
                try:
                    assert entered.wait(10)
                    send(not first_structured, 2)
                    if first_structured:
                        run.flush()
                finally:
                    release.set()
                    producer.join(10)
                assert not producer.is_alive()
            run.flush()
            send(True, 3)
        assert [r["scalars"]["score"] for r in sink.records] == ([2, 1, 3] if first_structured else [1, 2, 3])
        seq = [r["seq"] for r in sink.records]
        assert seq[0] < seq[1] < seq[2]


def test_malformed_coordinates_and_duplicate_fields_do_not_change_a_valid_sibling():
    sink = tq.MemorySink()
    with session(sink) as run:
        for bad in ({"attempt": 5}, {"attempt_id": 7}, {"run_id": 6},
                    {"rank": False}, {"rank": 1}, {"seq": 0}, {"step": 3},
                    {"sampleId": 5}, {"hostName": 3}, {"raw_pid": 8}):
            run.record_measurement("bad", dict(kind="event", value={"at_ns": 1, **bad}))
        run.record_measurement("cpu", dict(kind="sample", source="host", value=dict(
            origin="linux", observed_ns=1, host_id=3, dropped=2, reason="denied", busy_fraction=0.0)))
        run.step()
    result = read(sink.records[0])
    assert len(result.omissions) == 10
    assert [v["value"]["dropped"] for v in result.entries] == [2]


def test_one_huge_call_list_is_refused_by_name_without_consuming_the_budget():
    fields = {"λ" * 60 + str(i): 1 for i in range(64)}
    sink = tq.MemorySink()
    with session(sink) as run:
        run.record_measurement("full", dict(kind="calls", value=[fields] * 32))
        run.record_measurement("small", dict(kind="scalar", value=8))
        run.step()
    result = read(sink.records[0])
    assert result.omissions == (dict(name="full", reason="byte_limit", source="plain"),)
    assert result.entries[0]["value"] == 8


def test_a_smaller_sibling_and_a_named_refusal_can_still_fit_under_pressure():
    sink = tq.MemorySink()
    with session(sink) as run:
        for i in range(500):
            run.record_measurement("x", dict(kind="scalar", value=i))
        run.record_measurement("map", boundary(50000))
        run.record_measurement("last", dict(kind="scalar", value=9))
        run.step()
    result = read(sink.records[0])
    assert result.entries[-1]["name"] == "last"
    assert result.omissions == (dict(name="map", source="plain", reason="buffer_limit"),)
    assert result.overflow == 0


def test_scalar_omission_cannot_hide_a_conflicting_column_or_increment_a_count():
    sink = tq.MemorySink()
    with session(sink) as run:
        run.record_measurement("score", dict(kind="scalar", value=False), step=5)
    row, = sink.records
    assert read(row).state == "omitted"
    assert read({**row, "scalars": {"score": 1}}).state == "unreadable"


def test_reader_refuses_an_array_that_no_longer_fits_beside_other_extensions():
    sink = tq.MemorySink()
    with session(sink) as run:
        run.record_measurement("μ", boundary(65536))
        run.step()
    row, = sink.records
    assert read(row).state == "present"
    extended = {**row, "clipping": {"version": 1, "calls": [], "omitted": 0}}
    assert read(extended).state == "unreadable"


def test_allocator_and_timeout_fields_count_toward_the_wire_limit_in_both_directions(monkeypatch):
    for added in ({"cuda": {"allocator_backend": "cudaMallocAsync"}},
                  {"cuda": {"allocator_backend": "native", "inactive_split_bytes": 0}},
                  {"nvml": {"metric_unavailable": {"power_w": "unsupported"},
                            "activity": {"version": 1, "unavailable": {"worker": "timeout"}}},
                   "activity_version": 1}):
        fits, oversized = with_system_fields(monkeypatch, added)
        assert encoded({"measurements": fits["measurements"], "system": added}) == 65536
        assert read(fits).state == "present"
        assert read(oversized).omissions == (dict(name="μ", source="plain", reason="byte_limit"),)
        data = fits["measurements"]
        entry = {**data["entries"][0], **boundary(65537 - (encoded({"system": added}) - 1))}
        forged = {**fits, "measurements": {**data, "entries": [entry]}}
        assert read(forged).state == "unreadable"


def test_compound_private_fields_are_never_reported_by_capture_or_the_reader():
    private = ("rawSampleId", "workerPid", "rawPID", "rawSampleID", "inputSampleIDs", "workerPID",
               "workerHostname", "rawHostName", "rawPrompt", "inputPath", "sourceURL")
    allowed = dict(kind="sample", value={"observed_ns": 7, "host_id": 1, "process_id": 1,
                                         "device_id": 4, "mount_id": 2})
    for field in ("value", "dimensions", "metadata"):
        sink = tq.MemorySink()
        with session(sink) as run:
            for key in private:
                run.record_measurement("bad", {**allowed, field: {"observed_ns": 7, key: 45299}})
            run.record_measurement("safe", allowed)
            run.step()
        row, = sink.records
        assert "45299" not in json.dumps(row["measurements"])
        result = read(row)
        assert len(result.omissions) == len(private)
        safe, = result.entries
        assert safe["value"] == allowed["value"]
        for key in private:
            bad = {**safe, field: {"observed_ns": 7, key: 45299}}
            forged = {**row["measurements"], "entries": [bad, safe], "omissions": []}
            result = read({**row, "measurements": forged})
            assert result.entries == (safe,) and result.state == "partial"
            assert "45299" not in repr(result)


def test_signal_handler_exceptions_reach_the_job_unchanged_and_never_become_reasons(monkeypatch):
    import re
    import signal

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    original = re.fullmatch
    sink = tq.MemorySink()
    with session(sink) as run:
        for error in (ValueError("private_message"), TimeoutError("private_message"), KeyError("private_message")):
            fired = []

            def handler(signum, frame):
                raise error

            def interrupt(pattern, string, *args, **kwargs):
                if string == "interrupt_here" and not fired:
                    fired.append(True)
                    signal.raise_signal(signum)
                return original(pattern, string, *args, **kwargs)

            previous = signal.signal(signum, handler)
            try:
                with monkeypatch.context() as patch:
                    patch.setattr(re, "fullmatch", interrupt)
                    caught = None
                    try:
                        run.record_measurement("x", dict(kind="scalar", source="interrupt_here", value=1))
                    except Exception as raised:
                        caught = raised
            finally:
                signal.signal(signum, previous)
            run.record_measurement("ok", dict(kind="scalar", value=2))
            run.step()
            run.flush()
            assert fired and caught is error
    assert "private_message" not in json.dumps(sink.records)
    assert [read(row).state for row in sink.records] == ["present"] * 3
    assert [[e["name"] for e in read(row).entries] for row in sink.records] == [["ok"]] * 3


def test_allocator_budget_survives_device_enrichment_failure_and_json_reload(monkeypatch):
    from tensorquill import capture
    from tensorquill.system import SystemPart

    added = {"allocator_backend": "native", "inactive_split_bytes": 0}
    size = 65536 - (encoded({"system": {"cuda": added}}) - 1)

    class FailedReadings:
        def __init__(self, device, *, run_id):
            pass

        def flush(self):
            return SystemPart(cuda={"reserved": 2048, **added})

        def write(self, part):
            raise OSError("unavailable")

        def close(self):
            pass

    monkeypatch.setattr(capture, "SystemReadings", FailedReadings)
    sink = tq.MemorySink()
    with session(sink, system=True) as run:
        for amount in (size, size + 1):
            run.record_measurement("μ", boundary(amount))
            run.step()
            run.flush()
    assert run.writer_error is None
    fit, excess = sink.records
    assert fit["system"]["cuda"]["inactive_split_bytes"] == 0
    assert read(fit).state == "present"
    assert read(excess).omissions == (dict(name="μ", source="plain", reason="byte_limit"),)
    for row in sink.records:
        assert read(json.loads(json.dumps(row))) == read(row)


def test_scalar_cut_preserves_the_order_of_completed_calls_across_both_flush_paths(monkeypatch):
    import threading
    from tensorquill import capture, evidence
    from test_pinned_flush import FakeCopies

    monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies())
    for pinned in (False, True):
        for training in (False, True):
            for reverse in (False, True):
                for interrupted in (False, True):
                    sink = tq.MemorySink()
                    with session(sink, pinned_flush=pinned) as run:
                        run.log({"seed": 0}, step=1)
                        if training:
                            run.step()

                        def supply():
                            if reverse:
                                run.record_measurement("score", dict(kind="scalar", value=1), step=9)
                                run.log({"score": 2}, step=9)
                            else:
                                run.log({"score": 1}, step=9)
                                run.record_measurement("score", dict(kind="scalar", value=2), step=9)

                        enqueue = run._enqueue
                        arrived = []

                        def between(item):
                            if not arrived:
                                arrived.append(True)
                                t = threading.Thread(target=supply)
                                t.start()
                                t.join(10)
                                assert not t.is_alive()
                                if interrupted:
                                    raise KeyboardInterrupt
                            enqueue(item)

                        with monkeypatch.context() as patch:
                            patch.setattr(run, "_enqueue", between)
                            try:
                                run.flush()
                            except KeyboardInterrupt:
                                assert interrupted
                        run.flush()
                    assert arrived and run.writer_error is None
                    rows = [r for r in sink.records if "seq" in r]
                    assert [r["seq"] for r in rows] == [0, 1, 2]
                    assert [r["scalars"] for r in rows] == [{"seed": 0}, {"score": 1}, {"score": 2}]
                    assert evidence.scalar_series(sink.records)["score"] == [[9, 2]]


def test_pinned_scalar_cut_never_moves_a_late_tensor_synchronously(monkeypatch):
    import torch
    from tensorquill import capture
    from test_pinned_flush import FakeCopies

    copies = FakeCopies()
    monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
    sink = tq.MemorySink()
    with session(sink, pinned_flush=True) as run:
        run.record_measurement("score", dict(kind="scalar", value=1), step=9)
        hand = run._hand_over
        sent = []

        def late(function, *args, **kwargs):
            if not sent and function != run._flush_ring:
                sent.append(True)
                run.log({"device": torch.tensor(2.0)}, step=10)
            return hand(function, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(run, "_hand_over", late)
            run.flush()
    assert sent and copies.copies == copies.waits == 1
    assert [r["scalars"] for r in sink.records] == [{"score": 1}, {"device": 2.0}]


def test_pressure_cut_counts_accepted_and_rejected_reports_in_the_same_snapshot():
    import sys
    import threading

    for scalar in (False, True):
        sink = tq.MemorySink()
        with session(sink) as run:
            def record(i):
                run.record_measurement("x", dict(kind="scalar", value=i), step=i if scalar else None)

            limit = 128 if scalar else 512
            for i in range(limit - 1):
                record(i)
            if not scalar:
                run.step()
            fired = []

            def interrupt(frame, event, arg):
                if (not fired and event == "c_return" and arg.__name__ == "copy"
                        and frame.f_code.co_name == "snapshot"):
                    fired.append(True)
                    t = threading.Thread(target=lambda: (record(limit - 1), record(limit)))
                    t.start()
                    t.join(10)
                    assert not t.is_alive()

            previous = sys.getprofile()
            try:
                sys.setprofile(interrupt)
                run.flush()
            finally:
                sys.setprofile(previous)
            assert fired
            if not scalar:
                run.step()
            run.flush()
        if scalar:
            assert [row["step"] for row in sink.records] == list(range(129))
            assert read(sink.records[-1]).overflow == 1
        else:
            first, last = map(read, sink.records)
            assert [e["value"] for e in first.entries] == list(range(511))
            assert [e["value"] for e in last.entries] == [511]
            assert (first.overflow, last.overflow) == (0, 1)


def test_pressure_cut_applies_the_pending_byte_limit_to_escaped_refusals_before_queueing():
    sink = tq.MemorySink()
    with session(sink) as run:
        # Each named invalid report takes 431 escaped bytes. 304 fit, leaving
        # 208 KiB units for 52 separate scalar rows before any write can start.
        for _ in range(400):
            run.record_measurement("λ" * 64, dict(kind="scalar", value=True))
        for i in range(60):
            run.record_measurement("score", dict(kind="scalar", value=i), step=i)
        run.step()
    training, *scalars = map(read, sink.records)
    assert len(training.omissions) + training.overflow == 400
    assert [e["value"] for row in scalars for e in row.entries] == list(range(52))
    assert sum(row.overflow for row in scalars) == 8


def test_nested_publication_in_a_signal_handler_preserves_both_scalar_call_orders():
    import signal
    import sys
    from tensorquill import evidence

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    for reverse in (False, True):
        sink = tq.MemorySink()
        with session(sink) as run:
            run.record_measurement("first", dict(kind="scalar", value=0), step=6)
            run.log({"seed": 0}, step=7)
            fired = []

            def handler(signum, frame):
                if reverse:
                    run.log({"score": 1}, step=8)
                    run.record_measurement("score", dict(kind="scalar", value=2), step=8)
                else:
                    run.record_measurement("score", dict(kind="scalar", value=1), step=8)
                    run.log({"score": 2}, step=8)

            def interleave(frame, event, arg):
                if (not fired and event == "c_return" and arg.__name__ == "copy"
                        and frame.f_code.co_name == "snapshot"):
                    fired.append(True)
                    signal.raise_signal(signum)

            previous = sys.getprofile()
            old = signal.signal(signum, handler)
            try:
                sys.setprofile(interleave)
                run.flush()
            finally:
                sys.setprofile(previous)
                signal.signal(signum, old)
        assert fired and [r["seq"] for r in sink.records] == [0, 1, 2, 3]
        assert [r["scalars"]["score"] for r in sink.records[2:]] == [1, 2]
        assert evidence.scalar_series(sink.records)["score"] == [[8, 2]]


def test_colliding_user_keys_are_never_hashed_or_compared_by_capture_or_the_reader():
    calls = []

    class Key:
        def __hash__(self):
            calls.append("hash")
            return hash("kind")

        def __eq__(self, other):
            calls.append("comparison")
            return False

    sparse = dict.fromkeys(range(100))
    sparse.update({"kind": "scalar", "value": 1, Key(): 2})
    for i in range(100):
        del sparse[i]
    calls.clear()
    sink = tq.MemorySink()
    with session(sink) as run:
        run.record_measurement("bad", sparse)
        run.record_measurement("safe", dict(kind="scalar", value=2))
        run.step()
    assert calls == []
    row, = sink.records
    good, = read(row).entries
    forged = {**row["measurements"], "entries": [sparse, good]}
    assert read({**row, "measurements": forged}).entries == (good,)
    assert calls == []


def test_first_structured_activation_during_an_ordinary_detach_respects_the_earlier_scalar(monkeypatch):
    import sys
    import threading
    from tensorquill import capture, evidence
    from test_pinned_flush import FakeCopies

    monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies())
    for pinned in (False, True):
        for training in (False, True):
            sink = tq.MemorySink()
            with session(sink, pinned_flush=pinned) as run:
                run.log({"seed": 0}, step=7)
                if training:
                    run.step()
                fired = []

                def supply():
                    run.log({"score": 1}, step=8)
                    run.record_measurement("score", dict(kind="scalar", value=2), step=8)

                def interleave(frame, event, arg):
                    if (not fired and event == "return" and frame.f_code.co_name == "_give"
                            and frame.f_back.f_code.co_name == "_take_records"):
                        fired.append(True)
                        thread = threading.Thread(target=supply)
                        thread.start()
                        thread.join(10)
                        assert not thread.is_alive()

                previous = sys.getprofile()
                try:
                    sys.setprofile(interleave)
                    run.flush()
                finally:
                    sys.setprofile(previous)
                run.flush()
            assert fired and run.writer_error is None
            assert [row["seq"] for row in sink.records if "seq" in row] == [0, 1, 2]
            assert evidence.scalar_series(sink.records)["score"] == [[8, 2]]


def test_interrupted_append_keeps_every_published_charge_until_the_writer_finishes():
    import signal
    import sys
    import threading

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    for explicit, limit in ((True, 128), (False, 8)):
        item = dict(kind="scalar", value=1) if explicit else boundary(65536)
        for moment, flush in (("c_call", False), ("c_return", False), ("c_return", True)):
            entered, resume = threading.Event(), threading.Event()

            class Stalled(tq.MemorySink):
                def write(self, records):
                    entered.set()
                    assert resume.wait(10)
                    super().write(records)

            sink = Stalled()
            with session(sink) as run:
                error = KeyboardInterrupt()
                fired = []

                def handler(signum, frame):
                    if flush:
                        run.flush()
                        assert entered.wait(10)
                    raise error

                def interrupt(frame, event, arg):
                    if (not fired and event == moment and arg.__name__ == "append"
                            and run._measurements is not None and arg.__self__ is run._measurements.pending):
                        fired.append(True)
                        signal.raise_signal(signum)

                if not explicit:
                    run.step()
                previous = sys.getprofile()
                old = signal.signal(signum, handler)
                caught = None
                try:
                    try:
                        sys.setprofile(interrupt)
                        run.record_measurement("μ", item, step=0 if explicit else None)
                    except KeyboardInterrupt as raised:
                        caught = raised
                    finally:
                        sys.setprofile(previous)
                        signal.signal(signum, old)
                    assert fired and caught is error
                    run.flush()
                    if moment == "c_return":
                        assert entered.wait(10)
                    for i in range(1, limit + 1):
                        if not explicit:
                            run.step()
                        run.record_measurement("μ", item, step=i if explicit else None)
                        if not explicit:
                            run.flush()
                    run.flush()
                finally:
                    resume.set()
            results = [read(r) for r in sink.records]
            assert not run.writer_error
            assert sum(len(r.entries) for r in results) == limit
            assert sum(len(r.omissions) + r.overflow for r in results) == int(moment == "c_return")
            assert sum(encoded(e) for r in results for e in r.entries) <= 512 * 1024
            if explicit:
                start = int(moment == "c_call")
                assert [r["step"] for r in sink.records if r["scalars"]] == list(range(start, limit + start))


def test_a_rejected_reservation_leaves_room_for_a_concurrent_sibling_before_fallback():
    import sys
    import threading

    for interrupt_at in (0, 1, 2):
        sink = tq.MemorySink()
        with session(sink) as run:
            for i in range(500):
                run.record_measurement("x", dict(kind="scalar", value=i))
            attempts = []
            error = KeyboardInterrupt()

            def interleave(frame, event, arg):
                if event == "return" and frame.f_code.co_name == "_reserve":
                    attempts.append(True)
                    if len(attempts) == 1:
                        worker = threading.Thread(target=run.record_measurement,
                                                  args=("last", dict(kind="scalar", value=9)))
                        worker.start()
                        worker.join(10)
                        assert not worker.is_alive()
                    if len(attempts) == interrupt_at:
                        raise error

            previous = sys.getprofile()
            caught = None
            try:
                sys.setprofile(interleave)
                run.record_measurement("map", boundary(50000))
            except KeyboardInterrupt as raised:
                caught = raised
            finally:
                sys.setprofile(previous)
            assert attempts and caught is (error if interrupt_at else None)
            for i in range(10 + bool(interrupt_at)):
                run.record_measurement("tail", dict(kind="scalar", value=i))
            run.step()
        result = read(sink.records[0])
        assert [e["name"] for e in result.entries] == ["x"] * 500 + ["last"] + ["tail"] * (10 + bool(interrupt_at))
        refusal = dict(name="map", reason="buffer_limit", source="plain")
        assert result.omissions == (() if interrupt_at else (refusal,))
        assert result.overflow == 0


def test_mixed_case_private_labels_are_refused_whole_in_capture_and_forged_reads():
    private = ("pId", "workerPId", "workerP_Id", "rawP-I-D", "sampleiD", "sample_iD", "rawSamPleID",
               "proMpt", "inputPRomPt", "hostnAme", "lastHoStName", "paTh", "checkpointPAtH",
               "uRl", "sourceUrL", "passWord", "userPAssword", "seCret", "lastSeCret")
    good = dict(kind="scalar", value=1, metadata=dict(process_id=4, mount_id=3, rapid=5,
                                                      pathfinder=1, sample_count=2, curl=3))

    def cases(key):
        facts = {key: 45299, "start_ns": 1, "end_ns": 2}
        yield key, dict(kind="scalar", value=45299)
        for field in ("entity", "source", "units", "population", "reduction", "cadence"):
            yield "bad", dict(kind="scalar", value=45299, **{field: key})
        for field in ("metadata", "dimensions"):
            yield "bad", dict(kind="scalar", value=1, **{field: facts})
        for kind in ("span", "event", "sample", "calls"):
            yield "bad", dict(kind=kind, value=[facts] if kind == "calls" else facts)
        yield "bad", {**vector(1), "axes": [key]}
        yield "bad", {**vector(1), "dtype": key}

    sink = tq.MemorySink()
    with session(sink) as run:
        for key in private:
            for name, entry in cases(key):
                run.record_measurement(name, entry)
        run.record_measurement("safe", good)
        run.step()
    row, = sink.records
    observed = read(row)
    safe = dict(name="safe", source="plain", version=1, **good)
    assert observed.entries == (safe,)
    assert "45299" not in json.dumps(row["measurements"])
    for key in private:
        assert key not in json.dumps(row["measurements"])
        forged = [dict({"name": name, "source": "plain", "version": 1}, **data) for name, data in cases(key)]
        packet = dict(row["measurements"], entries=forged + [safe], omissions=[])
        result = read(dict(row, measurements=packet))
        assert result.entries == (safe,) and result.state == "partial"
        assert result.omissions == ({"reason": "unreadable"},) * len(forged)
        assert key not in repr(result)


def test_refusal_provenance_never_substitutes_plain_for_an_unverified_source():
    calls = []

    class Colliding:
        def __hash__(self):
            calls.append("hash")
            return hash("source")

        def __eq__(self, other):
            calls.append("equality")
            return False

    bad = {"x" * 65: 1}
    valid = dict(kind="scalar", value=1)
    sample = dict(source="host", **valid)
    cases = (({**bad, **sample}, "host"), ({**sample, **bad}, "host"), ({**bad, **valid}, "plain"),
             ({Colliding(): 2, **sample}, "host"), ({Colliding(): 2, **valid}, None),
             ({**valid, **bad, "source": "private.local"}, None),
             ({**sample, **{f"k{i}": i for i in range(17)}}, None),
             (dict(source=Colliding(), **valid), None), (None, None))
    calls.clear()
    sink = tq.MemorySink()
    with session(sink) as run:
        for i, (entry, _) in enumerate(cases):
            run.record_measurement(f"bad{i}", entry)
        run.record_measurement("ok", sample)
        run.step()
    assert calls == []
    row, = sink.records
    result = read(row)
    assert result.entries == (dict(name="ok", version=1, **sample),)
    assert result.omissions == tuple(
        dict(name=f"bad{i}", reason="invalid", **({"source": source} if source else {}))
        for i, (_, source) in enumerate(cases)
    )
    assert "private.local" not in json.dumps(row["measurements"])


def test_an_impossible_claim_cannot_displace_a_smaller_sibling_while_being_declined():
    import sys
    import threading

    for training_limit in (True, False):
        for threaded in (False, True):
            sink = tq.MemorySink()
            with session(sink) as run:
                if training_limit:
                    run.record_measurement("first", boundary(64000))
                    run.record_measurement("second", boundary(64000))
                else:
                    for i in range(500):
                        run.record_measurement("x", dict(kind="scalar", value=i))

                def sibling():
                    run.record_measurement("last", dict(kind="scalar", value=9))

                def interleave(frame, event, arg):
                    if sent:
                        return
                    if ((event == "call" and frame.f_code.co_name == "_refund")
                            or (event == "return" and frame.f_code.co_name == "_reserve")):
                        sent.append(True)
                        if threaded:
                            worker = threading.Thread(target=sibling)
                            worker.start()
                            worker.join(10)
                            assert not worker.is_alive()
                        else:
                            sibling()

                previous = sys.getprofile()
                for _ in range(4):
                    sent = []
                    try:
                        sys.setprofile(interleave)
                        run.record_measurement("map", boundary(50000))
                    finally:
                        sys.setprofile(previous)
                    assert sent
                run.step()
            result = read(sink.records[0])
            prefix = ["first"] if training_limit else ["x"] * 500
            omitted = [("second", "byte_limit")] if training_limit else []
            assert [e["name"] for e in result.entries] == prefix + ["last"] * 4
            assert [(e["name"], e["reason"]) for e in result.omissions] == omitted + [("map", "buffer_limit")] * 4
            assert result.overflow == 0


def test_two_competing_claims_that_fit_individually_cannot_overbook_either_budget():
    import sys
    import threading

    for training_limit in (True, False):
        sink = tq.MemorySink()
        with session(sink) as run:
            if training_limit:
                run.record_measurement("first", boundary(40000))
            else:
                for i in range(114):
                    run.record_measurement("score", dict(kind="scalar", value=i), step=i)

            item = boundary(50000)
            entered = []

            def compete(frame, event, arg):
                if not entered and event == "return" and frame.f_code.co_name == "_fits":
                    entered.append(True)
                    worker = threading.Thread(target=run.record_measurement, args=("winner", item))
                    worker.start()
                    worker.join(10)
                    assert not worker.is_alive()

            previous = sys.getprofile()
            try:
                sys.setprofile(compete)
                run.record_measurement("second", item)
            finally:
                sys.setprofile(previous)
            assert entered
            run.record_measurement("last", dict(kind="scalar", value=1))
            run.step()
        training, *scalars = map(read, sink.records)
        expected = ["first", "last"] if training_limit else ["winner", "last"]
        assert [e["name"] for e in training.entries] == expected
        omitted = [("winner", "byte_limit")] if training_limit else []
        assert [(e["name"], e["reason"]) for e in training.omissions] == omitted + [("second", "buffer_limit")]
        assert training.overflow == 0
        assert [e["value"] for r in scalars for e in r.entries] == ([] if training_limit else list(range(114)))
