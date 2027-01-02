"""Original training calls and optimizer arithmetic under explicit host contracts."""

import copy
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

import tensorquill as tq


def _read(record):
    from tensorquill import evidence_integrity

    value = evidence_integrity.integrity(record)
    assert value is not None and evidence_integrity.checked_integrity(value) == value
    return value


def _run(batches):
    root = nn.Linear(2, 1)
    sink = tq.MemorySink()
    optimizer = torch.optim.SGD(root.parameters(), lr=0.01)
    with tq.init(root, sink=sink, diagnostics={"integrity": True}) as session:
        for batch in batches:
            with session.training_forward(**batch):
                result = root(torch.ones(1, 2))
            result.sum().backward()
        optimizer.step()
    return sink.records[0]


def test_length_checks_compare_matching_units_and_stages_per_original_microbatch():
    document = ("document", "model_input")
    prompt = ("prompt", "before_truncation")
    row = _run([
        dict(limit=(*document, 4), lengths=(*document, [4, 4])),
        dict(limit=(*document, 4), lengths=(*document, [4, 5])),
        dict(limit=(*document, 4), lengths=("packed_row", "model_input", [8])),
        dict(limit=(*prompt, 4), lengths=("prompt", "after_truncation", [4])),
    ])
    value = _read(row)
    assert value["sequence"] == [
        dict(microbatch=i, unit="document", stage="model_input", limit=4, maximum=4+i, over=i, count=2)
        for i in range(2)
    ]
    assert value["not_checked"]["sequence"] == "incompatible"


def test_only_independent_padding_and_verified_key_visibility_prove_exposure():
    row = _run([
        dict(padding=[True, False, False], attention=("binary", [1, 1, 1])),
        dict(padding=[False, False, True], attention=("additive", [0., 0., -float("inf")])),
        dict(padding=[False, False], attention=("binary", [1, 1])),
        dict(padding=[True, False], attention=("fused", [1, 1])),
        dict(attention=("binary", [1, 1])),
    ])
    value = _read(row)
    assert value["padding"] == [
        dict(microbatch=0, convention="binary", padded=1, visible=1),
        dict(microbatch=1, convention="additive", padded=1, visible=0),
        dict(microbatch=2, convention="binary", padded=0, visible=0),
    ]
    assert value["not_checked"]["padding"] == "unsupported"
    assert "attention" not in str(row["integrity"])


def test_training_intent_excludes_validation_failed_forwards_replay_and_frozen_child():
    root = nn.Sequential(nn.Linear(2, 2), nn.Sigmoid())
    root[0].eval()
    optimizer = torch.optim.SGD(root.parameters(), lr=.01)
    sink = tq.MemorySink()
    with tq.init(root, sink=sink, diagnostics={"integrity": True}) as session:
        calls = []

        def forward(x):
            with session.training_forward():
                result = root(x)
            calls.append(root.training)
            return result

        with set_checkpoint_early_stop(False):
            checkpoint(forward, torch.ones(1, 2), use_reentrant=False).sum().backward()
        assert calls == [True, True]
        root.eval()
        with session.phase("eval"):
            forward(torch.ones(1, 2))
        with pytest.raises(RuntimeError):
            forward(torch.ones(1, 3))
        forward(torch.ones(1, 2)).sum().backward()
        optimizer.step()
    assert _read(sink.records[0])["mode"] == dict(eligible=2, unexpected=1, first=1)


def test_group_rates_compare_before_schedule_advance_across_skip_restore_and_short_tail():
    root = nn.Linear(2, 1)
    optimizer = torch.optim.SGD([dict(params=[root.weight], lr=.02), dict(params=[root.bias], lr=.04)])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: (1 + i) / 4)
    scaler = torch.amp.GradScaler("cpu")
    sink = tq.MemorySink()
    with tq.init(root, sink=sink, scaler=scaler, diagnostics={"integrity": True}) as session:
        for step, count in enumerate((2, 2, 1)):
            optimizer.zero_grad()
            for _ in range(count):
                with session.training_forward():
                    loss = root(torch.ones(1, 2)).sum()
                scaler.scale(loss).backward()
            if step == 1:
                root.weight.grad.fill_(float("inf"))
            advances = int(step > 0)
            session.record_schedule(advances, [.005*(1+advances), .01*(1+advances)+1e-7], atol=1e-6)
            if step == 2:
                optimizer.param_groups[0]["lr"] = .015
            scaler.step(optimizer)
            scaler.update()
            if step != 1:
                scheduler.step()
    first, skipped, last = map(_read, sink.records)
    assert [r["mismatch"] for r in first["schedule"]] == [False, False]
    assert skipped["schedule"] == [] and skipped["not_checked"]["schedule"] == "skipped"
    assert last["mode"]["eligible"] == 1
    assert [(r["group"], r["advances"], r["observed"], r["mismatch"]) for r in last["schedule"]] == [
        (0, 1, .015, True), (1, 1, .02, False)]
    restored = tq.MemorySink()
    with tq.init(root, sink=restored, start_step=9, diagnostics={"integrity": True}) as session:
        root(torch.ones(1, 2)).sum().backward()
        session.record_schedule(2, [.015, .03], atol=0.)
        optimizer.step()
    assert [r["advances"] for r in _read(restored.records[0])["schedule"]] == [2, 2]
    assert scheduler.last_epoch == 2


class _Reduced(torch.optim.Optimizer):
    """An optimizer that actually computes both moment coefficients in BF16."""

    def __init__(self, model, session):
        super().__init__(model.parameters(), dict(lr=.01, betas=(.9, .999)))
        self.session = session

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        configured = group["betas"][1]
        beta = torch.tensor(configured, dtype=torch.bfloat16)
        complement = 1 - beta
        self.session.record_adam(0, configured=configured, arithmetic="bf16", effective=float(beta),
                                 complement=float(complement), complement_from="effective")
        for p in group["params"]:
            state = self.state[p]["exp_avg_sq"] = torch.zeros_like(p)
            state.mul_(beta).add_(complement * p.grad.square())


def _adam(factory):
    root = nn.Linear(2, 1, dtype=torch.bfloat16)
    sink = tq.MemorySink()
    with tq.init(root, sink=sink, diagnostics={"integrity": True}) as session:
        optimizer = factory(root, session)
        root(torch.ones(1, 2, dtype=torch.bfloat16)).sum().backward()
        optimizer.step()
    return _read(sink.records[0]), optimizer.state[root.weight]["exp_avg_sq"]


def test_real_second_moment_coefficients_and_independently_formed_complement():
    low, state = _adam(_Reduced)
    assert state.count_nonzero() == 0
    assert low["adam"] == [dict(group=0, configured=.999, arithmetic="bf16", effective=1.,
                                complement=0., complement_from="effective", rounded=True, source="declared")]
    for opt, foreach in ((torch.optim.Adam, False), (torch.optim.AdamW, True)):
        normal, state = _adam(lambda m, _: opt(m.parameters(), foreach=foreach))
        assert state.dtype == torch.bfloat16 and (state > 0).all()
        assert normal["adam"] == [dict(group=0, configured=.999, arithmetic="fp32",
                                       effective=float(torch.tensor(.999)), complement=float(torch.tensor(.001)),
                                       complement_from="configured", rounded=False, source="optimizer")]
    tiny = 2.**-26
    near, state = _adam(lambda m, _: torch.optim.Adam(m.parameters(), betas=(.9, 1-tiny)))
    assert near["adam"][0]["rounded"] and near["adam"][0]["complement"] == tiny and (state == tiny).all()
    fused, _ = _adam(lambda m, _: torch.optim.Adam(m.parameters(), fused=True))
    assert fused["adam"] == [] and fused["not_checked"]["adam"] == "unsupported"


def test_running_accelerator_and_plain_loop_agree_on_all_five_measurements():
    accelerate = pytest.importorskip("accelerate")
    from tensorquill.integrations.accelerator import watch_accelerator

    def train(accelerator):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=.02)
        if accelerator:
            model, optimizer = accelerator.prepare(model, optimizer)
        sink = tq.MemorySink()
        with tq.init(model, sink=sink, diagnostics={"integrity": True}) as session:
            if accelerator:
                watch_accelerator(session, accelerator=accelerator, count_microbatches=True)
            x = torch.tensor([[5., 5.]])  # real EOS and right pad use the same id
            for i in range(2):
                model.train(i == 0)
                keys = [1, i]
                with session.training_forward(limit=("document", "model_input", 1),
                                              lengths=("document", "model_input", [1]),
                                              padding=[False, True], attention=("binary", keys)):
                    loss = model(x * torch.tensor(keys)).sum()
                if accelerator:
                    accelerator.backward(loss)
                else:
                    loss.backward()
                session.record_schedule(i, [.02 if not i else .03], atol=0.)
                optimizer.step()
                optimizer.zero_grad()
        return list(map(_read, sink.records))

    plain = train(None)
    observed = train(accelerate.Accelerator(cpu=True, gradient_accumulation_steps=1))
    assert len(observed) == 2 and observed == plain
    assert observed[1]["not_checked"] == {}
    assert observed[1]["mode"]["first"] == 0 and observed[1]["padding"][0]["visible"] == 1
    assert observed[1]["schedule"][0]["mismatch"]


def test_compiled_training_outputs_gradients_and_rng_match_with_capture_disabled():
    def train(enabled):
        torch.compiler.reset()
        torch.manual_seed(16)
        root = nn.Sequential(nn.Linear(2, 4), nn.Dropout())
        sink = tq.MemorySink()
        optimizer = torch.optim.SGD(root.parameters(), lr=.01)
        with tq.init(root, enabled=enabled, sink=sink, diagnostics={"integrity": True}) as session:
            call = torch.compile(root, fullgraph=True, backend="eager")
            with session.training_forward(attention=("binary", torch.ones(2)), padding=[False, True]):
                output = call(torch.ones(1, 2))
            output.sum().backward()
            session.record_schedule(0, [.01], atol=0.)
            optimizer.step()
        return [output, root[0].weight.grad, root[0].weight, torch.get_rng_state()], sink.records

    expected, empty = train(False)
    actual, rows = train(True)
    assert not empty and all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    value = _read(rows[0])
    assert value["mode"]["eligible"] == 1 and value["not_checked"]["padding"] == "unsupported"


def test_captured_mode_is_the_mode_on_entry_and_failed_optimizer_attempts_do_not_leak():
    root = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(root.parameters(), lr=.02)
    sink = tq.MemorySink()
    with tq.init(root, sink=sink, diagnostics={"integrity": True}) as session:
        with session.training_forward():
            root(torch.ones(1, 2)).sum().backward()
        session.record_schedule(0, [.03], atol=0.)
        with pytest.raises(RuntimeError, match="retry"):
            optimizer.step(lambda: (_ for _ in ()).throw(RuntimeError("retry")))
        marker = session.training_forward()
        root.eval()
        with marker:
            root(torch.ones(1, 2)).sum().backward()
        session.record_schedule(0, [.02], atol=0.)
        optimizer.step()
    assert len(sink.records) == 1
    observed = _read(sink.records[0])
    assert observed["mode"] == dict(eligible=1, unexpected=1, first=0)
    assert not observed["schedule"][0]["mismatch"]


def test_independent_concurrent_runs_and_bounded_partial_evidence():
    def run(count):
        return _read(_run([dict(padding=[True], attention=("binary", [int(count > 1)]))] * count))

    with ThreadPoolExecutor(max_workers=2) as pool:
        small, large = pool.map(run, (1, 34))
    assert small["mode"]["eligible"] == 1 and small["padding"][0]["visible"] == 0
    assert large["mode"]["eligible"] == len(large["padding"]) == 32
    assert large["padding"][0]["visible"] == 1 and large["not_checked"]["mode"] == "capture_limit"


def test_reject_untrusted_claims_without_losing_independent_observations():
    from tensorquill import evidence_integrity as reader
    from tensorquill.flight import record_to_row, row_to_record

    row = _run([dict(limit=("document", "model_input", 2), lengths=("document", "model_input", [3]),
                     padding=[False, True], attention=("binary", [1, 0]))])
    value = _read(row)
    assert _read(row_to_record(record_to_row(row))) == value
    assert reader.integrity({"step": 1}) is None and reader.integrity(dict(row, seq=1)) is None
    for family, field, forged in (("sequence", "over", 0), ("padding", "visible", 2),
                                  ("mode", "first", 0), ("mode", "eligible", True),
                                  ("sequence", "prompt", "private"), ("not_checked", "schedule", "private")):
        bad = copy.deepcopy(value)
        target = bad[family]
        (target[0] if isinstance(target, list) else target)[field] = forged
        assert reader.checked_integrity(bad) is None
        assert set(_read(dict(row, integrity=bad))["not_checked"].values()) == {"invalid"}
    assert reader.integrity(dict(row, schema_version=2, record="scalars")) is None
    conflict = _read(dict(row, microbatches=2))
    assert conflict["mode"] is None and conflict["not_checked"]["mode"] == "conflict"


def test_a_changed_or_unobserved_rate_does_not_establish_schedule_agreement():
    root = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(root.parameters(), lr=.02)
    sink = tq.MemorySink()
    with tq.init(root, sink=sink, diagnostics={"integrity": True}) as session:
        for call in range(3):
            root(torch.ones(1, 2)).sum().backward()
            session.record_schedule(0, [.02], atol=0.)
            if call == 1:
                session.record_schedule(1, [.01], atol=0.)
            if call == 2:
                optimizer.register_step_pre_hook(lambda opt, *_: opt.param_groups[0].update(lr=.03))
            optimizer.step()
    first, repeated, changed = sink.records
    value = _read(first)
    assert value["schedule"] and value["adam"]
    assert _read(dict(first, lr=[.03]))["not_checked"]["schedule"] == "conflict"
    assert _read(repeated)["not_checked"]["schedule"] == "conflict"
    assert _read(changed)["schedule"] == [] and _read(changed)["adam"] == []
    for marker in (dict(step_skipped_not_read="unavailable"), dict(step_skipped_by="caller"),
                   dict(step_skipped=False, scaler_applied=True), dict(capture_stopped=True)):
        unknown = _read(dict(first, **marker))
        assert unknown["adam"] == [] and unknown["not_checked"]["schedule"] == "unknown_outcome"
    for section, field, bad in (("adam", "rounded", True), ("adam", "complement", 0.),
                                ("schedule", "mismatch", True), ("schedule", "group", 2)):
        forged = copy.deepcopy(first)
        forged["integrity"][section][0][field] = bad
        assert _read(forged)["not_checked"][section] == "invalid"


def test_only_an_optimizer_that_consumes_group_rates_can_establish_their_use():
    class NoOp(torch.optim.Optimizer):
        def step(self):
            pass

    model = nn.Linear(2, 1)
    optimizer = NoOp(model.parameters(), dict(lr=.1))
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, diagnostics={"integrity": True}) as session:
        model(torch.ones(1, 2)).sum().backward()
        session.record_schedule(0, [.1], atol=0.)
        optimizer.step()
    reading = _read(sink.records[0])
    assert reading["schedule"] == [] and reading["not_checked"]["schedule"] == "unsupported"


def test_real_collator_observes_only_the_padded_eos_and_never_infers_packed_keys():
    pytest.importorskip("trl")
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    examples = [{"input_ids": [4, 7]}, {"input_ids": [7]}]
    lengths = [len(example["input_ids"]) for example in examples]
    collate = DataCollatorForLanguageModeling(pad_token_id=7)
    ordinary = collate(examples)
    keys = ordinary["attention_mask"].flatten().tolist()
    packed = collate([{"input_ids": [4, 7, 7], "seq_lengths": lengths}])
    assert "attention_mask" not in packed
    metadata = dict(limit=("document", "model_input", 2), lengths=("document", "model_input", lengths))
    padding = [offset >= n for n in lengths for offset in range(2)]
    value = _read(_run([
        dict(metadata, padding=padding, attention=("binary", keys)),
        dict(metadata, padding=padding, attention=("binary", [1] * 4)),
        dict(metadata, padding=[False] * 3),
    ]))
    assert [item["over"] for item in value["sequence"]] == [0, 0, 0]
    assert [(item["padded"], item["visible"]) for item in value["padding"]] == [(1, 0), (1, 1)]
    assert value["not_checked"]["padding"] == "missing"


@pytest.mark.parametrize("place", ["mask", "entry", "schedule", "before", "owned", "after"])
def test_job_timeout_interrupts_integrity_capture_and_the_retry_is_recorded(place, monkeypatch):
    import signal

    from tensorquill import capture_integrity, evidence_integrity
    from tensorquill.readers import adam

    def interrupt(*args):
        signal.raise_signal(signal.SIGUSR1)

    alarm = TimeoutError("job deadline")

    def handler(signum, frame):
        raise alarm

    model = nn.Linear(2, 1)
    sink = tq.MemorySink()
    previous = signal.signal(signal.SIGUSR1, handler)
    try:
        with tq.init(model, sink=sink, diagnostics={"integrity": True}) as session:
            opt = _Reduced(model, session) if place == "owned" else torch.optim.Adam(model.parameters(), lr=.01)
            with monkeypatch.context() as patch, pytest.raises(TimeoutError) as raised:
                if place in ("mask", "entry"):
                    if place == "mask":
                        patch.setattr(capture_integrity, "_padding", interrupt)
                    marker = session.training_forward(padding=[True], attention=("binary", [1]))
                    if place == "entry":
                        patch.setattr(capture_integrity, "_active", interrupt)
                    with marker:
                        model(torch.ones(1, 2))
                elif place == "schedule":
                    patch.setattr(evidence_integrity, "number", interrupt)
                    session.record_schedule(0, [.01], atol=0.)
                else:
                    model(torch.ones(1, 2)).sum().backward()
                    session.record_schedule(0, [.01], atol=0.)
                    owner, name = {"before": (adam, "rate"), "owned": (evidence_integrity, "coefficients"),
                                   "after": (adam, "arithmetic")}[place]
                    patch.setattr(owner, name, interrupt)
                    opt.step()
            assert raised.value is alarm
            opt.zero_grad()
            with session.training_forward():
                model(torch.ones(1, 2)).sum().backward()
            session.record_schedule(0, [.01], atol=0.)
            opt.step()
    finally:
        signal.signal(signal.SIGUSR1, previous)
    row, = sink.records
    value = _read(row)
    assert row["step"] == 0 and value["mode"]["eligible"] == 1 and value["adam"]
