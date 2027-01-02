"""Descriptive context travels with the same observations as a plain optimizer step."""

import pytest
import torch
from torch import nn

import tensorquill as tq


def test_observed_gradient_boundary_is_distinct_from_a_manual_read_and_skip():
    model = nn.ModuleList([nn.Linear(2, 3, bias=False) for _ in range(3)])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    facts = {name: dict(adapter="north", factor="b", role="query", scale=2.0)
             for name, _ in model.named_parameters()}
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, diagnostics={"budget": 100, "warmup": 5, "factors": facts},
                 grads=True, every=8) as session:
        facts["0.weight"]["scale"] = 0
        for manual in (False, True):
            optimizer.zero_grad(set_to_none=True)
            for i, layer in enumerate(model):
                layer(torch.full((2,), float(i + 1))).sum().backward()
            if manual:
                session.record_grads()
            optimizer.step()
    first, second = [row["diagnostic_context"] for row in sink.records]
    assert first["timing"] == "optimizer_pre" and second["timing"] is None
    assert first["outcome"] == second["outcome"] == "applied"
    assert first["budget"] == 100 and first["warmup"] == 5
    assert first["factors"]["0.weight"] == dict(adapter="north", factor="b", role="query",
                                                shape=[3, 2], scale=2., trainable=True)
    with tq.init(model, sink=sink, auto_step=False, diagnostics={"canary": [1, 4]}) as session:
        session.step(skipped=True)
        session.step()
    skipped, unknown = [row["diagnostic_context"] for row in sink.records[-2:]]
    assert skipped["outcome"] == "skipped" and skipped["canary"] == [1, 4]
    assert unknown["outcome"] is None and unknown["timing"] is None
    with pytest.raises(ValueError):
        tq.init(model, sink=sink, diagnostics={"budget": True})


def test_optimizer_factor_labels_reject_private_input_and_require_unambiguous_mapping():
    model = nn.Linear(3, 2, bias=False)
    for bad in ({"factors": {"weight": dict(adapter="prompt", role="query", factor="a")}},
                {"routers": {"a": ["weight"], "b": ["weight"]}},
                {"canary": [2, 2]}, {"samples": ["prompt"]}):
        with pytest.raises(ValueError):
            tq.init(model, sink=tq.MemorySink(), diagnostics=bad)


def test_context_replay_rejects_forged_timing_shapes_and_unbounded_names():
    from tensorquill.capture_context import checked

    model = nn.Linear(2, 1, bias=False)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, diagnostics={
            "factors": {"weight": dict(adapter="base", role="gate", factor="b")}}) as session:
        session.step()
    raw = sink.records[0]["diagnostic_context"]
    assert checked(raw)["factors"]["weight"]["scale"] is None
    factor = raw["factors"]["weight"]
    for bad in (dict(raw, timing="unspecified"), dict(raw, v=True), dict(raw, outcome=True),
                dict(raw, factors={"secret.prompt": factor}), dict(raw, factors={"weight": dict(factor, shape=[1])}),
                dict(raw, routers={"gate": ["weight"] * 100}), dict(raw, extra="secret")):
        assert checked(bad) is None


def test_descriptive_context_survives_replay_and_output_pages_without_changing_judgments(tmp_path):
    import json

    from tensorquill import evidence_report, offline
    from tensorquill.evidence import RankJudge, build_evidence, incident_summary
    from tensorquill.judge import report_from_evidence
    from tensorquill.mcp_source import Source
    from test_mcp_outputs import listed, read, selection

    model = nn.ModuleList([nn.Linear(1, 2, bias=False) for _ in range(4)])
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    factors = {name: dict(adapter="north", factor="b", role="query", scale=2.)
               for name, _ in model.named_parameters()}
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, run_id="train", layers=(), grads=True,
                 diagnostics={"canary": [0, 3], "factors": factors}) as session:
        for loss in (3., 9., 4.):
            opt.zero_grad(set_to_none=True)
            for layer, scale in zip(model, (0.01, 1., 1., 30.), strict=True):
                layer(torch.tensor([scale])).sum().backward()
            session.record_training_loss(loss)
            opt.step()
    rows = sink.records
    plain = build_evidence([{k: v for k, v in row.items() if k != "diagnostic_context"} for row in rows])
    incremental = RankJudge()
    for row in rows:
        incremental.feed([row])
    evidence = build_evidence(rows)
    assert incremental.evidence() == evidence
    value = evidence.pop("training_diagnostics")
    assert evidence == plain
    assert value["early"]["loss"]["change"] == -5
    assert value["early"]["outcome_checked"] == 3
    readings = {item["name"]: item for item in value["gradients"]["factors"]}
    assert readings["0.weight"]["relative"] == pytest.approx(0.01)
    expected = incremental.evidence()
    assert "0.weight" in incident_summary(expected)
    report = report_from_evidence(expected, attempt=session.attempt, last_step=2, steps=3, rebuilds=0)
    assert report["training_diagnostics"] == value
    path = tmp_path / "train.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    source = Source(path)
    item, = read(source, selection(listed(source, q="training_diagnostics"), "training_diagnostics"))["items"]
    assert item["payload"] == value
    sealed, _ = evidence_report._rank_file_report(path, generated_at_utc="2027-01-01T00:00:00Z")
    selected = offline.Occurrence("train", sealed["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", session.attempt, 0, 2, "parts"),))
    exported = offline.export_summary(json.dumps(sealed).encode(), occurrence=selected)
    captured, = offline.read_summary(exported, selected=selected)["payload"]["capture"]
    assert captured["training_diagnostics"] == value


def test_completed_optimizer_signal_agrees_with_batch_and_clip_counts_but_cannot_clear_a_refusal():
    from tensorquill import build_evidence
    from tensorquill.evidence_clipping import clipping_update

    model = nn.Linear(1, 1)
    opt = torch.optim.AdamW(model.parameters())
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, diagnostics={"budget": 5}, batch_plan={}, clip_details=True):
        model(torch.ones(1)).sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        opt.step()
    row, = sink.records
    view = build_evidence(sink.records)
    assert view["training_diagnostics"]["early"]["outcome_checked"] == 1
    assert view["batch_plan"]["updates"]["applied"] == 1
    assert clipping_update(row).application == "applied"
    refused = dict(row, step_skipped_not_read="unknown")
    assert clipping_update(refused).application == "unknown"
    assert build_evidence([refused])["batch_plan"]["updates"]["unknown"] == 1


def test_parameter_peers_follow_actual_adapter_scaling_without_rewriting_prior_updates():
    peft = pytest.importorskip("peft", reason="peft is not installed")

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.query = nn.Linear(2, 2)

        def forward(self, x):
            return self.query(x)

    model = torch.nn.Sequential(Block(), Block(), Block())
    peft.inject_adapter_in_model(peft.LoraConfig(r=1, lora_alpha=2, target_modules=["query"]), model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, layers=(), grads=True, diagnostics={}) as session:
        for scale in (1, 3, 1):
            model[0].query.set_scale("default", scale)
            optimizer.zero_grad()
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()
        session.flush()
    name = "0.query.lora_B.default.weight"
    factors = [r["diagnostic_context"]["factors"] for r in sink.records]
    assert [fs[name]["scale"] for fs in factors] == [2, 6, 2]
    for end, peers in ((1, 2), (2, 0), (3, 2)):
        group = tq.build_evidence(sink.records[:end])["training_diagnostics"]["gradients"]
        current = next(row for row in group["factors"] if row["name"] == name)
        assert current["peers"] == peers


def test_a_retry_with_a_manual_gradient_read_cannot_inherit_the_failed_pre_hook():
    class FailsOnce(torch.optim.SGD):
        def step(self, closure=None):
            if not hasattr(self, "failed"):
                self.failed = True
                raise RuntimeError("retry")
            return super().step(closure)

    model = nn.Linear(2, 1, bias=False)
    optimizer = FailsOnce(model.parameters(), lr=0.1)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, layers=(), grads=True, diagnostics={"numerical_health": {}}) as session:
        model.weight.grad = torch.zeros_like(model.weight)
        with pytest.raises(RuntimeError, match="retry"):
            optimizer.step()
        session.record_grads()
        model.weight.grad.fill_(1)
        optimizer.step()
    row, = sink.records
    assert row["diagnostic_context"]["timing"] is None
    assert not tq.build_evidence([row])["numerical_health"]["streaks"]


def test_an_alarm_while_reading_host_factor_scales_reaches_the_optimizer_caller(monkeypatch):
    import signal

    from tensorquill.readers import peft as reader

    peft = pytest.importorskip("peft", reason="peft is not installed")
    model = nn.Sequential(nn.Linear(2, 2))
    peft.inject_adapter_in_model(peft.LoraConfig(r=1, lora_alpha=2, target_modules=["0"]), model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    alarm = TimeoutError("job deadline")

    def handler(signum, frame):
        raise alarm

    previous = signal.signal(signal.SIGUSR1, handler)
    try:
        with tq.init(model, sink=tq.MemorySink(), layers=(), grads=True, diagnostics={}):
            model(torch.ones(1, 2)).sum().backward()
            monkeypatch.setattr(reader, "_factor_scale", lambda *_: signal.raise_signal(signal.SIGUSR1))
            with pytest.raises(TimeoutError) as raised:
                optimizer.step()
            assert raised.value is alarm
    finally:
        signal.signal(signal.SIGUSR1, previous)
