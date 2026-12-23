"""CPU contracts for the SFT launcher. Run _llamafactory_sft_run.py separately for the pinned stack."""

import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
import warnings

import pytest
import torch

import tensorquill as tq
from tensorquill.evidence import RankJudge, resolve_attempts

SDK = Path(__file__).resolve().parents[1]
LAUNCHER = SDK / "examples" / "llamafactory_sft.py"
PLAN = dict(microbatches=2, rows=2, updates=5, tail="flush", scope="rank")
FAULTS = {2: "nan", 5: "inf", 6: "-inf"}
TRAINER = "llamafactory.train.sft.trainer.CustomSeq2SeqTrainer"
BUILTINS = ["DefaultFlowCallback", "LogCallback", "ReporterCallback", "PrinterCallback"]
ENABLED = [BUILTINS[0], "TensorQuillCallback", *BUILTINS[1:]]


def test_import_without_llamafactory_packages():
    code = """
import runpy, sys
for name in ('transformers', 'accelerate', 'peft', 'datasets', 'trl', 'llamafactory', 'torch'):
    sys.modules[name] = None
import tensorquill
runpy.run_path(sys.argv[1])
"""
    subprocess.run([sys.executable, "-B", "-c", code, LAUNCHER], check=True,
                   env=dict(os.environ, PYTHONPATH=str(SDK / "src")))


def launcher(monkeypatch, *, fail=False):
    calls, closed = [], []
    error = RuntimeError("training interrupted")

    class TensorQuillCallback:
        def __init__(self, **kwargs):
            self.options = kwargs

        def close(self):
            closed.append(self)
            if fail:
                raise ValueError("observer failed")

    def run_exp(*, callbacks):
        callback, = callbacks
        calls.append(callback)
        callbacks.extend(BUILTINS[1:3])
        if fail:
            raise error

    monkeypatch.setitem(sys.modules, "llamafactory.train.tuner", SimpleNamespace(run_exp=run_exp))
    monkeypatch.setitem(sys.modules, "tensorquill.integrations.huggingface",
                        SimpleNamespace(TensorQuillCallback=TensorQuillCallback))
    monkeypatch.setenv("TQ_RECIPE_RUN_ID", "sft")
    return runpy.run_path(str(LAUNCHER))["main"], calls, closed, error


def test_callback_reaches_sft_trainer_once(monkeypatch):
    main, calls, closed, _ = launcher(monkeypatch)
    main()
    main()
    assert calls == closed and len(set(calls)) == 2
    assert calls[0].options == dict(run_id="sft", batch_stats=True, shift_labels=True, metrics=True)


def steps(rows):
    return [r for r in rows if r.get("seq") is None]


def check_capture(trace, rows, previous, start=0, stop=5):
    fresh = [r for r in rows if r["attempt"] not in previous]
    assert steps(fresh), "training completed without a new capture attempt"
    assert len({r["attempt"] for r in fresh}) == 1
    assert [r["step"] for r in steps(fresh)] == list(range(start, stop))
    assert trace["trainer"] == TRAINER and trace["callbacks"] == ENABLED
    return fresh


@pytest.mark.parametrize("stale", [False, True])
def test_dropped_callback_is_rejected(stale):
    old = [{"attempt": 1, "step": i} for i in range(5)] if stale else []
    with pytest.raises(AssertionError, match="without a new capture attempt"):
        check_capture(dict(trainer=TRAINER, callbacks=BUILTINS), old, {1})


def test_contract_rejects_trace():
    rows = [{"attempt": 2, "step": i} for i in range(5)]
    trace = dict(trainer=TRAINER, callbacks=ENABLED)
    assert check_capture(trace, rows, {1}) == rows
    for change in (dict(trainer="OtherTrainer"), dict(callbacks=BUILTINS),
                   dict(callbacks=ENABLED * 2), dict(callbacks=ENABLED[::-1])):
        with pytest.raises(AssertionError):
            check_capture({**trace, **change}, rows, {1})
    for broken in (rows[:-1], rows + rows[-1:], rows[::-1], [*rows[:-1], dict(rows[-1], attempt=3)]):
        with pytest.raises(AssertionError):
            check_capture(trace, broken, {1})


def example(index, length):
    first = 4 + index * 32 + (17 if length == 13 else 0)
    ids = list(range(first, first + length))
    return ids, [-100] * 4 + ids[4:]


def inputs(index, packed):
    if not packed:
        ids, labels = example(index, 8)
        return dict(input_ids=torch.tensor([ids]), labels=torch.tensor([labels]),
                    attention_mask=torch.ones((1, 8), dtype=torch.long))
    a, x = example(9 - index, 17)
    b, y = example(9 - index, 13)
    mask = torch.full((1, 1, 32, 32), torch.finfo(torch.float32).min)
    for start, stop in ((0, 17), (17, 30)):
        mask[0, 0, start:stop, start:stop].triu_(1)
    return dict(input_ids=torch.tensor([a + b + [0, 0]]), labels=torch.tensor([x + y + [-100, -100]]),
                position_ids=torch.tensor([list(range(17)) + list(range(13)) + [0, 0]]), attention_mask=mask)


def check_inputs(batch, index, packed):
    for key, expected in inputs(index, packed).items():
        actual = batch[key]
        if key == "attention_mask" and packed:
            assert actual.shape == (1, 1, 32, 32)
            assert torch.equal(actual == 0, expected == 0)
            assert (actual[expected != 0] == torch.finfo(actual.dtype).min).all()
        else:
            assert actual.dtype == expected.dtype and torch.equal(actual, expected)


def check_terms(train, terms):
    assert len(terms) == 2 * len(train)
    for row, a, b in zip(train, terms[::2], terms[1::2], strict=True):
        total = a + b
        value = total.item() if total.isfinite() else str(total.item())
        assert tq.training_loss(row) == dict(name="train/loss", contributions=2, value=value)
        assert row["scalars"]["train/loss"] == value


def check_counts(rows, *, packed=False, informed=False, missing=False):
    train = steps(rows)
    assert train[0]["batch_plan"]["plan"] == PLAN
    for r in train:
        i = 2 * r["step"]
        if missing and i == 2:
            assert r["microbatches"] == 2 and r["microbatches_noted"] == 1
            group, = r["batch_units"]["groups"]
            assert group["n"] == group["rows"] == group["indices"] == 1
            assert r["data"]["loss_tokens"] == 4
            continue
        group, = r["batch_units"]["groups"]
        assert r["microbatches"] == group["n"] == group["rows"] == group["indices"] == 2
        assert group["examples"] == (4 if informed else None)
        data = r["data"]
        assert data["train_batches"] == data["batches_counted"] == 2
        assert data["batch_hash"] == tq.batch_hash([i], [i + 1])
        assert data["label_convention"] == "causal_lm_shifted"
        counts = tuple(data[k] for k in ("input_tokens", "non_pad_tokens", "pad_tokens", "loss_tokens"))
        assert counts == ((64, 60, 4, 44) if packed else (16, 16, 0, 8))
        assert [b["loss_tokens"] for b in data["microbatches"]] == ([22, 22] if packed else [4, 4])
        assert ("packed" in data) == informed
    if missing:
        plan = tq.build_evidence(rows)["batch_plan"]
        for key in ("units", "grouping"):
            assert plan["categories"][key] == dict(state="unavailable", compared=4, not_checked=["batch_counts_disagree"])
        assert (plan["observed"]["rows"], plan["observed"]["microbatches"]) == (9, 10)


def replay(rows):
    evidence = tq.build_evidence(rows)
    for end in range(1, len(rows) + 1):
        judge = RankJudge()
        prefix = rows[:end]
        assert judge.feed_all(lambda: (prefix[i:i+3] for i in range(0, end, 3))) == "ok"
        assert judge.evidence() == tq.build_evidence(prefix)
    return evidence


def check_loss(rows, terms, faults):
    train = steps(rows)
    assert [r["step"] for r in train] == list(range(5))
    assert {i: str(t.item()) for i, t in enumerate(terms) if not t.isfinite()} == faults
    check_terms(train, terms)
    evidence = replay(rows)
    judge = RankJudge()
    assert judge.feed(rows) == "ok" and judge.max_step == 4
    scalars = [r for r in rows if r.get("seq") is not None]
    assert scalars and all(tq.training_loss(r)["reason"] == "scalar-only record" for r in scalars)
    future = dict(scalars[-1], step=1000, seq=max(r["seq"] for r in scalars)+1, scalars={"eval/loss": "nan"})
    assert judge.feed([future]) == "ok" and judge.max_step == 4
    plain = tq.build_evidence(train)
    for key in ("incidents", "training_loss", "kind_checks"):
        assert judge.evidence()[key] == evidence[key] == plain[key]
    assert evidence["training_loss"]["known"] == evidence["kind_checks"]["non_finite"]["records"] == 5
    hits = [h for h in evidence["incidents"] if h["kind"] == "non_finite"]
    if faults:
        hit, = hits
        assert hit["step"] == min(faults) // 2
        assert hit["training_loss"] == tq.training_loss(train[hit["step"]])
        assert hit["gradients"] == hit["layers"] == []
    else:
        assert not hits


def check_resume(rows, start, source):
    train = steps(rows)
    assert [r["step"] for r in train] == [*range(5), *range(start, 5)]
    first, resumed = train[0]["attempt"], train[5]["attempt"]
    assert first != resumed and [r["attempt"] for r in train] == [first]*5 + [resumed]*(5-start)
    assert len({r["run_id"] for r in rows}) == 1
    assert [r for r in rows if "load" in r.get("checkpoint", {})] == [train[5]]
    assert [r for r in rows if "resume_position" in r] == [train[5]]
    position = dict(source=source, trainer_next_step=start, next_step=start)
    if source == "tensorquill":
        position["saved_next_step"] = start
    assert tq.resume_position(train[5]) == position
    running = RankJudge()
    assert running.feed(train[:5]) == "ok" and running.feed(train[5:]) == "start_over"
    evidence = replay(rows)
    assert steps(resolve_attempts(rows)) == train[:start] + train[5:]
    assert evidence["training_loss"]["known"] == evidence["batch_plan"]["updates"]["attempted"] == 5
    assert evidence["training_loss"]["first_non_finite"] is None
    assert not any(h["kind"] == "non_finite" for h in evidence["incidents"])


def loop(path, *, start=0, source="trainer", faults=None, packed=False, informed=False, omit=False, readers=None, unknown=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
    terms, options = [], {}
    if start:
        saved = dict(version=1, next_step=start, run_id="sft") if source == "tensorquill" else None
        options["resume_state"] = tq.RestoredProgress(saved, trainer_next_step=start)
    with tq.init(model, run_id="sft", quiet=True, sink=tq.JsonlSink(path), batch_plan=PLAN,
                 checkpoint_readers=readers, **options) as s:
        if start:
            s.checkpoint_files(path.parent, event="load")
        for i in range(2 * start, 10):
            batch = inputs(i, packed)
            if not (omit and i == 2):
                layout = dict(lengths=[[17, 13]], position_policy="reset", padding_side="right") if informed else None
                s.data([i], batch=batch, shift_labels=True, pad_token_id=0, packed=layout,
                       batch_units={"rows": 1, "examples": 2} if informed else {"rows": 1})
            pred = model(batch["input_ids"][:, :-1].float().T / 320)
            mask = batch["labels"][:, 1:].T != -100
            loss = pred[mask].square().mean() / 2 + float((faults or {}).get(i, 0))
            loss.backward()
            terms.append(loss.detach())
            s.record_training_loss(loss, log=True)
            if i % 2:
                assert torch.isfinite(model.weight.grad).all()
                s.record_microbatches("unknown" if unknown and i == 3 else 2)
                optimizer.step()
                optimizer.zero_grad()
        s.log({"eval/loss": float("nan")}, step=0)
    return [json.loads(line) for line in path.read_text().splitlines()], terms


@pytest.mark.parametrize("faults", [{}, {2: "nan"}, {5: "inf"}, {6: "-inf"}, FAULTS])
def test_llamafactory_filtered_loss(tmp_path, faults):
    rows, terms = loop(tmp_path / "train.jsonl", faults=faults)
    check_loss(rows, terms, faults)
    for field, value in (("value", -1.), ("contributions", 1)):
        broken = copy.deepcopy(steps(rows))
        broken[1]["training_loss"][field] = value
        with pytest.raises(AssertionError):
            check_terms(broken, terms)


def test_llamafactory_batch_plan(tmp_path):
    rows, _ = loop(tmp_path / "all.jsonl")
    check_counts(rows)
    plan = tq.build_evidence(rows)["batch_plan"]
    assert plan["observed"]["rows"] == plan["observed"]["microbatches"] == 10
    assert plan["updates"]["unknown"] == plan["updates"]["attempted"] == 5
    partial, terms = loop(tmp_path / "partial.jsonl", omit=True)
    check_counts(partial, missing=True)
    check_loss(partial, terms, {})
    unknown, terms = loop(tmp_path / "unknown.jsonl", omit=True, unknown=True)
    missing = steps(unknown)[1]
    assert "microbatches" not in missing and missing["microbatches_noted"] == 1
    assert missing["batch_units"]["groups"] == []
    plan = tq.build_evidence(unknown)["batch_plan"]
    for key in ("units", "grouping"):
        assert plan["categories"][key] == dict(state="unavailable", compared=4, not_checked=["batch_count_unknown"])
    assert plan["observed"]["rows"] is plan["observed"]["microbatches"] is None
    check_loss(unknown, terms, {})


@pytest.mark.parametrize("start,source", [(4, "tensorquill"), (2, "tensorquill"), (2, "trainer"), (1, "tensorquill")])
def test_llamafactory_resume_and_rollback(tmp_path, start, source):
    first, before = loop(tmp_path / "all.jsonl", faults=FAULTS if start == 1 else {})
    (tmp_path / "trainer_state.json").write_text(json.dumps(dict(global_step=start)))
    suffix, terms = loop(tmp_path / "again.jsonl", start=start, source=source)
    check_terms(steps(first), before)
    check_terms(steps(suffix), terms)
    check_resume(first + suffix, start, source)


def test_llamafactory_public_loop_parity(tmp_path, monkeypatch):
    from tensorquill.data import dataset_info
    from tensorquill.readers.huggingface import HuggingFaceCheckpointReader, HuggingFaceDatasetReader
    from tensorquill.readers.peft import PeftCheckpointReader

    main, calls, _, _ = launcher(monkeypatch)
    main()
    assert calls[0].options["shift_labels"] and calls[0].options["batch_stats"]
    (tmp_path / "trainer_state.json").write_text('{"global_step": 2}')
    ds = SimpleNamespace(_fingerprint="book")
    assert dataset_info(ds, dataset_readers=[HuggingFaceDatasetReader]) == {"revision": "book"}
    assert dataset_info(ds, dataset_readers=[]) is None
    for i, readers in enumerate((None, [HuggingFaceCheckpointReader, PeftCheckpointReader], [])):
        rows, terms = loop(tmp_path / f"{i}.jsonl", start=2, readers=readers)
        check_terms(steps(rows), terms)
        check_counts(rows)
        note = rows[0]["checkpoint"]["load"]
        assert tq.resume_position(rows[0])["trainer_next_step"] == 2
        if readers == []:
            assert note["layout"] == {} and "counters" not in note
        else:
            assert note["layout"]["steps_completed"] == 2

    class Refuse:
        name = "restricted"

        @staticmethod
        def file_component(filename):
            return "missing permission" if filename == "trainer_state.json" else None

    with pytest.warns(RuntimeWarning, match="checkpoint reader restricted"):
        rows, _ = loop(tmp_path / "refused.jsonl", start=2, readers=[Refuse, HuggingFaceCheckpointReader])
    assert rows[0]["checkpoint"]["load"]["layout"] == {}
    assert any("restricted" in e["reason"] for e in tq.build_evidence(rows)["not_checked"])


def test_neat_packing_boundaries(tmp_path):
    rows, _ = loop(tmp_path / "known.jsonl", packed=True, informed=True)
    check_counts(rows, packed=True, informed=True)
    for record in steps(rows):
        for note in record["data"]["packed"]:
            assert note["position"] == dict(checked=30, violations=0, reasons=[])
            assert note["padding"] == dict(checked=0, violations=0, reasons=["packed_attention_invalid"])
    for key, index in (("attention_mask", (0, 0, 17, 16)), ("position_ids", (0, 17)), ("labels", (0, 17))):
        batch = inputs(0, True)
        check_inputs(batch, 0, True)
        batch[key][index] = 0 if key == "attention_mask" else 1
        with pytest.raises(AssertionError):
            check_inputs(batch, 0, True)


def test_neat_packing_without_independent_layout_is_unknown(tmp_path):
    rows, _ = loop(tmp_path / "unknown.jsonl", packed=True)
    check_counts(rows, packed=True)
    assert tq.build_evidence(rows)["batch_plan"]["observed"]["examples"] is None


def test_llamafactory_capture_lifecycle(monkeypatch):
    main, calls, closed, error = launcher(monkeypatch, fail=True)
    with warnings.catch_warnings(), pytest.raises(RuntimeError) as caught:
        warnings.simplefilter("error")
        main()
    assert caught.value is error and calls == closed
    writing, release = Event(), Event()

    class Slow(tq.MemorySink):
        def write(self, records):
            writing.set()
            assert release.wait(10)
            super().write(records)

    model, sink = torch.nn.Linear(1, 1), Slow()
    session = tq.init(model, sink=sink, auto_step=False, quiet=True)
    hooks = tuple(model._forward_hooks)
    model(torch.ones(1, 1)).sum().backward()
    session.step()
    with ThreadPoolExecutor(2) as pool:
        flush = pool.submit(session.flush)
        try:
            assert writing.wait(5)
            assert not flush.done(), "writer entered after flush returned"
            close = pool.submit(session.close)
        finally:
            release.set()
        flush.result(timeout=10)
        close.result(timeout=10)
    assert hooks and hooks == tuple(model._forward_hooks)
    assert [r["step"] for r in sink.records] == [0]


def check_parameters(weights, gradients, trainable):
    assert gradients and len(weights) == len(gradients) + 1
    for before, after, grads in zip(weights[:-1], weights[1:], gradients, strict=True):
        assert set(grads) == trainable and all(g.isfinite().all() for g in grads.values())
        assert before.keys() == after.keys() and before.keys() - trainable
        assert all(torch.equal(before[k], after[k]) for k in before.keys() - trainable)
        assert all(after[k].isfinite().all() for k in trainable)
        assert any(not torch.equal(before[k], after[k]) for k in trainable)


def test_lora_training_and_restore():
    base = dict(weight=torch.ones(2), lora_B=torch.zeros(2))
    trained = dict(base, lora_B=torch.ones(2))
    grads = [dict(lora_B=torch.ones(2))]
    check_parameters([base, trained], grads, {"lora_B"})
    for bad in (base, dict(trained, weight=torch.zeros(2)), dict(trained, lora_B=torch.tensor([float("nan")]))):
        with pytest.raises(AssertionError):
            check_parameters([base, bad], grads, {"lora_B"})


@pytest.mark.parametrize("cuda,machine,suffix", [
    (True, "x86_64", "+cu126"), (False, "x86_64", "+cpu"), (False, "aarch64", ""),
])
def test_llamafactory_wheel_tuple(monkeypatch, cuda, machine, suffix):
    import _llamafactory_sft_run as driver

    actual = dict(torch="2.6.0+cu126" if cuda else "2.6.0+cpu",
                  torchvision="0.21.0" + suffix, torchaudio="2.6.0" + suffix)
    monkeypatch.setattr(driver, "version", actual.__getitem__)
    driver.check_wheels(cuda, machine)
    for package in actual:
        for mixed in ("", "+cpu", "+cu126"):
            wrong = actual[package].split("+")[0] + mixed
            if wrong != actual[package]:
                with monkeypatch.context() as patch:
                    patch.setitem(actual, package, wrong)
                    with pytest.raises(AssertionError):
                        driver.check_wheels(cuda, machine)


def test_optout_cannot_identify_an_adapter():
    from _llamafactory_sft_run import check_readers

    note = dict(layout={}, components={}, contents=dict(state="unavailable", why="layout"),
                tensors=dict(state="unavailable", why="not_identified"))
    compared = dict(state="compared", model=8, trainable=8, checkpoint=8, matched=8)
    row = dict(step=2, rank=0, data={}, checkpoint=dict(load=note),
               resume_position=dict(source="trainer", next_step=2, trainer_next_step=2))
    evidence = dict(not_checked=[dict(check="resume_state", step=2, rank=0)], run_state=dict(state="degraded"))
    check_readers([row], evidence, True)
    for key, value in (("tensors", compared), ("contents", {}), ("components", {"model": {}})):
        with pytest.raises(AssertionError):
            check_readers([dict(row, checkpoint=dict(load={**note, key: value}))], evidence, True)
    with pytest.raises(AssertionError):
        check_readers([row], dict(evidence, not_checked=[]), True)
    with pytest.raises(AssertionError):
        check_readers([row], dict(evidence, run_state={"state": "healthy"}), True)
    known = dict(layout=dict(steps_completed=2), counters=dict(global_step=2), tensors=compared)
    check_readers([dict(row, checkpoint=dict(load=known))], {}, False)
    with pytest.raises(AssertionError):
        check_readers([dict(row, checkpoint=dict(load=dict(known, tensors=dict(compared, matched=7))))], {}, False)


@pytest.mark.parametrize("fault", [
    "DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start > 10",
    "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=3",
    "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET globalPid=33554432 WHERE correlationId=3",
    "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=16777219 WHERE correlationId=3",
    "UPDATE NVTX_EVENTS SET globalTid=16777219 WHERE text='update-1'",
    "DELETE FROM NVTX_EVENTS WHERE text='fetch-1'",
    "DELETE FROM NVTX_EVENTS WHERE text='training'",
    "DELETE FROM OSRT_API",
    "DELETE FROM CUDA_CALLCHAINS",
], ids=["setup", "missing", "process", "thread", "phase-thread", "fetch", "gap", "osrt", "stack"])
def test_llamafactory_gpu_attribution(tmp_path, fault):
    import sqlite3
    from _llamafactory_sft_run import check_gpu

    (tmp_path / "cuda.nsys-rep").write_bytes(b"synthetic")
    with sqlite3.connect(tmp_path / "cuda.sqlite") as db:
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            CREATE TABLE NVTX_EVENTS(text, textId, start, end, globalTid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, globalTid, correlationId, callchainId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, globalPid, correlationId);
            CREATE TABLE CUDA_CALLCHAINS(id, symbol);
            CREATE TABLE OSRT_API(start, end, globalTid);
            INSERT INTO CUDA_CALLCHAINS VALUES(1, 42);
            INSERT INTO OSRT_API VALUES(22, 23, 16777218);
        """)
        db.executemany("INSERT INTO NVTX_EVENTS VALUES(?, NULL, ?, ?, 16777218)", [
            ("initialization", 0, 10), ("training", 11, 90), ("fetch-0", 12, 17), ("update-0", 18, 41),
            ("fetch-1", 50, 54), ("update-1", 55, 70), ("checkpoint-2", 71, 87), ("close", 91, 99)])
        for i, start in enumerate([1, 20, 60], 1):
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,16777218,?,1)", (start, start+1, i))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,16777216,?)", (start+1, start+2, i))
        db.commit()
        check_gpu(tmp_path, 0, 2, 2)
        db.execute(fault)
        db.commit()
        with pytest.raises(AssertionError):
            check_gpu(tmp_path, 0, 2, 2)
