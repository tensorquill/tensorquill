"""CPU contracts for the separate Axolotl Cut Cross-Entropy exercise."""

import base64
import copy
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import pytest
import torch

import tensorquill as tq


def test_installed_distribution_is_the_axolotl_fork(tmp_path):
    from _axolotl_cce_run import check_imports, provider

    names = ["__init__", "cce", "linear_cross_entropy", "transformers/__init__",
             "transformers/patch", "transformers/llama", "transformers/utils"]
    entries, origins = [], {}
    for name in names:
        file = tmp_path / "cut_cross_entropy" / (name + ".py")
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text("# offline wheel")
        key = ("cut_cross_entropy." + name.replace("/", ".")).removesuffix(".__init__")
        origins[key] = file
        digest = base64.urlsafe_b64encode(hashlib.sha256(file.read_bytes()).digest()).decode().rstrip("=")
        entries.append(f"{file.relative_to(tmp_path)},sha256={digest},{file.stat().st_size}")
    info = tmp_path / "fork.dist-info"
    info.mkdir()
    (info / "RECORD").write_text("\n".join(entries))
    fork = "axolotl-cut-cross-entropy"

    def build(name=fork, release="0.3.3", providers=(fork,)):
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {release}\n")
        return provider([metadata.PathDistribution(info)], providers)

    owned = build()
    apple = tmp_path / "apple.dist-info"
    apple.mkdir()
    (apple / "METADATA").write_text("Name: cut-cross-entropy\nVersion: 0.0.1\n")
    with pytest.raises(AssertionError):
        provider([metadata.PathDistribution(info), metadata.PathDistribution(apple)], [fork])
    check_imports(owned, origins, 1)
    for broken in (dict(name="cut-cross-entropy"), dict(release="0.3.2"),
                   dict(providers=[fork, fork]), dict(providers=[fork, "cut-cross-entropy"])):
        with pytest.raises(AssertionError):
            build(**broken)
    with pytest.raises(AssertionError):
        check_imports(owned, origins, 0)
    with pytest.raises(AssertionError):
        check_imports(owned, dict(origins, cut_cross_entropy=tmp_path / "shadow.py"), 1)
    file.write_text("# modified wheel")
    with pytest.raises(AssertionError, match="hash"):
        build()


def test_cce_driver_import_without_optional_packages():
    subprocess.run([sys.executable, "-c", """
import sys
sys.path.insert(0, sys.argv[1])
import _axolotl_cce_run
assert not {"axolotl", "transformers", "peft", "cut_cross_entropy", "triton"} & sys.modules.keys()
""", str(Path(__file__).parent)], check=True)


def dispatch():
    return [dict(patched=True, node=True, logits=None, head_calls=0, labelled=True, backward=True,
                 node_backward=True) for _ in range(10)]


def test_training_uses_fused_cce_without_logits():
    from _axolotl_cce_run import check_dispatch, loss_node

    class Params:
        pass

    class Loss(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.params = Params()
            return value.square()

    x = torch.ones((), requires_grad=True)
    objective = Loss.apply(x)
    assert loss_node(objective / 2, Loss, Params) is objective.grad_fn
    assert loss_node(x + objective * 0, Loss, Params) is None
    assert loss_node(objective, Loss, object) is None
    check_dispatch(dispatch())
    for key, value in dict(patched=False, node=False, logits=(1, 24, 512), head_calls=1,
                           labelled=False, backward=False, node_backward=False).items():
        broken = dispatch()
        broken[6][key] = value
        with pytest.raises(AssertionError, match="fused"):
            check_dispatch(broken)
    with pytest.raises(AssertionError):
        check_dispatch([])


def test_cce_launch_correlation_and_phase(tmp_path):
    from _axolotl_cce_run import cuda_evidence

    file = tmp_path / "cuda.sqlite"
    with sqlite3.connect(file) as db:
        db.executescript("""
        CREATE TABLE StringIds(id, value);
        CREATE TABLE NVTX_EVENTS(text, textId, start, end, globalTid);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, globalTid, correlationId, nameId, callchainId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER(start, end, globalTid, correlationId, nameId, callchainId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(correlationId, demangledName, deviceId, globalPid);
        CREATE TABLE OSRT_API(start, end, globalTid, nameId, callchainId);
        CREATE TABLE CUDA_CALLCHAINS(id, stackDepth, symbol);
        CREATE TABLE OSRT_CALLCHAINS(id, stackDepth, symbol);
        INSERT INTO CUDA_CALLCHAINS VALUES (1,0,7),(2,0,8);
        INSERT INTO OSRT_CALLCHAINS VALUES (1,0,7);
        INSERT INTO StringIds VALUES (1,'cudaLaunchKernel'),(2,'_cce_lse_forward_kernel'),
          (3,'_indexed_neg_dot_forward_kernel'),(4,'_cce_backward_kernel'),(5,'pthread_mutex_lock'),
          (6,'cudaStreamSynchronize'),(7,'original_site'),(8,'capture_site');
        INSERT INTO OSRT_API VALUES (2,3,9,5,1);
        INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (525,527,9,901,6,1);
        """)
        def phase(label, begin, duration):
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,NULL,?,?,9)", ("rank0/" + label, begin, begin + duration))

        phase("init", 0, 20)
        phase("close", 3000, 50)
        phase("probe", 2480, 10)
        for i in range(5):
            phase(f"update/{i}", 50 + 500*i, 450)
        for i in (2, 4, 5):
            phase(f"checkpoint/{i}", 500*i, 20)
        for i in range(10):
            for part, offset, kernels in [("forward", 60, (2, 3)), ("backward", 140, (4,))]:
                begin = i*250 + offset
                phase(f"{part}/{i}", begin, 60)
                for kernel in kernels:
                    correlation = 10*i + kernel
                    api = "DRIVER" if kernel == 4 else "RUNTIME"
                    db.execute(f"INSERT INTO CUPTI_ACTIVITY_KIND_{api} VALUES (?,?,9,?,1,1)",
                               (begin + kernel, begin + kernel + 1, correlation))
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,0)", (correlation, kernel))
        db.commit()
    baseline = cuda_evidence(file, fused=True, probe=True)
    broken = tmp_path / "broken.sqlite"
    for statement in ["UPDATE CUPTI_ACTIVITY_KIND_DRIVER SET callchainId=2 WHERE correlationId=901",
                      "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (532,533,9,909,6,1)"]:
        shutil.copyfile(file, broken)
        with sqlite3.connect(broken) as db:
            db.execute(statement)
        changed = cuda_evidence(broken, fused=True, probe=True)
        assert changed != baseline
    for statement in ["UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=10 WHERE correlationId=2",
                      "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=0 WHERE correlationId=2",
                      "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET start=2, end=3 WHERE correlationId=2",
                      "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=1 WHERE correlationId=2",
                      "UPDATE NVTX_EVENTS SET start=60,end=120 WHERE text='rank0/forward/1'",
                      "UPDATE NVTX_EVENTS SET start=2100,end=2110 WHERE text='rank0/checkpoint/5'",
                      "DELETE FROM NVTX_EVENTS WHERE text='rank0/probe'",
                      "DELETE FROM CUDA_CALLCHAINS",
                      "UPDATE CUPTI_ACTIVITY_KIND_DRIVER SET correlationId=NULL WHERE correlationId=901",
                      "DELETE FROM CUPTI_ACTIVITY_KIND_DRIVER",
                      "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE demangledName=4"]:
        shutil.copyfile(file, broken)
        with sqlite3.connect(broken) as db:
            db.execute(statement)
        with pytest.raises(AssertionError):
            cuda_evidence(broken, fused=True, probe=True)


def test_capture_adds_no_logit_sized_memory():
    from _axolotl_cce_run import check_memory

    full = 512 * 32768 * 2

    def memory(size, peak):
        return dict(base=4096, peak=peak + 4096, peaks=[peak + 4096],
                    events=[dict(action="snapshot"), dict(action="alloc", size=size), dict(action="snapshot")])

    off, on, ordinary = memory(1024, 2048), memory(1024, 2048 + full//8), memory(full, 2048 + full)
    check_memory([off]*3, on, ordinary)
    for bad in (memory(full, 2048), memory(2048, 2049 + full//8), dict(on, peaks=[full, on["peak"]]), dict(on, events=on["events"][:-1])):
        with pytest.raises(AssertionError):
            check_memory([off]*3, bad, ordinary)
    with pytest.raises(AssertionError):
        check_memory([off]*3, on, off)


class DirectWeight(torch.nn.Module):
    """Train through the weight. Only a bounded unlabelled probe calls the head."""

    def __init__(self):
        super().__init__()
        self.block = torch.nn.Linear(8, 8)
        self.lm_head = torch.nn.Linear(8, 32, bias=False)
        self.lm_head.requires_grad_(False)

    def forward(self, x, labels=None):
        hidden = self.block(x)
        if labels is None:
            return self.lm_head(hidden[:, -1:])
        return torch.nn.functional.mse_loss(hidden, self.lm_head.weight[labels])


def plain(labelled=True, *, requested=False, notes=True, fault=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = DirectWeight()
        x = torch.randn(1, 6, 8)
        labels = torch.randint(32, (1, 6))
    sink = tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    calls, terms, gradients, weights = [], [], [], []
    model.lm_head.register_forward_pre_hook(lambda m, a: calls.append(a[0].detach().clone()))
    with tq.init(model, sink=sink, layers=["block", "lm_head"], probe_head="lm_head", quiet=True,
                 probe_every=1, probe=lambda m: m(x, labels if labelled else None)) as s:
        for step in range(5):
            for i in range(2):
                if notes:
                    s.data([2*step+i], input_tokens=6, loss_tokens=6)
                loss = model(x, labels) / 2
                if fault and i == 0 and step in (1, 2, 3):
                    loss = loss + [0, float("nan"), float("inf"), -float("inf")][step]
                loss.backward()
                terms.append(loss.detach())
                weighting = dict(objective="token_mean", rank_reduction="local", precision="float32",
                                 target_count=6, loss_sum=None) if requested else None
                s.record_training_loss(loss, weighting=weighting)
            gradients.append(model.block.weight.grad.clone())
            optimizer.step()
            optimizer.zero_grad()
            weights.append(model.block.weight.detach().clone())
    return sink.records, terms, gradients, weights, calls, model.lm_head.weight


def test_unlabelled_probe_keeps_head_evidence():
    from _axolotl_cce_run import check_head

    rows, _, _, _, calls, weight = plain(False)
    assert len(calls) == len(rows) == 5
    for row, hidden in zip(rows, calls, strict=True):
        check_head(row["probe"]["head"], "lm_head", hidden, weight)
    assert tq.head_logit_trends(rows)["read"] == 5


def test_labelled_probe_explains_bypassed_head():
    from _axolotl_cce_run import check_head

    rows, _, _, _, calls, _ = plain()
    assert calls == []
    for row in rows:
        check_head(row["probe"]["head"], "lm_head", None, None)
    evidence = tq.build_evidence(rows)
    assert evidence["head_trends"]["read"] == 0
    layer, = [n for n in evidence["not_checked"] if n["check"] == "layers"]
    assert layer["coverage"] == "partial" and layer["modules"] == ["lm_head"]


def test_contract_rejects_trace():
    from _axolotl_cce_run import check_dispatch, check_head

    fused = dispatch()
    row = plain()[0][0]
    head = row["probe"]["head"]
    with pytest.raises(AssertionError, match="head"):
        check_head(dict(head, norm=0.), "lm_head", None, None)
    check_dispatch(fused)
    with pytest.raises(AssertionError, match="fused"):
        check_dispatch([dict(step, patched=False, logits=(1, 24, 512)) for step in fused])
    check_head(head, "lm_head", None, None)


def test_token_weighting_unavailable_without_numerator():
    from _axolotl_cce_run import check_weighting

    for requested in (False, True):
        rows, terms, *_ = plain(requested=requested)
        check_weighting(rows, requested)
        wrong = copy.deepcopy(rows)
        wrong[0]["loss_weighting"] = dict(loss_sum=terms[0].item()*6)
        with pytest.raises(AssertionError):
            check_weighting(wrong, False)


def test_microbatches_unknown_without_notes():
    rows = plain(notes=False)[0]
    assert len(rows) == 5
    assert all("microbatches" not in row and tq.training_loss(row)["contributions"] == 2 for row in rows)


def test_cce_head_and_weighting_match_plain_loop():
    from _axolotl_cce_run import check_weighting

    clean = plain()
    rows, _, gradients, weights, calls, _ = plain(fault=True)
    assert not calls
    for observed, expected in ((gradients, clean[2]), (weights, clean[3])):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert [tq.training_loss(r)["value"] for r in rows[1:4]] == ["nan", "inf", "-inf"]
    assert all(r["microbatches"] == 2 and r["grad_norm"] > 0 and "block" in r["layers"] for r in rows)
    check_weighting(rows, False)
    hit, = [i for i in tq.build_evidence(rows)["incidents"] if i["kind"] == "non_finite"]
    assert hit["step"] == 1 and hit["training_loss"] == tq.training_loss(rows[1])


def test_capture_off_on_match_loss_gradients_updates():
    from _axolotl_cce_run import compare

    _, terms, grads, weights, *_ = plain()
    trace = dict(losses=terms, gradients=grads, weights=weights, inputs=[1, 2], history=[1],
                 optimizer=[1], compiles=[0], waits={}, callbacks=["TQ"], trainer="Trainer", dtype="fp32", device="cpu", sort_graphs=[], sort_returns=[], sort_sources=[])
    compare(trace, copy.deepcopy(trace))
    for key in trace:
        changed = copy.deepcopy(trace)
        changed[key] = [0.05]
        with pytest.raises(AssertionError):
            compare(trace, changed)


def test_cce_matches_ordinary_ce_at_step_zero():
    from _axolotl_cce_run import check_step_zero

    raw = dict(losses=[torch.tensor(.5)]*2, gradients=[{"a": torch.zeros(4), "b": torch.ones(4)}],
               weights=[{"x": torch.ones(4)}], inputs=["one", "two"])
    check_step_zero(raw, copy.deepcopy(raw))
    for kind in ("zero", "nonzero", "loss", "inputs", "initial"):
        bad = copy.deepcopy(raw)
        if kind == "zero":
            bad["gradients"][0]["a"][0] = 1e-12
        elif kind == "nonzero":
            bad["gradients"][0]["b"] *= 1.06
        elif kind == "loss":
            bad["losses"][0] = torch.tensor(.53)
        elif kind == "inputs":
            bad["inputs"].reverse()
        else:
            bad["weights"][0]["x"] *= 2
        with pytest.raises(AssertionError):
            check_step_zero(raw, bad)


def test_capture_adds_no_breaks_or_recompiles():
    from _axolotl_cce_run import compare

    trace = dict(losses=[1.], weights=[1.], gradients=[1.], optimizer=[1.], inputs=[1], history=[1.],
                 callbacks=["TQ"], trainer="Trainer", dtype="fp32", device="cpu", sort_graphs=[], sort_returns=[], sort_sources=[],
                 compiles=[({}, {}, 1)], waits={("rank0/update/1", "cudaStreamSynchronize"): 1})
    for change in (dict(compiles=[({}, {}, 2)]), dict(compiles=[({}, {"new break": 1}, 1)]),
                   dict(waits={("rank0/update/2", "cudaStreamSynchronize"): 1})):
        with pytest.raises(AssertionError):
            compare(trace, {**trace, **change})


def test_peak_before_a_trainer_reset_survives(monkeypatch):
    from _axolotl_cce_run import peaks_across_resets

    busy = [9000]
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: busy[0])
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: busy.__setitem__(0, 0))
    previous = torch.cuda.reset_peak_memory_stats
    with peaks_across_resets() as peaks:
        torch.cuda.reset_peak_memory_stats(0)
        busy[0] = 50
    assert peaks == [9000, 50] and torch.cuda.reset_peak_memory_stats is previous


def test_filtered_backward_requires_actual_sort_graph_returns():
    from _axolotl_cce_run import check_sorts

    trace = dict(compiles=[({"total": 1, "ok": 1}, {}, 1)] * 5, sort_graphs=[0],
                 sort_returns=[(i, 0, 512) for i in range(10)])
    trace["sort_sources"] = [('File "/tmp/cut_cross_entropy/cce.py", line 46, in sort_logit_avg', 'torch.argsort')]
    check_sorts(trace, 512)
    # fullgraph=True goes through convert_frame_assert directly.
    check_sorts(dict(trace, compiles=[({}, {}, 1)] * 5), 512)
    for change in [dict(sort_sources=[]), dict(compiles=[({"total": 2, "ok": 1}, {}, 1)]*5),
                   dict(sort_graphs=[]), dict(compiles=[({}, {}, 0)]*5), dict(sort_returns=[]),
                   dict(sort_returns=trace["sort_returns"][:-1]),
                   dict(sort_returns=[*trace["sort_returns"][:-1], (9, 1, 512)]),
                   dict(sort_graphs=[1])]:
        with pytest.raises(AssertionError):
            check_sorts({**trace, **change}, 512)


@pytest.mark.parametrize("field", ["attention_mask", "labels", "input_ids"])
def test_changed_consumed_batch_after_collation(field):
    from _axolotl_cce_run import consumed, example

    given = {k: torch.tensor([v]) for k, v in example(0, False).items()}
    assert consumed(given, 0, False).all()
    given[field][0, -1] += 1
    assert not consumed(given, 0, False).all()


def test_terminal_history_is_kept():
    from _axolotl_cce_run import stable_history

    logs = [dict(step=i, loss=1.2) for i in range(1, 6)]
    final = dict(step=5, train_loss=1.2, train_runtime=12, epoch=1)
    history = stable_history([*logs, final])
    assert history == stable_history([*logs, dict(final, train_runtime=7)])
    assert history != stable_history([*logs, dict(final, train_loss=10)])
    for malformed in [logs, [*logs, dict(final, step=4)], [*logs[:-1], final]]:
        with pytest.raises(AssertionError):
            stable_history(malformed)


def test_xformers_requires_a_working_native_operator():
    from _axolotl_cce_run import check_xformers

    x = torch.ones(1, 16, 1, 64)
    check_xformers(lambda q, k, v: v, x)
    with pytest.raises(AssertionError):
        check_xformers(lambda q, k, v: torch.zeros_like(v), x)

    def unavailable(*args):
        raise RuntimeError("native extension unavailable")

    with pytest.raises(RuntimeError, match="unavailable"):
        check_xformers(unavailable, x)
