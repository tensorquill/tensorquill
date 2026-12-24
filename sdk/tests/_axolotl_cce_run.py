"""Offline Axolotl fork verification, run from sdk/ in the pinned Linux environment.

    python tests/_axolotl_cce_run.py /new/results
    python tests/_axolotl_cce_run.py /new/cuda-results --cuda

CPU checks the installation, ordinary training and the actual fused path's hardware
refusal. The manual CUDA exercise needs one H100, BF16 and Nsight Systems. Keep
the commands, raw capture files, CUDA reports, SQLite, allocator and training
traces. Review host waits and pinned transfers by phase, thread and call site
in the reports before drawing conclusions about overhead.
"""

import argparse
import base64
from collections import Counter
from contextlib import contextmanager, nullcontext
import copy
import hashlib
from importlib import import_module, metadata, util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

SDK = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(SDK / "src"))

import torch  # noqa: E402 placed after the path setup
import torch.nn.functional as F  # noqa: E402 placed after the path setup

FORK = "axolotl-cut-cross-entropy"
PACKAGE = "cut_cross_entropy"
HEAD = "base_model.model.lm_head"
CCE = "axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin"
LOGITS = 512 * 32768 * 2
LIMIT = 200_000
ADAPTERS = {f"base_model.model.model.layers.{layer}.self_attn.{projection}_proj.lora_{matrix}.default.weight"
            for layer in (0, 1) for projection in "qv" for matrix in "AB"}


def provider(distributions, providers):
    assert list(providers) == [FORK], "ambiguous cut_cross_entropy provider"
    owners = []
    for dist in distributions:
        assert (dist.name or "").lower().replace("_", "-") != "cut-cross-entropy", "Apple distribution installed"
        if any(p.parts[0] == PACKAGE for p in dist.files or ()):
            owners.append(dist)
    assert len(owners) == 1
    dist = owners[0]
    assert dist.name == FORK and dist.version == "0.3.3"
    owned = {}
    for path in dist.files:
        if path.parts[0] != PACKAGE or path.suffix != ".py":
            continue
        source = path.locate()
        assert source.is_file() and not source.is_symlink()
        digest = base64.urlsafe_b64encode(hashlib.sha256(source.read_bytes()).digest()).decode().rstrip("=")
        assert path.hash and path.hash.mode == "sha256" and path.hash.value == digest, f"RECORD hash: {path}"
        name = ".".join(path.with_suffix("").parts).removesuffix(".__init__")
        assert name not in owned
        owned[name] = source.resolve()
    assert owned
    return owned


def check_imports(owned, origins, marker):
    assert type(marker) is int and marker == 1
    required = {PACKAGE, PACKAGE + ".cce", PACKAGE + ".linear_cross_entropy",
                *(PACKAGE + ".transformers." + part for part in ("patch", "llama", "utils"))}
    assert required <= origins.keys()
    for name, file in origins.items():
        assert name in owned and owned[name] == Path(file).resolve(), f"unowned import: {name}"


def installation():
    owned = provider(metadata.distributions(), metadata.packages_distributions().get(PACKAGE, []))
    assert Path(util.find_spec(PACKAGE).origin).resolve() == owned[PACKAGE]
    patch = import_module(PACKAGE + ".transformers.patch")
    import_module(PACKAGE + ".transformers.llama")
    origins = {name: m.__file__ for name, m in sys.modules.copy().items()
               if name == PACKAGE or name.startswith(PACKAGE + ".")}
    check_imports(owned, origins, patch.AXOLOTL_CCE_FORK)
    return origins


def loss_node(loss, function, params):
    """Follow the numerator of a scalar division, never an unrelated loss branch."""
    node = loss.grad_fn
    while node is not None and node.name() == "DivBackward0":
        (node, _), (other, _) = node.next_functions
        if other is not None:
            return None
    if type(node) is function._backward_cls and type(getattr(node, "params", None)) is params:
        return node
    return None


def check_dispatch(batches):
    assert len(batches) == 10, "incomplete fused training"
    for i, batch in enumerate(batches):
        assert batch == dict(patched=True, node=True, logits=None, head_calls=0, labelled=True,
                             backward=True, node_backward=True), f"missing fused dispatch on microbatch {i}"


def check_head(head, name, hidden, weight):
    if hidden is None:
        assert head == dict(module=name, found_by="probe_head",
                            not_read="the head was not called in the probe's forward"), "fabricated head evidence"
        return
    assert hidden.ndim == 3 and hidden.shape[1] == 1
    assert head["module"] == name and head["found_by"] == "probe_head" and "not_read" not in head
    assert head["calls"] == 1 and head["positions"] == hidden.shape[0]
    assert head["vocab"] == len(weight) and head["nonfinite_positions"] == 0
    fp = F.linear(hidden.float(), weight.float()).double()
    bf = F.linear(hidden.bfloat16(), weight.bfloat16()).double()
    gap = (fp - bf).square().mean().sqrt()
    expected = dict(norm=fp.norm(dim=-1).mean(), mean=fp.mean(), log_z=torch.logsumexp(fp, -1).mean(),
                    gap=gap, gap_relative=gap / fp.var(-1, unbiased=False).mean().sqrt())
    for key, value in expected.items():
        torch.testing.assert_close(head[key], value.item(), rtol=1e-5, atol=1e-6)


def check_weighting(rows, requested):
    import tensorquill as tq

    assert rows and all(tq.training_loss(r)["contributions"] == 2 for r in rows)
    result = tq.build_evidence(rows)
    check = result["kind_checks"]["loss_weighting_mismatch"]
    assert check["records"] == 0
    assert not any(i["kind"] == "loss_weighting_mismatch" for i in result["incidents"])
    if requested:
        why = "missing or invalid independent loss sums or target counts"
        assert check["value"] == "unavailable" and check["reason"] == why
        assert all(r["loss_weighting"] == dict(state="not_checked", reason=why) for r in rows)
        assert any(n["reason"] == why for n in result["not_checked"])
    else:
        assert check["value"] == "not_configured"
        assert all("loss_weighting" not in r for r in rows)


@contextmanager
def peaks_across_resets():
    """Axolotl resets CUDA high water marks when it logs memory."""
    peaks = []
    original = torch.cuda.reset_peak_memory_stats

    def reset(device=None):
        peaks.append(torch.cuda.max_memory_allocated(device))
        original(device)

    with patch.object(torch.cuda, "reset_peak_memory_stats", reset):
        yield peaks
        peaks.append(torch.cuda.max_memory_allocated())


def consumed(batch, index, large):
    """Compare on the model device. Keep just three flags until after training."""
    ids = batch["input_ids"]
    n = 512 if large else (24, 40)[index % 2]
    start = 4 + index * (512 if large else 40)
    expected = torch.arange(start, start + n, device=ids.device)[None]
    labels = expected.clone()
    labels[:, :4] = -100
    mask = batch["attention_mask"]
    assert ids.shape == mask.shape == batch["labels"].shape == (1, n)
    return torch.stack((ids.eq(expected).all(), mask.eq(1).all(), batch["labels"].eq(labels).all()))


def stable_history(logs):
    assert [r["step"] for r in logs if "loss" in r] == list(range(1, 6))
    assert [r["step"] for r in logs if "train_loss" in r] == [5] and "train_loss" in logs[-1]
    return [{k: v for k, v in row.items() if k != "train_runtime" and "per_sec" not in k
             and not k.startswith("memory/")} for row in logs]


def check_xformers(operator, sample):
    result = operator(sample, sample, sample)
    torch.testing.assert_close(result, sample, rtol=0, atol=0)


@contextmanager
def watch_sort(trace):
    """Observe Inductor's returned callable without replacing the fork's compiled function."""
    from cut_cross_entropy import cce

    wrapper = torch._TorchCompileInductorWrapper
    original = wrapper.__call__

    def compile_graph(self, gm, inputs, **kw):
        sorts = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.argsort]
        if not sorts:
            return original(self, gm, inputs, **kw)
        node, = sorts
        stack = node.meta["stack_trace"]
        assert cce.__file__ in stack and "sort_logit_avg" in stack
        graph_id = len(trace["sort_graphs"])
        trace["sort_graphs"].append(trace["active_backward"])
        trace["sort_sources"].append((stack, gm.code))
        run = original(self, gm, inputs, **kw)

        def returned(*args):
            result = run(*args)
            indices, = result
            assert indices.dtype == torch.int32 and indices.ndim == 1
            trace["sort_returns"].append((trace["active_backward"], graph_id, indices.numel()))
            return result
        return returned

    with patch.object(wrapper, "__call__", compile_graph):
        yield


def check_sorts(trace, vocab):
    assert trace["sort_graphs"] == [0], "missing or repeated sort compilation"
    assert trace["sort_returns"] == [(i, 0, vocab) for i in range(10)], "missing compiled sort execution"
    assert len(trace["sort_sources"]) == 1
    stack, graph = trace["sort_sources"][0]
    assert '/cut_cross_entropy/cce.py", line 46, in sort_logit_avg' in stack and "torch.argsort" in graph
    assert len(trace["compiles"]) == 5
    assert all(unique > 0 and frames.get("total", 0) == frames.get("ok", 0)
               for frames, _, unique in trace["compiles"])


def check_memory(controls, captured, ordinary):
    assert len(controls) == 3
    peaks = []
    for arm in [*controls, captured, ordinary]:
        events = arm["events"]
        assert 2 < len(events) < LIMIT and events[0]["action"] == events[-1]["action"] == "snapshot"
        assert not any(e["action"] in ("oom", "snapshot") for e in events[1:-1])
        allocations = [e["size"] for e in events if e["action"] == "alloc"]
        assert allocations and min(allocations) > 0
        assert (max(allocations) >= LOGITS) == (arm is ordinary), "unexpected logits-sized allocation"
        assert arm["peak"] == max(arm["peaks"]) and arm["peak"] > arm["base"] >= 0
        peaks.append(arm["peak"] - arm["base"])
    assert peaks[4] - max(peaks[:3]) >= LOGITS, "ordinary CE allocation control was not visible"
    assert peaks[3] - min(peaks[:3]) <= LOGITS // 8


def cuda_evidence(file, *, fused, probe):
    """Match the host launch in each range to a kernel on the same process and device."""
    assert file.stat().st_size > 0
    db = sqlite3.connect(f"file:{file}?mode=ro", uri=True)
    waits = Counter()
    try:
        phases = dict()
        for label, begin, end, thread in db.execute(
            "SELECT coalesce(n.text,s.value),n.start,n.end,n.globalTid FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end>n.start"
        ):
            if label and label.startswith("rank0/"):
                assert label not in phases
                phases[label] = begin, end, thread
        required = {"rank0/init", "rank0/close", *(f"rank0/checkpoint/{i}" for i in (2, 4, 5)),
                    *(f"rank0/update/{i}" for i in range(5)),
                    *(f"rank0/{part}/{i}" for part in ("forward", "backward") for i in range(10))}
        if probe:
            required.add("rank0/probe")
        assert required <= phases.keys() and len({p[2] for p in phases.values()}) == 1
        assert db.execute("SELECT 1 FROM OSRT_API LIMIT 1").fetchone(), "missing OS runtime evidence"
        previous = phases["rank0/init"][1]
        for i in range(5):
            begin, end, _ = phases[f"rank0/update/{i}"]
            assert previous <= begin
            previous = begin
            for j in (2*i, 2*i+1):
                for part in ("forward", "backward"):
                    left, right, _ = phases[f"rank0/{part}/{j}"]
                    assert previous <= left < right <= end, "training launch in the wrong phase"
                    previous = right
            if probe and i == 4:
                left, right, _ = phases["rank0/probe"]
                assert previous <= left < right <= end
            previous = end
            if i + 1 in (2, 4, 5):
                left, previous, _ = phases[f"rank0/checkpoint/{i+1}"]
                assert end <= left
        assert previous <= phases["rank0/close"][0]
        # Include logging, callback and loader gaps between the nested ranges.
        window = phases["rank0/init"][0], phases["rank0/close"][1], phases["rank0/init"][2]
        attribution = []
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER", "OSRT_API"):
            host = table == "OSRT_API"
            correlation = "NULL" if host else "r.correlationId"
            chains = "OSRT_CALLCHAINS" if host else "CUDA_CALLCHAINS"
            for name, start, stop, tid, cid, chain in db.execute(
                f"SELECT s.value,r.start,r.end,r.globalTid,{correlation},r.callchainId FROM {table} r "
                "JOIN StringIds s ON s.id=r.nameId WHERE r.end>? AND r.start<? AND r.globalTid=?", window
            ):
                if not ("Synchronize" in name or "wait" in name.lower() or "mutex_lock" in name
                        or ("Memcpy" in name and "Async" not in name)):
                    continue
                assert host or cid is not None, "missing CUDA correlation"
                stack = tuple(row[0] for row in db.execute(
                    f"SELECT s.value FROM {chains} c JOIN StringIds s ON c.symbol=s.id "
                    "WHERE c.id=? ORDER BY c.stackDepth", (chain,)))
                assert stack and all(stack), "missing host call site"
                inside = [(b-a, label) for label, (a, b, _) in phases.items() if a <= start and stop <= b]
                if inside:
                    label = min(inside)[1]
                else:
                    previous = [(b, label) for label, (_, b, _) in phases.items() if b <= start]
                    label = "after/" + max(previous, default=(0, "start"))[1]
                attribution.append(dict(phase=label, api=table, call=name, stack=stack, globalTid=tid,
                                        process=tid >> 24, correlationId=cid, start=start, end=stop))
                waits[label, table, name, stack] += 1
        for label, (start, stop, tid) in phases.items():
            params = start, stop, tid
            kernels = list(db.execute(
                "SELECT DISTINCT k.correlationId,s.value FROM ("
                "SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME UNION ALL "
                "SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_DRIVER) r "
                "JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON r.correlationId=k.correlationId "
                "JOIN StringIds s ON k.demangledName=s.id WHERE r.start>=? AND r.end<=? AND r.globalTid=? "
                "AND (r.globalTid >> 24)=(k.globalPid >> 24) AND k.deviceId=0", params))
            if label.startswith(("rank0/forward/", "rank0/backward/")):
                assert kernels, f"no correlated CUDA launches in {label}"
                expected = ("_cce_lse_forward_kernel", "_indexed_neg_dot_forward_kernel") if "/forward/" in label else (
                    "_cce_backward_kernel",)
                for op in expected:
                    assert any(op in name for _, name in kernels) == fused, (op, label)
            if label == "rank0/probe" and isinstance(probe, str):
                assert kernels
                assert any("_cce_lse_forward_kernel" in k for _, k in kernels) == (probe == "labelled")
            if label.startswith(("rank0/forward/", "rank0/backward/", "rank0/probe")):
                for cid, name in kernels:
                    attribution.append(dict(phase=label, kernel=name, correlationId=cid, globalTid=tid,
                                            process=tid >> 24))
            for _, name in kernels:
                if "nccl" in name.lower():
                    waits[label, name] += 1
        file.with_suffix(".calls.json").write_text(json.dumps(attribution, indent=2))
        return dict(waits)
    finally:
        db.close()


def same(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True)


def compare(off, on):
    for key in ("losses", "weights", "gradients", "optimizer"):
        same(off[key], on[key])
    for key in ("inputs", "history", "compiles", "callbacks", "trainer", "dtype", "device",
                "sort_graphs", "sort_returns", "sort_sources"):
        assert off[key] == on[key], key
    assert not Counter(on["waits"]) - Counter(off["waits"]), "new training wait or collective"


def phase(name):
    return torch.cuda.nvtx.range("rank0/" + name) if torch.cuda.is_available() else nullcontext()


def example(index, large):
    n = 512 if large else (24, 40)[index % 2]
    start = 4 + index * (512 if large else 40)
    ids = list(range(start, start+n))
    return dict(input_ids=ids, labels=[-100]*4 + ids[4:], attention_mask=[1]*n)


def digest(batch):
    return hashlib.sha256(json.dumps(batch, sort_keys=True).encode()).hexdigest()


def __getattr__(name):
    """Axolotl loads this verification plugin only inside its training child."""
    if name != "WitnessPlugin":
        raise AttributeError(name)
    from axolotl.integrations.base import BasePlugin

    class WitnessPlugin(BasePlugin):
        def pre_model_load(self, cfg):
            self.options = json.loads(os.environ["CCE_CASE"])
            self.trace = dict(origins=installation(), probe_calls=0, probe_heads=0)
            if torch.cuda.is_available():
                torch.cuda.nvtx.range_push("rank0/init")

        def get_training_args(self, cfg):
            if cfg.cut_cross_entropy and not torch.cuda.is_available():
                return {"use_cpu": True}

        def add_callbacks_pre_trainer(self, cfg, model):
            # The next plugin is the example. Add only diagnostic options to
            # its public constructor call, keeping the actual callback class.
            from tensorquill.integrations import huggingface as hf

            create = hf.TensorQuillCallback

            def probe(model):
                with phase("probe"):
                    self.trace["probe_calls"] += 1
                    ids = torch.arange(4, 28, device=next(model.parameters()).device)[None]
                    kwargs = dict(labels=ids) if self.options["probe"] == "labelled" else dict(logits_to_keep=1)
                    result = model(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
                    self.trace["probe_shape"] = None if result.logits is None else tuple(result.logits.shape)

            def configured(**options):
                temporary.stop()
                assert options["batch_stats"] and options["shift_labels"]
                if not self.options["notes"]:
                    options.pop("batch_plan")
                    options["batch_stats"] = False
                if self.options["probe"]:
                    options.update(probe=probe, probe_every=5, probe_head=HEAD)
                options["layers"] = ["base_model.model.model.layers.0", "base_model.model.model.layers.1", HEAD]
                return create(**options)

            temporary = patch.object(hf, "TensorQuillCallback", configured)
            temporary.start()
            return []

        def post_trainer_create(self, cfg, trainer):
            assert bool(cfg.cut_cross_entropy) == self.options["fused"]
            observe(trainer, self.options, self.trace)

    return WitnessPlugin


def observe(trainer, options, trace):
    from cut_cross_entropy.cce import CCEParams, LinearCrossEntropyFunction
    from cut_cross_entropy.transformers.llama import cce_forward
    from peft import PeftModelForCausalLM
    from tensorquill.integrations.huggingface import TensorQuillCallback
    from torch._dynamo.utils import counters, get_compilation_metrics
    from transformers import LlamaForCausalLM, TrainerCallback

    model = trainer.model
    assert isinstance(model, PeftModelForCausalLM)
    base = model.get_base_model()
    assert isinstance(base, LlamaForCausalLM)
    head = base.lm_head
    assert type(head) is torch.nn.Linear and head.bias is None and not head.weight.requires_grad
    assert dict(model.named_modules())[HEAD] is head
    assert {k for k, p in model.named_parameters() if p.requires_grad} == ADAPTERS
    assert not trainer.args.torch_compile and trainer.args.gradient_accumulation_steps == 2
    assert trainer.accelerator.gradient_accumulation_steps == 1
    assert trainer.args.world_size == 1 and trainer.args.process_index == 0
    callbacks = trainer.callback_handler.callbacks
    callback, = [c for c in callbacks if type(c) is TensorQuillCallback]
    memory, cuda = options["memory"], torch.cuda.is_available()
    trace.update(inputs=[], consumed=[], sort_graphs=[], sort_returns=[], sort_sources=[], batches=[], gradients=[], weights=[], optimizer=[], losses=[], compiles=[],
                 callbacks=[type(c).__qualname__ for c in callbacks], trainer=type(trainer).__qualname__,
                 patched=base.forward.__func__ is cce_forward, device=str(head.weight.device),
                 dtype=str(head.weight.dtype), completed=[], waits={})
    assert trace["patched"] == options["fused"]
    if cuda:
        assert head.weight.is_cuda and head.weight.dtype == torch.bfloat16
    else:
        assert head.weight.device.type == "cpu"
        if not options["fused"]:
            assert head.weight.dtype == torch.float32

    def snapshot():
        if not memory:
            trace["weights"].append({k: v.detach().clone() for k, v in model.named_parameters()})
            trace["optimizer"].append(copy.deepcopy((trainer.optimizer.state_dict(), trainer.lr_scheduler.state_dict())))

    def count_head(module, inputs):
        if module.training:
            trace["batches"][-1]["head_calls"] += 1
        else:
            trace["probe_heads"] += 1
            assert inputs[0].shape[:2] == (1, 1)
            trace["hidden"] = inputs[0].detach().clone()
            trace["head_weight"] = module.weight.detach().clone()

    def at_model(module, args, kwargs):
        if module.training:
            trace["consumed"].append(consumed(kwargs, len(trace["consumed"]), memory))

    def forward(module, args, kwargs, output):
        if module.training:
            batch = trace["batches"][-1]
            batch.update(patched=module.forward.__func__ is cce_forward, labelled=kwargs.get("labels") is not None,
                         logits=None if output.logits is None else tuple(output.logits.shape))

    original = trainer.compute_loss
    collate = trainer.data_collator
    checkpoint = trainer._save_checkpoint
    train = trainer.train

    def collator(features):
        result = collate(features)
        batch = {k: result[k][0].tolist() for k in ("input_ids", "labels", "attention_mask")}
        trace["inputs"].append(digest(batch))
        return result

    def compute(model, inputs, return_outputs=False, num_items_in_batch=None):
        assert model.training and not return_outputs
        i = len(trace["batches"])
        batch = dict(head_calls=0, backward=False, node_backward=False)
        trace["batches"].append(batch)
        with phase(f"forward/{i}"):
            loss = original(model, inputs, num_items_in_batch=num_items_in_batch)
        node = loss_node(loss, LinearCrossEntropyFunction, CCEParams)
        batch["node"] = node is not None
        if node is not None:
            assert node.params.batch_shape == inputs["labels"].shape and node.params.shift == 1
            assert node.params.reduction == ("sum" if num_items_in_batch is not None else "mean")
            assert node.params.filter_eps is not None

            def returned(*_):
                assert trace.pop("active_backward") == i
                batch["node_backward"] = True

            node.register_prehook(lambda *_: trace.update(active_backward=i))
            node.register_hook(returned)
        if not memory:
            def scaled(grad):
                trace["losses"].append(loss.detach() * grad.detach())
            loss.register_hook(scaled)
        if cuda:
            torch.cuda.nvtx.range_push(f"rank0/backward/{i}")
        return loss

    def save(*args, **kwargs):
        with phase(f"checkpoint/{trainer.state.global_step}"):
            return checkpoint(*args, **kwargs)

    class StartClose(TrainerCallback):
        def on_train_end(self, *a, **kw):
            if cuda:
                torch.cuda.nvtx.range_push("rank0/close")

    class Observer(TrainerCallback):
        def on_train_begin(self, *a, **kw):
            if cuda:
                torch.cuda.nvtx.range_pop()
            snapshot()

        def on_step_begin(self, *a, **kw):
            if cuda:
                torch.cuda.nvtx.range_push(f"rank0/update/{trainer.state.global_step}")

        def on_substep_end(self, *a, **kw):
            if cuda:
                torch.cuda.nvtx.range_pop()
            trace["completed"].append(len(trace["batches"]))
            trace["batches"][-1]["backward"] = True

        def on_pre_optimizer_step(self, *a, **kw):
            self.on_substep_end()
            if not memory:
                trace["gradients"].append({k: p.grad.detach().clone() for k, p in model.named_parameters()
                                           if p.grad is not None})

        def on_step_end(self, *a, **kw):
            if cuda:
                torch.cuda.nvtx.range_pop()
            snapshot()
            trace["compiles"].append((dict(counters["frames"]), dict(counters["graph_break"]),
                                      counters["stats"]["unique_graphs"]))

        def on_train_end(self, *a, **kw):
            if cuda:
                torch.cuda.nvtx.range_pop()

    def run(*args, **kwargs):
        start, end = StartClose(), Observer()
        callbacks.insert(0, start)
        trainer.add_callback(end)
        if memory:
            torch.cuda.memory._record_memory_history(max_entries=LIMIT, stacks="python")
            torch.cuda.memory._snapshot()
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
        try:
            peaks_context = peaks_across_resets() if memory else nullcontext()
            sorts = watch_sort(trace) if options["fused"] and cuda else nullcontext()
            with peaks_context as peaks, sorts, base.register_forward_pre_hook(at_model, with_kwargs=True), \
                    base.register_forward_hook(forward, with_kwargs=True), head.register_forward_pre_hook(count_head), \
                    patch.object(trainer, "data_collator", collator), patch.object(trainer, "compute_loss", compute), \
                    patch.object(trainer, "_save_checkpoint", save):
                return train(*args, **kwargs)
        except BaseException as error:
            trace["exception"] = type(error).__name__, str(error)
            callback.close()
            raise
        finally:
            trainer.remove_callback(end)
            trainer.remove_callback(start)
            del trainer.train
            if memory:
                peak = max(peaks)
                torch.cuda.memory._snapshot()
                events = torch.cuda.memory._snapshot()["device_traces"][0]
                torch.cuda.memory._record_memory_history(None)
                trace["allocator"] = dict(base=allocated, peak=peak, peaks=peaks, events=events)
            trace["raw_history"] = json.loads(json.dumps(trainer.state.log_history, default=float))
            if "exception" not in trace:
                trace["history"] = stable_history(trace["raw_history"])
            trace["compile_errors"] = [str(m.fail_reason) for m in get_compilation_metrics() if m.fail_type]
            torch.save(trace, "training.pt")

    trainer.train = run


def fixture(folder, large):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(7)
    vocab = 32768 if large else 512
    words = ["<pad>", "<s>", "</s>", "<unk>"] + [str(i) for i in range(4, vocab)]
    tokenizer = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                            unk_token="<unk>").save_pretrained(folder)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=128, intermediate_size=256,
                                        num_hidden_layers=2, num_attention_heads=4, tie_word_embeddings=False,
                                        pad_token_id=0, use_cache=False, attention_dropout=0.0))
    model.save_pretrained(folder)
    with (folder / "train.jsonl").open("w") as out:
        for i in range(10):
            print(json.dumps(example(i, large)), file=out)


def launch(root, name, *, cuda, capture, fused, probe=None, memory=False, notes=True):
    import yaml

    folder = root / name
    folder.mkdir()
    model = root / ("large" if memory else "tiny")
    cfg = yaml.safe_load((SDK / "examples" / "axolotl_sft_lora.yaml").read_text())
    cfg["plugins"][:0] = ["_axolotl_cce_run.WitnessPlugin", CCE]
    cfg["datasets"][0]["path"] = str(model / "train.jsonl")
    cfg.update(base_model=str(model), cut_cross_entropy=fused, torch_compile=False, bf16=cuda or fused, fp16=False,
               sequence_len=512 if memory else 64, dataset_processes=1, dataloader_num_workers=0)
    (folder / "train.yaml").write_text(yaml.safe_dump(cfg))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ACCELERATE_", "TENSORQUILL_", "TORCH_COMPILE_"))}
    env.update(HF_HOME=str(folder / "cache"), AXOLOTL_DO_NOT_TRACK="1", DO_NOT_TRACK="1", HF_HUB_OFFLINE="1",
               WANDB_MODE="disabled", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(str(SDK / n) for n in ("src", "examples", "tests")),
               TORCHINDUCTOR_CACHE_DIR=str(folder / "inductor"), TRITON_CACHE_DIR=str(folder / "triton"),
               TORCH_LOGS="graph_breaks,recompiles", TQ_RECIPE_RUN_ID=name, TENSORQUILL_DIR=str(folder / "records"),
               CCE_CASE=json.dumps(dict(fused=fused, probe=probe, memory=memory, notes=notes)))
    if not capture:
        env["TENSORQUILL_DISABLED"] = "1"
    cmd = ["axolotl", "train", "train.yaml", "--launcher", "accelerate"]
    if cuda:
        cmd = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=process-tree",
               "--cudabacktrace=all:0", "--python-backtrace=cuda", "--osrt-backtrace-threshold=1000",
               "--export=sqlite", "-o", "cuda", *cmd]
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd.extend(["--", "--cpu"])
    print("launch", name, flush=True)
    with (folder / "run.log").open("w") as out:
        print(cmd, file=out, flush=True)
        done = subprocess.run(cmd, cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT)
    (folder / "exit").write_text(str(done.returncode))
    refusal = fused and not cuda
    assert (done.returncode != 0) == refusal and (folder / "training.pt").exists(), (
        name, (folder / "run.log").read_text()[-2000:])
    trace = torch.load(folder / "training.pt", map_location="cpu", weights_only=True)
    if refusal:
        exc, message = trace["exception"]
        assert trace["patched"] and exc == "RuntimeError" and not trace["completed"]
        assert "Cut Cross Entropy requires an ampere GPU or newer" in message, message
        print("CPU hardware refusal confirmed; fused execution unverified")
        return trace
    if cuda:
        assert (folder / "cuda.nsys-rep").stat().st_size
        trace["waits"] = cuda_evidence(folder / "cuda.sqlite", fused=fused, probe=probe)
    validate(folder, trace, capture=capture, fused=fused, memory=memory, probe=probe, notes=notes)
    return trace


def validate(folder, trace, *, capture, fused, probe=None, memory=False, notes=True):
    import tensorquill as tq
    from tensorquill.sink import read_end_marker

    assert trace["trainer"] == "AxolotlTrainer" and trace["callbacks"].count("TensorQuillCallback") == 1
    assert trace["patched"] == fused and not trace["compile_errors"] and len(trace["batches"]) == 10
    assert trace["completed"] == list(range(1, 11))
    assert trace["inputs"] == [digest(example(i, memory)) for i in range(10)]
    assert len(trace["consumed"]) == 10 and torch.stack(trace["consumed"]).all(), "changed model inputs"
    assert trace["history"] == stable_history(trace["raw_history"])
    intervals = [r for r in trace["history"] if "loss" in r]
    assert len(trace["compiles"]) == 5
    assert all(frames.get("total", 0) == frames.get("ok", 0) for frames, _, _ in trace["compiles"])
    if fused:
        check_dispatch(trace["batches"])
        check_sorts(trace, 32768 if memory else 512)
    else:
        for i, batch in enumerate(trace["batches"]):
            n = len(example(i, memory)["labels"])
            assert batch == dict(patched=False, node=False, logits=(1, n, 32768 if memory else 512),
                                 head_calls=1, labelled=True, backward=True, node_backward=False)
        try:
            check_dispatch(trace["batches"])
        except AssertionError as error:
            assert "missing fused dispatch" in str(error)
        else:
            raise AssertionError("ordinary CE passed the fused check")
    if memory:
        assert not any(trace[k] for k in ("weights", "optimizer", "gradients", "losses"))
    else:
        weights = trace["weights"]
        assert len(weights) == len(trace["optimizer"]) == 6 and len(trace["losses"]) == 10
        for a, b, gradients in zip(weights[:-1], weights[1:], trace["gradients"], strict=True):
            assert gradients.keys() == ADAPTERS and all(g.isfinite().all() for g in gradients.values())
            assert any(g.count_nonzero() for g in gradients.values())
            assert any(not torch.equal(a[k], b[k]) for k in ADAPTERS)
            assert all(b[k].isfinite().all() for k in ADAPTERS)
            assert a.keys() - ADAPTERS and all(torch.equal(a[k], b[k]) for k in a.keys() - ADAPTERS)
    assert trace["probe_calls"] == int(probe is not None)
    if not capture:
        assert not list((folder / "records").glob("*"))
        return
    path, = (folder / "records").glob("*.rank0.jsonl")
    marker = read_end_marker(path)
    assert marker["outcome"] == "closed"
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    assert {r["attempt"] for r in raw} == {marker["attempt"]}
    rows = [r for r in raw if r.get("seq") is None]
    assert [r["step"] for r in rows] == list(range(5))
    for i, r in enumerate(rows):
        assert (HEAD in r["layers"]) != fused
        assert len(r["layers"]) == (2 if fused else 3)
        if notes:
            assert r["microbatches"] == r["data"]["batches_counted"] == 2
            assert (r["data"]["input_tokens"], r["data"]["loss_tokens"]) == (
                (1024, 1016) if memory else (64, 56))
        else:
            assert "microbatches" not in r and "batch_plan" not in r
        if not memory:
            value = (trace["losses"][2*i] + trace["losses"][2*i+1]).item()
            assert tq.training_loss(r) == dict(name="train/loss", contributions=2, value=value)
            assert intervals[i]["loss"] == value
            for key, gradient in trace["gradients"][i].items():
                torch.testing.assert_close(r["grad_norms"][key], gradient.double().norm().item(),
                                           rtol=1e-5, atol=1e-6)
    check_weighting(rows, False)
    result = tq.build_evidence(raw)
    assert result["training_loss"]["known"] == 5
    if fused:
        layer, = [item for item in result["not_checked"] if item["check"] == "layers"]
        assert layer["modules"] == [HEAD] and layer["coverage"] == "partial"
    if probe:
        head, = [r["probe"]["head"] for r in rows if "probe" in r]
        bypassed = probe == "labelled"
        assert trace["probe_heads"] == int(not bypassed)
        assert trace["probe_shape"] == (None if bypassed else (1, 1, 512))
        check_head(head, HEAD, trace.get("hidden"), trace.get("head_weight"))
        assert result["head_trends"]["read"] == int(not bypassed)
        if bypassed:
            try:
                check_head(dict(head, norm=0.), HEAD, None, None)
            except AssertionError as error:
                assert "fabricated head" in str(error)
            else:
                raise AssertionError("accepted zero head substitute")
            check_dispatch(trace["batches"])
    (folder / "evidence.json").write_text(json.dumps(dict(
        weighting="independent numerator unavailable", recorded=result["kind_checks"]["loss_weighting_mismatch"],
        head=result.get("head_trends"), training_loss=result["training_loss"]), indent=2))


def check_step_zero(ordinary, fused):
    """Sanity against CE only. Repeated fused arms still have to match exactly."""
    assert ordinary["inputs"] == fused["inputs"]
    same(ordinary["weights"][0], fused["weights"][0])

    def relative(reference, actual, bound):
        norm = reference.double().norm()
        if norm == 0:
            same(reference, actual)
        else:
            assert (reference.double() - actual.double()).norm() / norm < bound

    relative(sum(ordinary["losses"][:2]), sum(fused["losses"][:2]), .02)
    a, b = ordinary["gradients"][0], fused["gradients"][0]
    assert a and a.keys() == b.keys()
    for key in a:
        relative(a[key], b[key], .05)


def suite(root, cuda):
    def matched(memory=False):
        prefix = "memory" if memory else "train"
        options = dict(cuda=cuda, fused=cuda, memory=memory)
        controls = [launch(root, f"{prefix}-off-{i}", capture=False, **options) for i in range(3)]
        observed = launch(root, f"{prefix}-on", capture=True, **options)
        for control in controls:
            compare(controls[0], control)
            compare(control, observed)
        if memory:
            ordinary = launch(root, "memory-ordinary", cuda=True, fused=False, capture=False, memory=True)
            assert ordinary["inputs"] == observed["inputs"]
            check_memory([t["allocator"] for t in controls], observed["allocator"], ordinary["allocator"])
        return observed

    trained = matched()
    unknown = launch(root, "no-notes", capture=True, cuda=cuda, fused=cuda, notes=False)
    ordinary = launch(root, "ordinary", capture=True, cuda=cuda, fused=False, probe="unlabelled")
    for key in ("losses", "gradients", "weights", "optimizer"):
        same(trained[key], unknown[key])
    if not cuda:
        compare(trained, ordinary)
        launch(root, "hardware-refusal", capture=True, cuda=False, fused=True)
        return
    check_step_zero(ordinary, trained)
    for kind in ("labelled", "unlabelled"):
        diagnostic = launch(root, kind, capture=True, cuda=True, fused=True, probe=kind)
        for key in ("losses", "gradients", "weights", "optimizer"):
            same(trained[key], diagnostic[key])
    fixture(root / "large", True)
    matched(memory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", DO_NOT_TRACK="1", AXOLOTL_DO_NOT_TRACK="1")
    assert sys.platform == "linux" and sys.version_info[:3] == (3, 12, 3)
    pins = {"torch": "2.15.0+cu130" if args.cuda else "2.15.0+cpu", "axolotl": "0.22.0",
            "transformers": "5.27.0", "trl": "1.19.0", "accelerate": "1.16.0", "peft": "0.22.0",
            "datasets": "5.2.0", "tokenizers": "0.23.3", "huggingface-hub": "2.4.0", "fsspec": "2026.9.0",
            "pyarrow": "26.0.1", "numpy": "2.3.5", "pytest": "9.2.0", FORK: "0.3.3",
            "bitsandbytes": "0.50.2", "liger-kernel": "0.8.5"}
    if args.cuda:
        assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
        device = torch.cuda.get_device_properties(0)
        assert "H100" in device.name and 78 <= device.total_memory / 2**30 <= 81
        pins["torchao"] = "0.18.0"
        for package in ("torchao", "xformers.ops", "bitsandbytes", "liger_kernel"):
            import_module(package)
        ops = import_module("xformers.ops")
        assert import_module("xformers._cpp_lib")._cpp_library_load_exception is None
        check_xformers(ops.memory_efficient_attention,
                       torch.ones((1, 16, 1, 64), dtype=torch.bfloat16, device="cuda"))
        with (root / "gpu.txt").open("w") as f:
            subprocess.run(["nvidia-smi"], check=True, stdout=f)
    else:
        assert not torch.cuda.is_available()
    for package, expected in pins.items():
        assert metadata.version(package) == expected, (package, metadata.version(package), expected)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    with (root / "versions.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], check=True, stdout=f)
    (root / "origins.json").write_text(json.dumps(installation(), indent=2))
    fixture(root / "tiny", False)
    suite(root, args.cuda)
    print("Training checks passed. Independent token-loss numerator unavailable.")


if __name__ == "__main__":
    main()
