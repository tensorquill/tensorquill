"""Compare fresh optimized BF16 LoRA controls, the Trainer callback and dedicated monitor on one CUDA device.

From sdk/ use PYTHONPATH=src with HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8.
Run python -B tests/_unsloth_run.py --out NEW_DIRECTORY. See UNSLOTH.md for the matrix.
Each trial checks the exact pinned stack and restores its own intermediate checkpoint.
Only the instrumented trial examines per-forward autograd nodes, gradients and GPU events.
A timing result alone cannot establish dispatch or compatibility.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import weakref
from collections import Counter
from contextlib import contextmanager, nullcontext
from importlib import metadata
from pathlib import Path

SDK = Path(__file__).resolve().parents[1]
PINS = {"unsloth": "ab0478ad7adb15b78b8b434d3c6936550a1106b7", "unsloth_zoo": "d768b1ca507e4202581342f0ae7de74b08fac1f5",
        "trl": "1.19.0", "peft": "0.22.0", "transformers": "5.27.1", "datasets": "5.2.0", "accelerate": "1.16.0",
        "torch": "2.15.0"}  # what the owner's run must show: commits of the two installed from git, then versions
FIRST = ("peft", "transformers", "trl")  # what Unsloth must be imported before
FAST = {"apply_qkv": "apply_lora_qkv", "apply_o": "apply_lora_o"}
EXPECTED = {"LoRA_QKV": 2, "LoRA_W": 2, "LoRA_MLP": 2, "UnslothFusedLoss": 1}  # in one training forward of two blocks
CHECKPOINT_EXPECTED = dict(EXPECTED, UnslothRoutingCheckpointFunction=2, checkpoint_forwards=2,
                           checkpoint_recomputations=2)
CHECKPOINT_ENV = {"UNSLOTH_GC_KEEP_LAYERS": "0"}
CLASSES = {"LlamaAttention": "LlamaAttention_fast_forward", "LlamaDecoderLayer": "LlamaDecoderLayer_fast_forward",
           "LlamaModel": "LlamaModel_fast_forward"}
TRAINER = {"_inner_training_loop": "_fast_inner_training_loop", "training_step": "_unsloth_training_step"}
MODELS = {"tiny": (32, 64), "wide": (256, 512)}  # width and MLP width; "wide" only when the tiny one cannot be fitted
FALLBACK = (1.6e-2, 1e-5)  # rtol, atol: torch.testing.assert_close's default for bfloat16, see the docstring
WAITS = ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy")


def native_waits(events, training_tid):
    """Kineto can associate worker calls with the same logical thread as the optimizer.
    Count CUDA runtime events by native resource ID and keep the other threads visible."""
    training, background = Counter(), Counter()
    launched = False
    for event in events:
        if event.name == "cudaLaunchKernel" and event.device_resource_id == training_tid:
            launched = True
        if event.name in WAITS:
            assert event.device_resource_id is not None, "waits: missing native thread identity"
            counts = training if event.device_resource_id == training_tid else background
            counts[event.name] += 1
    assert launched, "waits: missing training thread CUDA trace"
    return dict(training), dict(background)


def _imported(names):
    """Which of `names` this process has imported: an entry of None in `sys.modules` is an import refused."""
    return sorted({name.split(".")[0] for name, module in list(sys.modules.items()) if module is not None}
                  & set(names))


_CE = "GeneratedBackwardFor_unsloth_zoo_fused_linear_ce_v2_default"
# Pinned fast_lora.py call, _apply and each projection's forward site. Ordinary module fallbacks
# enter the same outer functions but never these seven lora_first_addmm operations.
_SITES = {
    "LoRA_QKV": ("2188, in apply_lora_qkv", (1904, 1907, 1910)),
    "LoRA_W": ("2362, in apply_lora_o", (2260,)),
    "LoRA_MLP": ("1626, in apply_lora_mlp_swiglu", (1120, 1131, 1164)),
}


def _compiled_block(module):
    expected = Counter((caller, "46, in _apply", f"{line}, in forward")
                       for caller, lines in _SITES.values() for line in lines)
    frames = re.compile(r'^\s*File "[^"\n]*/unsloth/kernels/fast_lora\.py", line (\d+, in \w+)$', re.MULTILINE)
    found = Counter(tuple(frames.findall(node.meta.get("stack_trace") or ""))
                    for node in module.graph.nodes
                    if node.op == "call_function" and str(node.target) == "unsloth.lora_first_addmm.default")
    return found == expected


@contextmanager
def observe_lowerings(compiler):
    """Identify complete AOT forward bodies. Compiling a graph alone proves no execution."""
    lowered = {}
    original = compiler._log_fw_bw_graphs

    def observe(fw_module, bw_module, maybe_subclass_meta, fw_metadata, aot_config):
        result = original(fw_module, bw_module, maybe_subclass_meta, fw_metadata, aot_config)
        key = aot_config.aot_id
        lowered[key] = fw_metadata if key not in lowered and _compiled_block(fw_module) else None
        return result

    compiler._log_fw_bw_graphs = observe
    try:
        yield lowered
    finally:
        compiler._log_fw_bw_graphs = original


@contextmanager
def observe_checkpoint_dispatch(compiler, compiled):
    """Checkpoint nodes hide their bodies. Count completed calls to the exact qualified Inductor graphs."""
    lower, call = compiler._compile_fx_inner, compiled.__call__
    qualified = {}
    forward, replay = Counter(), Counter()

    def observe(gm, *args, **kwargs):
        inference = kwargs.get("is_inference")
        valid = kwargs.get("is_backward") is False and type(inference) is bool and _compiled_block(gm)
        graph = lower(gm, *args, **kwargs)
        qualified.pop(id(graph), None)
        if valid and isinstance(graph, compiled):
            qualified[id(graph)] = weakref.ref(graph), inference
        return graph

    def dispatch(graph, *args, **kwargs):
        result = call(graph, *args, **kwargs)
        entry = qualified.get(id(graph))
        if entry and entry[0]() is graph:
            if entry[1]:
                forward.update((*_SITES, "checkpoint_forwards"))
            else:
                replay["checkpoint_recomputations"] += 1
        return result

    compiler._compile_fx_inner, compiled.__call__ = observe, dispatch
    try:
        yield forward, replay
    finally:
        compiler._compile_fx_inner, compiled.__call__ = lower, call


def executed(loss, lowered=None, ce_delta=None) -> Counter:
    """How often each autograd Function ran in the forward that made `loss`, read from its graph: names only, on the
    host, before `backward`, so nothing waits for the device."""
    seen, stack, names = set(), [loss.grad_fn], Counter()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        name = node.name()
        if name.endswith("Backward"):
            names[name[: -len("Backward")]] += 1
        if name == "CompiledFunctionBackward" and lowered is not None:
            cls = getattr(type(node), "_forward_cls", None)
            metadata = lowered.get(getattr(cls, "_aot_id", None))
            if metadata is not None and metadata is getattr(cls, "metadata", None):
                names.update(_SITES.keys())
                names["compiled_lora_blocks"] += 1
        stack.extend(next_node for next_node, _ in node.next_functions)
    if ce_delta is not None:
        names["ce_calls"] = ce_delta
    return names


def check_active(graphs, bound, expected):
    """Each microbatch ran each optimized Function as often as `expected` says, and each layer binds the fast paths."""
    assert graphs and bound, "active: empty dispatch trace or layer bindings"
    for at, graph in enumerate(graphs):
        if graph.get("CompiledFunction"):
            assert graph.get("compiled_lora_blocks") == graph["CompiledFunction"] == len(bound), (
                f"active: microbatch {at} lacks proof for each compiled LoRA block")
        for name, want in expected.items():
            if name == "UnslothFusedLoss" and graph.get(_CE):
                assert not graph.get(name) and graph.get("ce_calls") == want, (
                    f"active: microbatch {at} lacks a matching fused linear CE call")
                name = _CE
            assert graph.get(name, 0) == want, f"active: microbatch {at} ran {name} {graph.get(name, 0)} times, not {want}"
    for at, layer in enumerate(bound):
        for slot, fast in FAST.items():
            assert layer[slot] == fast, f"active: layer {at} binds {layer[slot]} as {slot}, not {fast}"


def _close(one, two, name, rtol, atol):
    import torch

    difference = (one.double() - two.double()).abs().max().item() if one.numel() else 0.0
    assert one.shape == two.shape and torch.allclose(one, two, rtol=rtol, atol=atol, equal_nan=True), (
        f"parity: {name} differs by {difference:.3g}")


def check_trace(off, again, on, expected, rtol=0.0, atol=0.0):
    """Three optimized fits: without the capture, again without it, and with it. Each ran the optimized path, kept its
    frozen weights, moved every adapter and holds one set of every adapter's gradients for each update it made; the
    other two ran as many microbatches as the first and agree with it in each microbatch's loss, each update's
    gradients and the trained adapters."""
    for fit, run in (("off", off), ("again", again), ("on", on)):
        check_active(run["graphs"], run["bound"], expected)
        assert len(run["graphs"]) == len(run["steps"]) == len(run["losses"]), f"active: incomplete {fit} trace"
        assert not run["frozen_changed"], f"frozen: in {fit}, {', '.join(run['frozen_changed'])} changed"
        still = sorted(name for name, moved in run["moved"].items() if not moved > 0)
        assert not still, f"adapters: in {fit}, {', '.join(still)} did not move"
        updates = len(set(run["steps"]))
        assert len(run["gradients"]) == updates, (
            f"gradients: {fit} holds {len(run['gradients'])} set(s) of gradients for {updates} update(s)")
        for at, grads in enumerate(run["gradients"]):
            assert sorted(grads) == sorted(run["trained"]), (
                f"gradients: in {fit}, update {at} holds {len(grads)} of {len(run['trained'])} adapters' gradients")
    for fit, other in (("again", again), ("on", on)):
        assert len(other["losses"]) == len(off["losses"]), (
            f"microbatches: {fit} ran {len(other['losses'])} microbatch(es), off ran {len(off['losses'])}")
        assert len(other["gradients"]) == len(off["gradients"]), (
            f"updates: {fit} made {len(other['gradients'])} update(s), off made {len(off['gradients'])}")
        assert off["steps"] == other["steps"], f"groups: {fit} grouped its microbatches differently"
        for key in ("compiled_lora_blocks", _CE, "checkpoint_forwards", "checkpoint_recomputations"):
            assert [g.get(key) for g in off["graphs"]] == [g.get(key) for g in other["graphs"]], (
                f"active: {fit} changed optimized dispatch")
        for field in ("rng", "inputs", "initial", "versions", "outcomes"):
            if field in off:
                assert off[field] == other[field], f"{field}: {fit} differs"
        for field in ("waits", "breaks", "recompiles"):
            if field in off:
                assert off[field] == again[field], f"{field}: controls differ, comparison inconclusive"
                assert off[field] == other[field], f"{field}: {fit} differs"
        for at, (one, two) in enumerate(zip(off["losses"], other["losses"], strict=True)):
            _close(one, two, f"loss of microbatch {at}", rtol, atol)
        for at, (one, two) in enumerate(zip(off["gradients"], other["gradients"], strict=True)):
            for name in one:
                _close(one[name], two[name], f"gradient of {name} at update {at}", rtol, atol)
        for name in off["trained"]:
            _close(off["trained"][name], other["trained"][name], name, rtol, atol)


def check_losses(records, counts, *, start=0):
    """One record for each update, numbered from 0, each with the loss of every microbatch the fit ran for it."""
    import tensorquill as tq

    numbers, want = [r["step"] for r in records], list(range(start, start + len(counts)))
    assert numbers == want, f"steps: the records are numbered {numbers}, not {want}"
    for at, (record, want) in enumerate(zip(records, counts, strict=True)):
        found = (tq.training_loss(record) or {}).get("contributions")
        assert found == want, f"losses: update {at} has {found} contribution(s), not {want}"


def check_hooks(records, blocks, bypassed):
    """Each watched block is in every record; a head that the fused loss bypasses is in none, and the evidence says so."""
    import tensorquill as tq

    for block in blocks:
        missing = [record.get("step") for record in records if block not in record.get("layers", {})]
        assert len(missing) < len(records), f"hooks: {block} is in no record"
        assert not missing, f"hooks: {block} is missing from the records of steps {missing}"
    for head in bypassed:
        called = [at for at, record in enumerate(records) if head in record.get("layers", {})]
        assert not called, f"hooks: {head} was called in records {called}, so the fused loss did not bypass it"
    entry = next((n for n in tq.build_evidence(records).get("not_checked", []) if n.get("check") == "layers"), None)
    unread = set(entry["modules"]) if entry else set()
    extra, absent = sorted(unread - set(bypassed)), sorted(set(bypassed) - unread)
    assert not extra, f"hooks: not_checked names {', '.join(extra)} as unread, which should have been read"
    assert not absent, f"hooks: not_checked does not name {', '.join(absent)} as unread, though nothing calls it"


def take_out(decline, model):
    """The deliberate break: `decline` gives the layers' fused kernels back and says how many; none is refused."""
    given = decline(model)
    assert given, "break: the break did not take: no layer gave its fused LoRA kernels back"
    return given


def _versions():
    """Each package's version, and for one installed from git the commit its install record names (PEP 610)."""
    found = {}
    for name in ("unsloth", "unsloth_zoo", "trl", "peft", "transformers", "accelerate", "datasets", "torch", "triton"):
        try:
            record = json.loads(metadata.distribution(name).read_text("direct_url.json") or "{}")
            found[name] = record.get("vcs_info", {}).get("commit_id") or metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def check_history(records, start, updates, batching):
    """The fixed seven-token conversations have three supervised tokens each, even after flattening."""
    docs = {"packed": 4, "padding_free": 2, "unpacked": 1}[batching]
    assert [r["step"] for r in records] == list(range(start, updates)), "steps: missing or reordered attempts"
    saved = [r["step"] for r in records if "save" in r.get("checkpoint", {})]
    assert saved == [i for i in (updates // 2 - 1, updates - 1) if i >= start], "save: wrong completed checkpoints"
    if start:
        assert records[0]["resume_position"]["source"] == "tensorquill", "save: progress not restored"
        assert records[0]["resume_position"]["trainer_next_step"] == start, "save: wrong restore point"
    for row in records:
        count = 1 if row["step"] == updates - 1 else 2
        assert row["microbatches"] == row["training_loss"]["contributions"] == count
        assert row["diagnostic_context"]["outcome"] == "applied"
        group, = row["batch_units"]["groups"]
        assert (group["rows"], group["examples"]) == (count, count * docs)
        assert row["data"]["non_pad_tokens"] == 7 * count * docs
        assert row["data"]["loss_tokens"] == 3 * count * docs
        if docs > 1:
            notes = row["data"]["packed"]
            assert len(notes) == count
            for note in notes:
                for field, expected in (("first_token", docs - 1), ("position", 7 * docs)):
                    assert note[field] == {"checked": expected, "violations": 0, "reasons": []}


def _child(mode, out, args):
    """Run one fresh process. Instrumented checks and wall-time trials are separate."""
    early = _imported(FIRST)
    assert not early, f"order: {', '.join(early)} imported before unsloth"
    import unsloth  # noqa: F401
    import torch
    from transformers import Trainer, TrainerCallback
    from transformers.models.llama import modeling_llama
    from torch._dynamo.utils import counters, get_compilation_metrics
    import tensorquill as tq
    from tensorquill.integrations.huggingface import TensorQuillCallback
    from tensorquill.integrations.unsloth import monitor

    sys.path.insert(0, str(SDK / "examples"))
    from unsloth_sft_lora import build_trainer

    torch.use_deterministic_algorithms(True)
    folder = out / ("resume" if args.restore else "initial") / mode
    selected = out / "initial" / mode / f"checkpoint-{args.updates // 2}" if args.restore else None
    os.environ["TENSORQUILL_DIR"] = str(folder / "records")
    trainer = build_trainer(folder, out / "base", updates=args.updates, batching=args.batching,
                            checkpointing=args.checkpointing)
    assert trainer.args.device.type == "cuda" and trainer.args.world_size == 1
    if mode == "broken":
        from unsloth.models.llama import _decline_fused_lora_for_fsdp
        take_out(_decline_fused_lora_for_fsdp, trainer.model)
    params = dict(trainer.model.named_parameters())
    trainable = [k for k, p in params.items() if p.requires_grad]
    assert trainable and all("lora_" in k for k in trainable)
    start, calls = {}, []
    losses, graphs, steps, gradients, inputs_seen, outcomes, saves = [], [], [], [], [], [], []

    class Observer(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            start.update({k: p.detach().clone() for k, p in params.items()})

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if not timing:
                gradients.append({k: params[k].grad.detach().clone() for k in trainable})

        def on_optimizer_step(self, args, state, control, optimizer, **kwargs):
            outcomes.append(optimizer.step_was_skipped)

        def on_step_end(self, args, state, control, **kwargs):
            if control.should_save:
                self.saving = time.perf_counter()

        def on_save(self, args, state, control, **kwargs):
            saves.append((state.global_step, time.perf_counter() - self.saving))

    timing = args.timing
    active = False
    compute_loss = trainer.compute_loss
    step = trainer.training_step

    def observe(model, inputs, *a, **kw):
        nonlocal active
        if not model.training:
            return compute_loss(model, inputs, *a, **kw)
        inputs_seen.append((inputs["input_ids"].clone(), inputs["labels"].clone()))
        calls.append(Counter())
        if args.checkpointing:
            forward.clear()
        active = True
        before = fused_linear.CALLS["ce"]
        try:
            loss = compute_loss(model, inputs, *a, **kw)
        finally:
            active = False
        delta = fused_linear.CALLS["ce"] - before
        graph = executed(loss[0] if isinstance(loss, tuple) else loss, lowered, delta)
        if args.checkpointing:
            graph.update(forward)
            replay.clear()  # Discard training-graph calls made during compilation of the first forward.
        graphs.append(graph)
        return loss

    def observe_step(*a, **kw):
        steps.append(trainer.state.global_step)
        loss = step(*a, **kw)
        if args.checkpointing:
            assert len(graphs) == len(steps), "active: expected one checkpointed loss per training step"
            graphs[-1].update(replay)
        losses.append(loss.detach().clone())
        return loss

    layers = trainer.model.base_model.model.model.layers
    witness = nullcontext()
    if not timing:
        from unsloth_zoo.fused_losses import fused_linear
        if args.checkpointing:
            from torch._inductor import compile_fx
            from torch._inductor.output_code import CompiledFxGraph

            witness = observe_checkpoint_dispatch(compile_fx, CompiledFxGraph)
        else:
            from torch._functorch._aot_autograd import graph_compile

            witness = observe_lowerings(graph_compile)

        trainer.compute_loss, trainer.training_step = observe, observe_step
        for name, module in [("lm_head", trainer.model.base_model.model.lm_head),
                             *((f"layer {at}", layer) for at, layer in enumerate(layers))]:
            module.register_forward_hook(lambda *_, name=name: calls[-1].update([name]) if active else None)
    bound = [{slot: getattr(getattr(layer.self_attn, slot), "__name__", None) for slot in FAST} for layer in layers]
    names = {**{c: getattr(modeling_llama, c).forward.__name__ for c in CLASSES},
             **{m: getattr(Trainer, m).__name__ for m in TRAINER}}
    options = dict(run_id="unsloth-sft-lora", batch_stats=True, shift_labels=True, metrics=True, every=1)
    callback = TensorQuillCallback(**options) if mode == "callback" else None
    if callback:
        trainer.add_callback(callback)
    attachment = monitor(trainer, **options) if mode in ("on", "broken") else nullcontext()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    try:
        with (attachment as status,
              witness as lowered,
              (nullcontext() if timing else torch.profiler.profile(activities=activities)) as profile):
            if args.checkpointing and not timing:
                forward, replay = lowered
                lowered = None
            if status is not None:
                assert status["attached"] and status["batching"] == args.batching, status
            trainer.add_callback(Observer())
            trainer.train(resume_from_checkpoint=str(selected) if selected else None)
    finally:
        if callback:
            callback.close()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    peak = torch.cuda.max_memory_allocated()
    events = profile.events() if profile else []
    kernels = sorted({e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA})
    waits, background = native_waits(events, threading.get_native_id()) if profile else (None, None)
    frames = Counter((m.co_filename, m.co_name, m.co_firstlineno) for m in get_compilation_metrics()
                     if m.co_filename and getattr(m, "is_forward", True))
    end = {k: p.detach().clone() for k, p in params.items()}
    records = tq.load_records(folder / "records" / "unsloth-sft-lora.rank0.jsonl") if callback or status else None
    torch.save(dict(
        bound=bound, names=names, graphs=graphs, steps=steps, versions=_versions(), status=status,
        losses=[t.float().cpu() for t in losses], rng=(torch.get_rng_state().tolist(), torch.cuda.get_rng_state().tolist()),
        inputs=[(ids.tolist(), labels.tolist()) for ids, labels in inputs_seen],
        initial={k: t.cpu().contiguous().view(torch.uint8).numpy().tobytes() for k, t in start.items()},
        gradients=[{k: g.float().cpu() for k, g in grads.items()} for grads in gradients],
        trained={k: end[k].float().cpu() for k in trainable},
        moved={k: (end[k].float() - start[k].float()).abs().max().item() for k in trainable},
        frozen_changed=[k for k in params if k not in trainable and not torch.equal(start[k], end[k])],
        kernels=kernels, waits=waits, background_waits=background, frames=dict(counters["frames"]), calls=[dict(entry) for entry in calls],
        breaks=sum(counters["graph_break"].values()), recompiles=sum(frames.values()) - len(frames),
        peak_memory=peak, saves=saves, elapsed=elapsed, outcomes=outcomes, records=records,
    ), folder / "trace.pt")
    return 0


def _base(model, folder):
    """The tiny Llama and tokenizer of the TRL recipe, or the same Llama at the widths `MODELS` gives, saved for the fits."""
    import torch
    from transformers import LlamaForCausalLM

    sys.path.insert(0, str(SDK / "examples"))
    from framework_check import sft_inputs, tiny_lm

    config = tiny_lm().config
    config.hidden_size, config.intermediate_size = MODELS[model]
    config.head_dim = config.hidden_size // config.num_attention_heads  # set at the config's creation, not derived
    torch.manual_seed(17)
    LlamaForCausalLM(config).save_pretrained(folder)
    sft_inputs([0])["processing_class"].save_pretrained(folder)


def fit_failed(mode, returncode, output, log):
    """The refusal of a fit that did not exit 0: how it ended, the last line of its log as written, and the log."""
    lines = output.strip().splitlines()
    ended = f"was killed by signal {-returncode}" if returncode < 0 else f"exited {returncode}"
    said = f"the last line of its log is {lines[-1]!r}" if lines else "it printed nothing"
    return f"{mode}: the fit {ended}; {said}; its whole output is in {log}"


def _batching_env(batching):
    """Keep flattened rows free of bucket padding and pack all documents in one shard."""
    if batching == "unpacked":
        return {}
    env = {"UNSLOTH_BLOCK_CUDAGRAPHS_BUCKETS": "0"}
    if batching == "packed":
        env["UNSLOTH_DATASET_NUM_PROC"] = "1"
    return env


def _fits(out, args, restore):
    import torch

    runs = {}
    phase = "resume" if restore else "initial"
    for mode in ("off", "again", "callback", "broken" if args.broken else "on"):
        command = [sys.executable, "-B", __file__, "--child", mode, "--out", str(out),
                   "--updates", str(args.updates), "--batching", args.batching]
        for flag, chosen in (("--restore", restore), ("--timing", args.timing), ("--checkpointing", args.checkpointing)):
            if chosen:
                command.append(flag)
        env = {**os.environ, **_batching_env(args.batching)}
        if args.checkpointing:
            env.update(CHECKPOINT_ENV)
        if not args.timing:
            # A cache hit skips AOT lowering, so no forward witness would be available for this child.
            env["TORCHINDUCTOR_CACHE_DIR"] = str(out / phase / mode / "inductor")
        done = subprocess.run(command, cwd=SDK, capture_output=True, text=True, env=env)
        log = out / f"{phase}-{mode}.log"
        log.write_text(done.stdout + done.stderr, encoding="utf-8")
        assert done.returncode == 0, fit_failed(mode, done.returncode, done.stdout + done.stderr, log)
        runs[mode] = torch.load(out / phase / mode / "trace.pt", weights_only=False)
    return runs


def _verify(runs, args, start, report):
    import torch

    last = runs["broken" if args.broken else "on"]
    expected = CHECKPOINT_EXPECTED if args.checkpointing else EXPECTED
    n = args.updates - start
    counts = [2] * (n - 1) + [1]
    expected_steps = [step for step in range(start, args.updates) for _ in range(2)][:-1]
    report["fits"] = {mode: {k: run[k] for k in ("names", "bound", "steps", "calls", "kernels", "waits", "background_waits", "frames",
                        "peak_memory", "versions", "status", "outcomes", "breaks", "recompiles", "saves", "elapsed")}
                      for mode, run in runs.items()}
    for mode, run in runs.items():
        assert run["versions"] == runs["off"]["versions"]
        assert run["outcomes"] == [False] * n, f"attempts: {mode} missed an update"
        assert [step for step, _ in run["saves"]] == [i for i in (args.updates // 2, args.updates) if i > start]
        assert not run["frozen_changed"] and run["moved"] and min(run["moved"].values()) > 0
        assert run["rng"] == runs["off"]["rng"] and run["initial"] == runs["off"]["initial"]
        if args.timing:
            report["fits"][mode]["ms_per_step"] = 1000 * run["elapsed"] / n
        else:
            assert run["steps"] == expected_steps, f"groups: {mode} had {run['steps']}"
            assert run["kernels"], f"active: no GPU kernels for {mode}"
            for name, want in {**CLASSES, **TRAINER}.items():
                assert run["names"][name] == want, f"active: {name} is {run['names'][name]}, not {want}"
            check_active(run["graphs"], run["bound"], expected)
            assert run["calls"] == [{"layer 0": 1, "layer 1": 1}] * sum(counts), f"hooks: {run['calls']}"
    check_history(last["records"], start, args.updates, args.batching)
    control_peak = max(runs[k]["peak_memory"] for k in ("off", "again"))
    assert last["peak_memory"] <= control_peak + (64 << 20), "memory: monitor exceeded 64 MiB allowance"
    if args.timing:
        report["off_spread_ms_per_step"] = abs(runs["off"]["elapsed"] - runs["again"]["elapsed"]) * 1000 / n
        tokens = sum(row["data"]["non_pad_tokens"] for row in last["records"])
        for mode, run in runs.items():
            report["fits"][mode]["valid_tokens_per_second"] = tokens / run["elapsed"]
        return
    try:
        check_trace(runs["off"], runs["again"], runs["off"], expected)
        exact = True
    except AssertionError as refusal:
        if not str(refusal).startswith("parity:"):
            raise
        exact = False
    report["bit_exact"] = exact
    for run in (runs["callback"], last):
        check_trace(runs["off"], runs["again"], run, expected, *((0.0, 0.0) if exact else FALLBACK))
        records = run["records"]
        check_losses(records, counts, start=start)
        blocks = sorted(records[0].get("layers", {}))
        assert len(blocks) == 2, f"hooks: the first record holds {blocks}"
        check_hooks(records, blocks, bypassed=[])
        for row, losses in zip(records, torch.stack(run["losses"]).split(counts), strict=True):
            assert row["training_loss"]["value"] == losses.sum().item(), f"losses: step {row['step']}"
    report["losses"] = {mode: [t.item() for t in run["losses"]] for mode, run in runs.items()}
    report["operations"] = [{k: graph[k] for k in (*expected, _CE, "ce_calls", "compiled_lora_blocks") if k in graph}
                            for graph in last["graphs"]]


def main(argv=None):
    """Invalid arguments or disabled assertions exit 2 before any report is written.
    The parent records its verdict in report.json and exits 0 on success, 1 on refusal or 2 for a missing package.
    """
    parser = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--break", dest="broken", action="store_true")
    parser.add_argument("--batching", choices=("unpacked", "packed", "padding_free"), default="unpacked")
    parser.add_argument("--updates", type=int, choices=(20, 120), default=20)
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--restore", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--child", choices=("off", "again", "callback", "on", "broken"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("qualification requires assertions enabled. Remove -O or -OO and unset PYTHONOPTIMIZE")
    out = Path(args.out).resolve()
    if args.child:
        return _child(args.child, out, args)
    out.mkdir(parents=True)
    report = {"passed": False, "missing": [], "refused": None}
    try:
        assert not (args.broken and "UNSLOTH_FORCE_FUSED_LORA" in os.environ), (
            "environment: UNSLOTH_FORCE_FUSED_LORA is set, and --break is refused whenever it is, so that the run's "
            "result cannot depend on it (at 1, Unsloth gives no fused kernel back); unset it")
        assert not (args.broken and args.timing), "timing: disable --timing for the dispatch break"
        assert os.environ.get("UNSLOTH_ASYNC_CHECKPOINT", "0").strip().lower() in ("", "0", "off", "false", "no"), (
            "save: the synchronous trial requires asynchronous saving to be off")
        early = _imported(FIRST)
        assert not early, f"order: {', '.join(early)} imported before unsloth"
        try:
            importlib.import_module("unsloth")
        except ImportError as error:
            report["missing"].append(error.name or "unsloth")
            return 2
        import torch

        report["versions"] = versions = _versions()
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "device: no CUDA device with bfloat16"
        assert all((versions[k] or "").split("+")[0] == v for k, v in PINS.items()), f"pins: {versions}"
        report.update(batching=args.batching, updates=args.updates, checkpointing=args.checkpointing,
                      timing=args.timing, seed=17, optimizer="adamw_torch", precision="bf16", max_length=32,
                      accumulation=2, device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                      revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SDK, text=True).strip())
        if args.batching != "unpacked":
            report["batching_env"] = _batching_env(args.batching)
        if args.checkpointing:
            report["checkpointing_env"] = CHECKPOINT_ENV
        for model in MODELS:
            _base(model, out / model / "base")
            try:
                runs = _fits(out / model, args, False)
                break
            except AssertionError as refusal:
                if model != "tiny" or not str(refusal).startswith("off:"):
                    raise
                report["tiny"] = str(refusal)
        report["model"] = model
        _verify(runs, args, 0, report)
        resumed = _fits(out / model, args, True)
        report["resume"] = {}
        _verify(resumed, args, args.updates // 2, report["resume"])
        for mode, run in resumed.items():
            assert run["rng"] == runs[mode]["rng"], f"rng: {mode} after restore"
            for key, value in run["trained"].items():
                _close(value, runs[mode]["trained"][key], key, *((0., 0.) if report.get("bit_exact") else FALLBACK))
        report["passed"] = True
        return 0
    except AssertionError as refusal:
        report["refused"] = str(refusal)
        return 1
    finally:
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
