"""Matched TorchTitan controls. Only the manual two-rank workers exercise the CUDA recipe."""

from dataclasses import replace
from pathlib import Path

from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.validator import Validator
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel


def recipe(length, selector):
    cfg = llama3_debugmodel(seq_len=length)
    cfg.parallelism.data_parallel_shard_degree = 2
    cfg.training = replace(cfg.training, steps=7, disable_cuda_graphs=True, num_tokens_per_train_step=32 * length)
    cfg.optim.lr_scheduler = replace(cfg.optim.lr_scheduler, warmup_steps=1, decay_ratio=.5)
    cfg.checkpointer = CheckpointManager.Config(
        interval=2, keep_latest_k=0, last_save_model_only=False, enable_first_step_checkpoint=True, load_step=selector)
    cfg.validator = Validator.Config(freq=2, steps=1, dataloader=replace(cfg.dataloader))
    cfg.metrics.log_freq = 2
    cfg.debug.seed, cfg.debug.deterministic = 42, True
    return replace(cfg)


def check_recipe(cfg, length, selector):
    from torchtitan.models.common.attention.attention import VarlenInnerAttention
    from torchtitan.models.llama3.model import Llama3Model

    model, train, mesh = cfg.model, cfg.training, cfg.parallelism
    assert length in (128, 64) and type(model) is Llama3Model.Config
    assert (model.dim, model.vocab_size, len(model.layers)) == (256, 2048, 6)
    assert all(layer.attention.n_heads == 16 and isinstance(layer.attention.inner_attention, VarlenInnerAttention.Config)
               for layer in model.layers), "varlen attention"
    assert model.local_compile_regions == ["loss", "fused_binary_activation", "rope"], (
        "expected loss, fused_binary_activation and rope", model.local_compile_regions)
    assert train.max_context_length == model.max_context_length == length
    assert train.steps == 7 and train.num_tokens_per_microbatch_per_dp_rank == 8 * length
    assert train.num_tokens_per_train_step == 32 * length, "accumulation must cover two groups per rank"
    assert (mesh.data_parallel_shard_degree, mesh.data_parallel_replicate_degree) == (2, 1)
    assert (mesh.tensor_parallel_degree, mesh.pipeline_parallel_degree, mesh.context_parallel_degree,
            mesh.expert_parallel_degree) == (1, 1, 1, 1)
    assert (train.dtype, train.mixed_precision_param, train.mixed_precision_reduce) == ("float32", "bfloat16", "float32")
    assert train.disable_cuda_graphs and not cfg.optim.enable_cuda_graph
    assert cfg.debug.deterministic and cfg.debug.seed == 42 and not cfg.debug.batch_invariant
    assert cfg.loss.num_chunks == 8, "loss chunks"
    assert cfg.activation_remat == llama3_debugmodel(seq_len=length).activation_remat, "rematerialization save_regions"
    assert cfg.optim.max_norm == 1., "max_norm"
    lr = cfg.optim.lr_scheduler
    assert lr and (lr.warmup_steps, lr.decay_ratio, lr.decay_type, lr.min_lr_factor) == (1, .5, "linear", 0.), "lr_scheduler"
    assert cfg.dataloader.seed == 42 and not cfg.dataloader.num_mtp_layers, "dataloader seed and depth"
    assert cfg.dataloader.max_num_documents == 16 and not cfg.dataloader.shuffle and cfg.dataloader.repeat
    adam, = cfg.optim.optimizer.optimizers
    assert adam.fused and (adam.lr, adam.betas, adam.eps, adam.weight_decay) == (.0008, (.9, .95), 1e-8, .1)
    assert cfg.metrics.log_freq == 2
    assert cfg.validator and (cfg.validator.freq, cfg.validator.steps) == (2, 1), "validator"
    assert cfg.validator.dataloader == cfg.dataloader, "validation dataloader"
    save = cfg.checkpointer
    assert save and save.interval == 2 and save.enable_first_step_checkpoint, "checkpointer"
    assert save.keep_latest_k == 0, "keep_latest_k"
    assert save.async_mode == "disabled" and not save.last_save_model_only, "synchronous full DCP"
    assert save.load_step == selector and not save.exclude_from_loading and not save.last_save_in_hf


def collator(size, context):
    import grain
    from torchtitan.components.data.collators import TextCollator
    from torchtitan.components.data.types import DatasetBuildContext

    return TextCollator.Config().build(context=DatasetBuildContext(
        tokenizer=None, max_context_length=context, num_tokens_per_microbatch=size, read_options=grain.ReadOptions()))


def folded_groups():
    import numpy as np
    from torchtitan.components.data.dataset import TextSequence

    collate = collator(8, 4)
    first = TextSequence(input_ids=np.array([8, 1, 2]), labels=np.array([1, -100, 3]))
    second = TextSequence(input_ids=np.array([4, 6, 0]), labels=np.array([6, 1, -100]),
                          padding_mask=np.array([False, False, True]))
    short = TextSequence(input_ids=np.array([2, 2, 2]), labels=np.array([2, -100, 1]))
    return collate, collate([first, second]), collate([short]), short


def batches(values):
    from _titan_cpu import Inputs

    class Batches(Inputs):
        def __iter__(self):
            while self.cursor < len(self.values):
                self.cursor += 1
                yield self.values[self.cursor - 1]

    return Batches(values)


def train_folded(patch, root, a, b):
    import torch
    import tensorquill as tq
    from _titan_cpu import config, validation
    from tensorquill.integrations.torchtitan import build_trainer

    cfg = validation(patch, config(patch, root))
    cfg.training = replace(cfg.training, num_tokens_per_microbatch_per_dp_rank=8, num_tokens_per_train_step=16)
    sink = tq.MemorySink()
    trainer = build_trainer(cfg, sink=sink, every=2, weights=1, probe=torch.full((8,), 98), probe_every=1)

    def masked(output, labels, global_loss_token_counts=None):
        total = output.flatten()[labels != -100].sum()
        return (total if global_loss_token_counts is None else total / global_loss_token_counts), {}

    trainer.engine.loss_fn = masked
    trainer.dataloader = batches([a, b, b, b, a])
    try:
        trainer.train()
        weight = trainer.engine.model_parts[0].layers[0].weight.item()
    finally:
        trainer.close()
    return [r for r in sink.records if "seq" not in r], weight


def local(tensor):
    from torch.distributed.tensor import DTensor

    return (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().clone()


def history(arm, rank, selector, size):
    import os
    import platform
    import sys
    import time
    import torch
    import torchtitan
    import tensorquill

    caches = tuple(os.environ[k] for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"))
    assert all(not Path(path).exists() or not any(Path(path).iterdir()) for path in caches), "cold caches required"
    return dict(arm=arm, rank=rank, selector=selector, size=size, process=(os.getpid(), time.time_ns()),
                cache=caches, interpreter=(sys.executable, platform.python_version(), str(torch.__version__),
                                           torchtitan.__version__, torchtitan.__file__, tensorquill.__file__),
                inputs=[], steps=[], validation=[], saves=[], updates=[], outputs=[], probes=[])


def interval(run, name):
    from contextlib import nullcontext
    import torch

    run["intervals"].append(name)
    return torch.cuda.nvtx.range(name) if "device" in run else nullcontext()


def track_training(trainer, trace, run, options, first):
    from unittest.mock import patch
    import torch
    import tensorquill as tq

    from contextlib import nullcontext

    sessions = []
    restore = []
    run["metrics"] = []
    run["pinned"] = []
    plain = None
    initialize = tq.init

    def opening(*args, **kwargs):
        run["requested_pinned"] = kwargs["pinned_flush"]
        session = initialize(*args, **kwargs)
        sessions.append(session)
        run["pinned"].append(session.pinned_flush)
        if engine.device.type == "cuda":
            session.step = measured("public step including diagnostic", session.step)
        return session

    engine = trainer.engine
    cfg = trainer.config
    model, = engine.model_parts
    optimizer, = engine.optim.optimizers
    params = dict(model.named_parameters())
    cuda = engine.device.type == "cuda"

    def measured(name, call):
        def wrapped(*args, **kwargs):
            with interval(run, name):
                return call(*args, **kwargs)
        return wrapped

    generate = trainer.microbatch_generator

    def fetch(loader):
        iterator = generate(loader)
        while True:
            with interval(run, "fetch group"):
                batch = next(iterator)
            yield batch

    trainer.microbatch_generator = fetch
    trainer.train_step = measured("update including fetch and metrics", trainer.train_step)

    if cuda:
        from torch.distributed.fsdp import FSDPModule
        from torch.distributed.tensor import DTensor, Shard
        from torch.nn.attention import current_flash_attention_impl

        check_recipe(cfg, run["size"] // 8, run["selector"])
        assert engine.parallelism_context.dp_shard == 2 and isinstance(model, FSDPModule)
        assert current_flash_attention_impl() == "FA3"
        run["cuda_index"] = torch.cuda.current_device()
        assert run["cuda_index"] == run["rank"]
        run["shards"] = {}
        for name, p in params.items():
            assert isinstance(p, DTensor) and len(p.placements) == 1 and isinstance(p.placements[0], Shard)
            assert p.device_mesh.mesh.flatten().tolist() == [0, 1]
            run["shards"][name] = (tuple(p.shape), p.placements[0].dim)

        from torchtitan.trainer import dist_utils
        dist_utils.set_pg_timeouts = measured("native timeout barrier", dist_utils.set_pg_timeouts)
        if run["arm"].startswith("fault"):
            write = engine.checkpointer.dcp_save

            def interrupted(*args, **kwargs):
                if engine.num_completed_steps == 2:
                    raise OSError("injected DCP failure")
                return write(*args, **kwargs)

            engine.checkpointer.dcp_save = interrupted
    trace.layers = {name: layer for name, layer in model.named_modules()
                    if name.startswith("layers.") and name.count(".") == 1}
    run["seed"] = torch.initial_seed()
    run["precision"] = (cfg.training.dtype, cfg.training.mixed_precision_param, cfg.training.mixed_precision_reduce,
                        tuple(str(p.dtype) for p in params.values()))
    run["backend"] = (cfg.model.local_compile_regions, cfg.training.disable_cuda_graphs, cfg.optim.enable_cuda_graph,
                      torch.are_deterministic_algorithms_enabled(), torch.get_num_threads())

    def state():
        return dict(weights={name: local(p) for name, p in params.items()},
                    moments={name: {k: local(v) if isinstance(v, torch.Tensor) else v for k, v in optimizer.state[p].items()}
                             for name, p in params.items() if p in optimizer.state},
                    scheduler=engine.optim.lr_schedulers.state_dict())

    run["probe_forwards"] = []

    def head(module, args):
        if trace.phase.startswith("probe:"):
            run["probe_forwards"].append("lm_head")

    def begin(module, args):
        if trace.phase.startswith("probe:"):
            run["probe_forwards"].append(("decoder", module.training, torch.is_grad_enabled()))
        if module.training:
            trace.boundary(f"train:{engine.num_completed_steps + 1}:{len(run['outputs']) % 2}")
            run["outputs"].append({})

    def observe_layer(name):
        def keep(module, args, output):
            if trace.phase.startswith("train:"):
                run["outputs"][-1][name] = local(output)
        return keep

    def end(module, args, output):
        if module.training:
            trace.boundary(f"backward:{engine.num_completed_steps + 1}:{(len(run['outputs']) - 1) % 2}")

    model.register_forward_pre_hook(begin)
    model.lm_head.register_forward_pre_hook(head)
    model.register_forward_hook(end)
    for name, layer in trace.layers.items():
        layer.register_forward_hook(observe_layer(name))
    native_load, native_fb = engine.load_checkpoint, engine.forward_backward
    native_step, native_save = engine.optim_step, engine.save_checkpoint
    native_validate = trainer.validator.validate
    metrics = trainer.metrics_processor
    log_train, log_eval = metrics.log, metrics.log_validation

    def recorded(step, values):
        run["metrics"].append((step, values))
        if plain:
            plain.log(values, step=step, whole=True)

    def log(step, global_avg_loss, global_max_loss, *args, **kwargs):
        result = log_train(step, global_avg_loss, global_max_loss, *args, **kwargs)
        recorded(step, {"loss_metrics/global_avg_loss": global_avg_loss,
                        "loss_metrics/global_max_loss": global_max_loss})
        return result

    def log_validation(loss, step, *args, **kwargs):
        result = log_eval(loss, step, *args, **kwargs)
        recorded(step, {"validation_metrics/loss": loss})
        return result

    metrics.log = log
    metrics.log_validation = log_validation

    def manifest(event):
        n = engine.num_completed_steps
        note = {"components": {}, "contents": {"state": "unavailable", "why": "layout"}}
        if event == "load":
            note["saved_after_step"] = n
        plain.checkpoint_manifest(note, event=event, folder=Path(engine.checkpointer.folder) / f"step-{n}")

    def start():
        nonlocal plain
        trace.boundary("load")
        with patch.object(tq, "init", opening):
            result = native_load()
            if run["arm"] == "plain_probe":
                plain = tq.init(model, start_step=engine.num_completed_steps + 1, optimizers=[optimizer],
                                auto_step=False, clip_norm=False, mirror_scalars=False,
                                pinned_flush=cuda, **options)
                if result:
                    manifest("load")
        # Include the outer phase and metric observers bound during load.
        for owner, name, label in ((metrics, "log", "global train metrics"),
                                   (metrics, "log_validation", "validation metrics"),
                                   (trainer.validator, "validate", "validation")):
            call = getattr(owner, name)
            restore.append((owner, name, call))
            setattr(owner, name, measured(label, call))
        trace.boundary("ready")
        run["loaded"] = (result, engine.num_completed_steps)
        run["initial"] = state()
        run["rng"] = [torch.get_rng_state()]
        if cuda:
            run["rng"].append(torch.cuda.get_rng_state(engine.device))
        run["buffers"] = {name: local(b) for name, b in model.named_buffers()}
        return result

    def backward(**kw):
        groups = kw["microbatch_groups"]
        if not first:
            first.append(groups[0][0])
        run["inputs"].append([(b.input.clone(), b.labels.clone(), b.positions.clone(), b.padding_mask.clone(),
                               b.loss_token_counts.clone(), b.routing_token_counts.clone()) for (b,) in groups])
        result = native_fb(**kw)
        if plain:
            for (b,) in groups:
                plain.data(input_tokens=b.input.numel(), pad_tokens=b.input.numel() - int(b.routing_token_counts[0]),
                           loss_tokens=int(b.loss_token_counts))
        return result

    def snapshot():
        modes = {name: m.training for name, m in model.named_modules()}
        rng = [torch.get_rng_state()]
        if cuda:
            rng.append(torch.cuda.get_rng_state(engine.device))
        return modes, rng

    def step():
        trace.boundary(f"optim:{engine.num_completed_steps + 1}")
        grads = {name: local(p.grad) for name, p in params.items() if p.grad is not None}
        rates = [g["lr"] for g in optimizer.param_groups]
        fourth = len(run["steps"]) == 3
        if fourth:
            run["before"] = snapshot()
        if plain:
            plain.record_grads()
        norm = native_step()
        if plain:
            plain.record_grad_norm(norm, whole=True)
            plain.log({"train/loss": engine.loss})
            plain.step(step=engine.num_completed_steps, lr=rates, microbatches=2)
        if fourth:
            run["after"] = snapshot()
        if sessions:
            run["pinned"].append(sessions[0].pinned_flush)
        run["steps"].append(engine.num_completed_steps)
        run["updates"].append(dict(state(), grad=grads, lr=rates, norm=local(norm), loss=local(engine.loss)))
        return norm

    def save(*args, **kwargs):
        trace.boundary(f"save:{engine.num_completed_steps}")
        with plain.phase("checkpoint") if plain else nullcontext():
            result = native_save(*args, **kwargs)
        if result:
            run["saves"].append(engine.num_completed_steps)
            if plain:
                manifest("save")
        return result

    def validate(parts, n):
        trace.boundary(f"eval:{n}")
        if plain:
            with plain.phase("eval"), plain.not_a_step():
                result = native_validate(parts, n)
        else:
            result = native_validate(parts, n)
        run["validation"].append(n)
        return result

    engine.load_checkpoint = measured("load and setup", start)
    engine.forward_backward = measured("forward and backward", backward)
    engine.optim_step = measured("optimizer through step end", step)
    engine.save_checkpoint = measured("synchronous save", save)
    trainer.validator.validate = validate
    return sessions, restore


def check_match(base, other):
    import torch

    assert base["process"][0] != other["process"][0], "process reused"
    assert set(base["cache"]).isdisjoint(other["cache"]), "cache reused"
    for field in ("seeds", "seed", "backend", "precision", "rank", "size", "interpreter", "selector", "loaded", "steps",
                  "validation", "saves", "bindings", "compiler", "breaks", "skips", "metrics"):
        assert base[field] == other[field], field
    for field in ("initial", "rng", "buffers", "inputs", "outputs", "updates", "final"):
        torch.testing.assert_close(base[field], other[field], rtol=0, atol=0,
                                   msg=lambda message: f"{field}: {message}")


def check_probe(base, run, blocks):
    import torch

    expected = run["steps"][3]
    assert expected < run["steps"][-1]
    assert [n for n, _ in run["probes"]] == [expected], "probe cadence"
    _, probe = run["probes"][0]
    assert set(probe["histograms"]) == {f"layers.{i}" for i in range(blocks)}
    assert set(probe["head"]) == {"not_read"} and probe["head"]["not_read"]
    assert not any(k in probe for k in ("error", "reshard_failed", "not_run"))
    assert [e for e in run["events"] if not e[0].startswith("probe:")] == base["events"]
    assert [c for c in run["caches"] if not c[0].startswith("probe:")] == base["caches"]
    assert run["diagnostics"] == [expected]
    assert run["probe_forwards"] == [("decoder", False, False)], "one eager eval decoder, no head"
    for state in (base["before"], base["after"], run["after"]):
        torch.testing.assert_close(run["before"], state, rtol=0, atol=0, msg="module modes and RNG")
    torch.testing.assert_close(run["probe_input"], run["inputs"][0][0][0], rtol=0, atol=0)


def train(cfg, trace, run, sink):
    import torch
    import tensorquill as tq
    from tensorquill.integrations.torchtitan import build_trainer

    import random
    import numpy as np

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    assert random.getstate() == random.Random(42).getstate()
    assert np.array_equal(np.random.get_state()[1], np.random.RandomState(42).get_state()[1])
    run["seeds"] = (torch.initial_seed(), cfg.debug.seed, cfg.dataloader.seed, cfg.validator.dataloader.seed)
    assert run["seeds"] == (42, 42, 42, 42)
    arm = run["arm"]
    lineage = "on" if arm == "own" else arm
    options = dict(sink=sink, run_id=f"llama-{run['size']}-{lineage}", every=2, weights=1, grads=True, system=False,
                   layers=[f"layers.{i}" for i in range(1 if run["size"] == 16 else 6)],
                   heartbeat_seconds=None, stack_seconds=None)
    run["intervals"] = []
    run["diagnostics"] = []
    first = []

    def probe(model):
        n = engine.num_completed_steps
        trace.boundary(f"probe:{n}")
        run["diagnostics"].append(n)
        batch = first[0]
        run["probe_input"] = batch.input.clone()
        with engine.parallelism_context.activate_spmd():
            x, _, kw, _ = model.preprocess_inputs(
                batch.to_input_dict(engine.device, non_blocking=True), parallelism_context=engine.parallelism_context,
                parallelism=cfg.parallelism, max_num_documents=engine.max_num_documents,
                max_context_length=cfg.training.max_context_length)
            return model(x, **kw)

    def diagnostic(model):
        if engine.device.type == "cuda":
            with torch.cuda.nvtx.range("diagnostic body"):
                return probe(model)
        return probe(model)

    if arm in ("plain_probe", "probe"):
        options.update(probe=diagnostic, probe_every=4)
    with interval(run, "construction"):
        trainer = (cfg.build() if arm in ("off", "repeat", "plain_probe", "fault_off") else
                   build_trainer(cfg, record_folder=True, **options))
        engine = trainer.engine
        sessions, restore = track_training(trainer, trace, run, options, first)
    try:
        trainer.train()
    except OSError as error:
        if not arm.startswith("fault") or str(error) != "injected DCP failure":
            raise
        run["failure"] = str(error)
        raise
    finally:
        trace.boundary("close")
        with interval(run, "close"):
            for owner, name, original in restore:
                setattr(owner, name, original)
            if arm == "plain_probe" and sessions:
                sessions[0].close()
            trainer.close()
        trace.boundary("closed")
        if sessions:
            assert len(sessions) == 1
            run["pinned"].append(sessions[0].pinned_flush)
        run["final"] = {name: local(p) for name, p in engine.model_parts[0].named_parameters()}
        run.update(trace.report())


def records(run, rows):
    run["rows"] = rows
    run["probes"] = [(r["step"], r["probe"]) for r in rows if "probe" in r]


if __name__ == "__main__":
    import sys
    from _titan_gpu import compare, prepare, worker

    if not __debug__:
        raise RuntimeError("The proof requires Python assertions")
    command, directory, *args = sys.argv[1:]
    root = Path(directory).resolve()
    if command == "prepare":
        prepare(root, int(args[0]), Path(args[1]))
    elif command == "worker":
        worker(root, int(args[0]), int(args[1]), args[2])
    elif command == "compare":
        compare(root)
    else:
        raise ValueError(command)
