"""Run from the SDK root with Python 3.12 in a separate Axolotl environment.

    python tests/_axolotl_sft_probe.py /new/empty/path

Use --cuda for a manual one-device BF16 run with Nsight Systems. Keep the
per-launch trace, raw records, logs and command. Review each CUDA API and
kernel against its NVTX range, CPU thread, call site and correlation ID in
the SQLite exports. Check pinned transfer, synchronization, host waits and
collectives separately for initialization, first and later updates, saves
and close. Numerical checks alone cannot establish CUDA compatibility.
"""

import argparse
from contextlib import contextmanager, nullcontext
import copy
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

SDK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK / "src"))

import torch

PLUGIN = "axolotl_sft_lora.TensorQuillPlugin"


def phase(name):
    return torch.cuda.nvtx.range(name) if torch.cuda.is_available() else nullcontext()


@contextmanager
def compiler_log(trace):
    """Dynamo can suppress failures before a CompilationMetrics row exists."""
    from importlib import import_module
    from unittest.mock import patch

    from torch._dynamo.exc import Unsupported

    frame = import_module("torch._dynamo.convert_frame")
    guards = import_module("torch._dynamo.guards")
    format_error = frame.format_error_msg
    failures = trace["suppressed"] = []
    logs = []

    def report(error, code, *args, **kwargs):
        message = format_error(error, code, *args, **kwargs)
        kind = "Unsupported" if type(error) is Unsupported else str(type(error))
        failures.append((kind, str(error), message, code.co_filename,
                         code.co_firstlineno, code.co_name))
        return message

    debug = guards.guards_log.debug

    def record(message, *args, **kwargs):
        logs.append(message % args)
        return debug(message, *args, **kwargs)

    with patch.object(frame, "format_error_msg", report), patch.object(guards.guards_log, "debug", record):
        try:
            yield
        finally:
            Path("compiler.log").write_text("\n".join(logs))
            Path("suppressed.json").write_text(json.dumps(failures, indent=2))


def watched_backend(trace):
    from torch._dynamo.backends.registry import lookup_backend

    inductor = lookup_backend("inductor")

    def backend(gm, inputs, **kwargs):
        graph = len(trace["compiled"])
        trace["compiled"].append(trace["active"])
        ops = [getattr(node.target, "__name__", "") for node in gm.graph.nodes if node.op == "call_function"]
        trace["regions"].append(tuple(op for op in ops if op in {
            "linear", "silu", "embedding", "scaled_dot_product_attention", "cross_entropy"}))
        Path(f"graph-{graph}.txt").write_text(gm.code)
        compiled = inductor(gm, inputs, **kwargs)

        def run(*args):
            shapes = [list(arg.shape) for arg in args if isinstance(arg, torch.Tensor)]
            out = compiled(*args)
            trace["returned"].append((trace["active"], graph, shapes))
            return out

        return run
    return backend


def observe(cfg, trainer):
    """Observe outside forward. Leave Accelerator.backward and Trainer.training_step intact."""
    from accelerate import Accelerator
    from axolotl.integrations.base import PluginManager
    from peft import PeftModel
    from torch._dynamo.utils import counters, get_compilation_metrics
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from unittest.mock import patch

    model = trainer.model
    args = trainer.args
    assert isinstance(model, PeftModel)
    assert type(trainer).__module__.startswith("axolotl.")
    assert args.logging_nan_inf_filter and args.logging_steps == 1 and args.gradient_accumulation_steps == 2
    assert args.per_device_train_batch_size == 1 and args.max_steps == 5
    assert args.curriculum_sampling and not args.sample_packing and not args.gradient_checkpointing
    assert not cfg.torch_compile_regional and not cfg.cut_cross_entropy and not args.load_best_model_at_end
    assert trainer.accelerator.gradient_accumulation_steps == 1
    plugin = trainer.accelerator.state.dynamo_plugin
    opts = json.loads(os.environ["AX_TEST"])
    callbacks = trainer.callback_handler.callbacks
    captured = [c for c in callbacks if type(c).__module__ == "tensorquill.integrations.huggingface"]
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    trace = dict(callbacks=[type(c).__qualname__ for c in callbacks if c not in captured],
                 plugins=[k for k in PluginManager.get_instance().plugins if k != PLUGIN],
                 captured=len(captured), trainer=type(trainer).__qualname__, model=type(model).__qualname__,
                 device=str(args.device), bf16=args.bf16, compile=args.torch_compile,
                 modules=sorted(k for k in sys.modules if k in ("axolotl_sft_lora", "tensorquill")),
                 trainable=sorted(trainable), dynamic=plugin.dynamic, compiled=[], returned=[],
                 weights=[], gradients=[], states=[], batches=[], completed=[], backend=str(plugin.backend))
    Path("resolved.json").write_text(json.dumps(dict(cfg), default=str))
    hook_ids = lambda: [list(m._forward_hooks) for m in model.modules()]
    if args.torch_compile:
        # Keep hidden-state collection out of Dynamo. Use the original model, the
        # live input data and each pre-update state in an independent eager replay.
        reference = copy.deepcopy(model)
    if opts["live"]:
        buffer = torch.empty((1, 64, 128), device=args.device)

        def retain(module, inputs, output):
            buffer[:, :output.shape[1]].copy_(output.detach())

        handle = model.get_base_model().model.layers[0].register_forward_hook(retain)
    if opts["lifecycle"]:
        import tensorquill as tq
        fresh = Trainer(model=copy.deepcopy(model), train_dataset=trainer.train_dataset,
                        data_collator=trainer.data_collator, callbacks=captured,
                        args=TrainingArguments(output_dir="reuse", per_device_train_batch_size=1,
                                               gradient_accumulation_steps=2, max_steps=1,
                                               report_to="none", save_strategy="no"))
    trace["initial_hooks"] = hook_ids()
    trace["regions"] = []
    original = (trainer.training_step, trainer.get_batch_samples, trainer._save_checkpoint, Accelerator.backward)
    compute_loss = trainer.compute_loss
    train = trainer.train
    to_kwargs = plugin.to_kwargs
    if opts["graph"]:
        assert args.torch_compile and plugin.backend.value.lower() == "inductor"
        kwargs = to_kwargs()
        kwargs["backend"] = watched_backend(trace)
        plugin.to_kwargs = lambda: dict(kwargs)

    def snapshot():
        trace["weights"].append({k: p.detach().clone() for k, p in model.named_parameters()})
        trace["states"].append(copy.deepcopy((trainer.optimizer.state_dict(), trainer.lr_scheduler.state_dict())))

    failing_session = None

    class BeginClose(TrainerCallback):
        def on_train_end(self, *a, **kw):
            torch.cuda.nvtx.range_push("close")

    class Watch(TrainerCallback):
        updating = False

        def on_step_begin(self, args, state, control, **kw):
            if args.device.type == "cuda":
                torch.cuda.nvtx.range_push(f"update-{state.global_step}")
                self.updating = True

        def end_update(self):
            if self.updating:
                torch.cuda.nvtx.range_pop()
                self.updating = False

        def on_train_end(self, *a, **kw):
            if args.device.type == "cuda":
                torch.cuda.nvtx.range_pop()

        def on_train_begin(self, *a, **kw):
            nonlocal failing_session
            if args.device.type == "cuda":
                torch.cuda.nvtx.range_pop()
            if opts["lifecycle"]:
                cb, = captured
                active = cb.session
                before = hook_ids()
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    cb.on_train_begin(fresh.args, fresh.state, fresh.control, model=fresh.model)
                    cb.on_train_end(fresh.args, fresh.state, fresh.control)
                trace["owner_preserved"] = (active is not None and cb.session is active and hook_ids() == before
                                            and any("another Trainer" in str(w.message) for w in seen))
            if captured and (opts["interrupt"] or opts["lifecycle"]):
                import tensorquill as tq

                failing_session = captured[0].session
                note = failing_session.data

                def failing_note(*a, **kw):
                    if opts["lifecycle"] and len(trace["completed"]) == 2:
                        failing_session.record_microbatches("unknown")
                        return
                    if opts["interrupt"] and len(trace["completed"]) == 4:
                        trace["observer_failure"] = True
                        tq.warn_safely("TensorQuill failed to observe a batch")
                        raise ValueError("refused batch")
                    return note(*a, **kw)

                failing_session.data = failing_note
            trace["hooks"] = hook_ids()
            snapshot()

        def on_substep_end(self, *a, **kw):
            trace["completed"].append(len(trace["batches"]))

        def on_pre_optimizer_step(self, *a, **kw):
            trace["completed"].append(len(trace["batches"]))
            trace["gradients"].append({k: p.grad.detach().clone() for k, p in model.named_parameters()
                                       if p.grad is not None})

        def on_step_end(self, *a, **kw):
            self.end_update()
            snapshot()
            if captured and trainer.state.global_step == 5:
                captured[0].session.log({"eval/loss": float("nan")}, step=0)

    def compute(model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training:
            return compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        index = len(trace["batches"])
        if opts["interrupt"] and index == 4:
            raise RuntimeError("interrupted on fifth microbatch")
        batch = {k: inputs[k].detach().clone() for k in ("input_ids", "attention_mask", "labels")}
        batch.update(step=trainer.state.global_step, backward=[])
        trace["batches"].append(batch)
        trace["active"] = index
        with phase(f"training forward {index}"):
            if args.torch_compile:
                loss = compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
            else:
                loss, output = compute_loss(model, dict(inputs, output_hidden_states=True),
                                            return_outputs=True, num_items_in_batch=num_items_in_batch)
                batch["hidden"] = output.hidden_states[1].detach().clone()
        del trace["active"]
        if opts["live"]:
            batch["live"] = buffer[:, :inputs["input_ids"].shape[1]].clone()
        if str(index) in opts["faults"]:
            loss = loss + float(opts["faults"][str(index)])
        batch["term"] = loss.detach().clone()
        loss.register_hook(batch["backward"].append)
        assert not return_outputs
        return loss

    def save(*a, **kw):
        with phase(f"checkpoint-{trainer.state.global_step}"):
            return original[2](*a, **kw)

    if args.device.type == "cuda":
        start_close = BeginClose()
        callbacks.insert(0, start_close)
    observer = Watch()
    trainer.add_callback(observer)
    trainer.compute_loss = compute

    def run(*a, **kw):
        try:
            diagnostics = compiler_log(trace) if args.torch_compile else nullcontext()
            saves = patch.object(trainer, "_save_checkpoint", save) if args.device.type == "cuda" else nullcontext()
            with warnings.catch_warnings(), diagnostics, saves:
                if opts["interrupt"]:
                    warnings.filterwarnings("error", message=".*TensorQuill.*")
                return train(*a, **kw)
        except BaseException as error:
            trace["exception"] = (type(error).__name__, str(error))
            raise
        finally:
            observer.end_update()
            if failing_session is not None:
                del failing_session.data
            if "exception" in trace:
                with phase("close"):
                    for callback in captured:
                        callback.close()
            if args.device.type == "cuda":
                trainer.remove_callback(start_close)
            trace["restored"] = original == (trainer.training_step, trainer.get_batch_samples,
                                              trainer._save_checkpoint, Accelerator.backward)
            trace["final_hooks"] = hook_ids()
            trace["frames"] = dict(counters["frames"])
            trace["breaks"] = dict(counters["graph_break"])
            if args.torch_compile:
                fields = ("compile_id", "co_filename", "co_firstlineno", "co_name", "fail_type", "fail_reason",
                          "fail_user_frame_filename", "fail_user_frame_lineno", "graph_op_count", "guard_count")
                metrics = [{k: getattr(m, k) for k in fields} for m in get_compilation_metrics()]
                Path("compilation.json").write_text(json.dumps(metrics, default=str, indent=2))
                trace["failures"] = [m for m in metrics if m["fail_type"]]
            trace["history"] = json.loads(json.dumps(trainer.state.log_history, default=float))
            trainer.remove_callback(observer)
            del trainer.train, trainer.compute_loss
            if opts["graph"]:
                del plugin.to_kwargs
            if captured and opts["graph"]:
                cb = captured[0]
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    cb.on_train_begin(args, trainer.state, trainer.control, model=model)
                    trace["reuse_refused"] = (cb.session is None and hook_ids() == trace["final_hooks"]
                                              and any("compiled model" in str(w.message) for w in seen))
                    cb.close()
            if args.torch_compile:
                with torch.no_grad(), phase("activation reference"):
                    for i, batch in enumerate(trace["batches"]):
                        reference.load_state_dict(trace["weights"][i//2])
                        out = reference(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                        output_hidden_states=True)
                        batch["hidden"] = out.hidden_states[1].detach().clone()
            if opts["live"]:
                handle.remove()
            if opts["lifecycle"]:
                destination = Path("reuse-records").resolve()
                with patch.dict(os.environ, TENSORQUILL_DIR=str(destination)):
                    fresh.train()
                rows = [json.loads(line) for line in next(destination.glob("*.jsonl")).read_text().splitlines()]
                only, = [r for r in rows if r.get("seq") is None]
                trace["fresh_reuse"] = (fresh.state.global_step == 1 and only["step"] == 0
                                        and tq.training_loss(only)["contributions"] == 2 and not captured[0].session)
            torch.save(trace, "trace.pt")

    trainer.train = run


if __name__ != "__main__":
    from axolotl.integrations.base import BasePlugin

    class Probe(BasePlugin):
        def pre_model_load(self, cfg):
            if torch.cuda.is_available():
                torch.cuda.nvtx.range_push("initialization")

        def post_trainer_create(self, cfg, trainer):
            observe(cfg, trainer)


def fixture(folder):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(7)
    vocab = ["<pad>", "<s>", "</s>", "<unk>"] + [str(i) for i in range(4, 512)]
    tokenizer = Tokenizer(WordLevel({w:i for i,w in enumerate(vocab)}, unk_token="<unk>"))
    hf = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<s>",
                                 eos_token="</s>", unk_token="<unk>")
    target = folder / "tiny-llama"
    hf.save_pretrained(target)
    LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                num_attention_heads=4, tie_word_embeddings=False, attention_dropout=0.,
                                pad_token_id=0, use_cache=False)).save_pretrained(target)
    with (folder / "train.jsonl").open("w") as out:
        for i, n in enumerate((24, 40)*6):
            ids = list(range(4+40*i, 4+40*i+n))
            print(json.dumps(dict(input_ids=ids, attention_mask=[1]*n, labels=[-100]*4 + ids[4:])), file=out)


def launch(root, name, mode, *, faults=None, resume=None, interrupt=False, graph=False,
           padded=False, native=False, live=False, cuda=False):
    import yaml

    folder = root / name
    folder.mkdir()
    cfg = yaml.safe_load((SDK / "examples" / "axolotl_sft_lora.yaml").read_text())
    cfg.update(base_model=str(root / "tiny-llama"), bf16=cuda, fp16=False, dataset_processes=1,
               dataloader_num_workers=0, torch_compile=graph or native, pad_to_sequence_len=padded)
    cfg["datasets"][0]["path"] = str(root / "train.jsonl")
    if mode == "off":
        cfg["plugins"].remove(PLUGIN)
    if mode == "duplicate":
        cfg["plugins"].append(PLUGIN)
    cfg["plugins"].append("_axolotl_sft_probe.Probe")
    if faults and len(faults) == 3:
        cfg.update(save_steps=1, save_total_limit=5)
    if resume:
        cfg["resume_from_checkpoint"] = str(resume)
    (folder / "train.yaml").write_text(yaml.safe_dump(cfg))
    env = {k: v for k,v in os.environ.items() if not k.startswith(("TENSORQUILL_", "ACCELERATE_", "TORCH_COMPILE_"))}
    env.update(PYTHONPATH=os.pathsep.join(str(SDK / d) for d in ("src", "examples", "tests")),
               HF_HOME=str(folder / "cache"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               AXOLOTL_DO_NOT_TRACK="1", DO_NOT_TRACK="1", WANDB_MODE="disabled", OMP_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", TORCHINDUCTOR_COMPILE_THREADS="1",
               TORCHINDUCTOR_CACHE_DIR=str(folder / "inductor"), TORCH_LOGS="recompiles,graph_breaks,guards",
               TENSORQUILL_DIR=str(folder / "records"), TQ_RECIPE_RUN_ID=resume.parents[1].name if resume else name,
               AX_TEST=json.dumps(dict(graph=graph, faults=faults or {}, interrupt=interrupt,
                                       lifecycle=mode == "lifecycle", live=live)))
    if mode == "disabled":
        env["TENSORQUILL_DISABLED"] = "1"
    command = ["axolotl", "train", "train.yaml", "--launcher", "accelerate"]
    if cuda:
        command = ["nsys", "profile", "--trace=cuda,nvtx", "--export=sqlite", "-o", "cuda", *command]
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        command.extend(["--", "--cpu"])
    print("launch", name, flush=True)
    with (folder / "run.log").open("w") as log:
        print(command, file=log, flush=True)
        done = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT)
    (folder / "exit").write_text(str(done.returncode))
    assert (done.returncode != 0) == interrupt, (name, (folder / "run.log").read_text()[-2000:])
    trace = torch.load(folder / "trace.pt", map_location="cpu", weights_only=True)
    return trace


def validate(root, name, mode, trace, *, resume=None, faults=None, interrupt=False, graph=False,
             padded=False, native=False, live=False, cuda=False):
    from safetensors.torch import load_file
    from tensorquill.sink import read_end_marker
    from test_axolotl_sft_lora import (
        check_activation, check_counts, check_dropped, check_loss, check_owner, check_ranges, check_terms, steps,
    )

    folder = root / name
    start = int(resume.name.split("-")[-1]) if resume else 0
    stop = 2 if interrupt else 5
    assert trace["captured"] == int(mode != "off")
    assert trace["modules"] == ([] if mode == "off" else ["axolotl_sft_lora", "tensorquill"])
    assert trace["trainer"] == "AxolotlTrainer" and trace["model"] == "PeftModelForCausalLM"
    assert trace["restored"] and trace["compile"] == (native or graph)
    assert trace["device"].startswith("cuda" if cuda else "cpu") and trace["bf16"] == cuda
    assert trace["completed"] == list(range(1, 2*(stop-start)+1))
    if interrupt:
        assert trace["exception"] == ("RuntimeError", "interrupted on fifth microbatch")
        if mode == "on":
            assert trace["observer_failure"]
    if graph and mode == "on":
        assert trace["reuse_refused"]
    if cuda:
        import sqlite3

        assert all((folder / file).stat().st_size for file in ("cuda.nsys-rep", "cuda.sqlite"))
        with sqlite3.connect(f"file:{folder}/cuda.sqlite?mode=ro", uri=True) as db:
            phases = db.execute("SELECT COALESCE(n.text,s.value) FROM NVTX_EVENTS n "
                                "LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end>n.start")
            check_ranges({row[0] for row in phases}, start, stop, save_every=1 if len(faults or {}) == 3 else 2)
            assert db.execute("SELECT 1 FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN CUPTI_ACTIVITY_KIND_KERNEL k "
                              "ON r.correlationId=k.correlationId WHERE r.globalTid IS NOT NULL LIMIT 1").fetchone()

    weights = trace["weights"]
    adapters = {f"base_model.model.model.layers.{b}.self_attn.{p}_proj.lora_{m}.default.weight"
                for b in range(2) for p in "qv" for m in "AB"}
    assert set(trace["trainable"]) == adapters
    assert len(weights) == stop-start+1
    for a, b, grads in zip(weights[:-1], weights[1:], trace["gradients"], strict=True):
        assert grads.keys() == adapters
        assert all(g.isfinite().all() for g in grads.values())
        assert any(not torch.equal(a[k], b[k]) for k in adapters)
        frozen = a.keys() - adapters
        assert frozen and all(torch.equal(a[k], b[k]) for k in frozen)
    for step in (1, 2, 4):
        if step <= start or step > stop or (step == 1 and len(faults or {}) != 3):
            continue
        saved = folder / "out" / f"checkpoint-{step}"
        assert not (saved / "tensorquill-progress.json").exists()
        assert json.loads((saved / "trainer_state.json").read_text())["global_step"] == step
        assert (saved / "rng_state.pth").stat().st_size and (saved / "adapter_config.json").is_file()
        expected = {k.replace(".default.", "."): weights[step-start][k] for k in adapters}
        same(load_file(saved / "adapter_model.safetensors"), expected)
        state = tuple(torch.load(saved / f, map_location="cpu", weights_only=True)
                      for f in ("optimizer.pt", "scheduler.pt"))
        same(state, trace["states"][step-start])

    terms, hashes = [], []
    for i, batch in zip(range(2*start, 2*stop), trace["batches"], strict=True):
        n = (24, 40)[i%2]
        ids = list(range(4+40*i, 4+40*i+n))
        pad = 64-n if padded else 0
        assert batch["input_ids"].tolist() == [ids + [0]*pad]
        assert batch["attention_mask"].tolist() == [[1]*n + [0]*pad]
        assert batch["labels"].tolist() == [[-100]*4 + ids[4:] + [-100]*pad]
        hashes.append(hashlib.sha256(batch["input_ids"].numpy().tobytes()).hexdigest())
        assert batch["step"] == i//2 and len(batch["backward"]) == 1 and batch["backward"][0] == 1
        terms.append(batch["term"])
    (folder / "input_hashes.json").write_text(json.dumps(hashes))
    logged = [h for h in trace["history"] if "loss" in h][start:]
    assert len(logged) == stop-start
    for i, entry in enumerate(logged):
        a, b = terms[2*i:2*i+2]
        value = a if a.isfinite() else 0
        value = value + (b if b.isfinite() else value)
        assert entry["loss"] == value.item()
        assert entry["tokens/total"] == (128 if padded else 64)*(start+i+1)
        assert entry["tokens/trainable"] == 56*(start+i+1)

    if mode in ("off", "disabled"):
        assert trace["initial_hooks"] == trace["hooks"]
        assert not list((folder / "records").glob("*"))
        return []
    assert trace["initial_hooks"] != trace["hooks"]
    assert all(set(before) <= set(after) for before, after in zip(trace["hooks"], trace["final_hooks"], strict=True))
    path, = (folder / "records").glob("*.rank0.jsonl")
    marker = read_end_marker(path)
    assert marker["outcome"] == ("raised" if interrupt else "closed")
    if interrupt:
        assert marker["exception"] == "RuntimeError"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows and {r["attempt"] for r in rows} == {marker["attempt"]}
    train = steps(rows)
    assert [r["step"] for r in train] == list(range(start, stop))
    if resume:
        assert train[0]["checkpoint"]["load"]["folder"] == str(resume)
    assert not any({"save", "more_saves"} & r.get("checkpoint", {}).keys() for r in rows)
    check_terms(train, terms)
    if mode == "lifecycle":
        check_owner(trace)
        check_dropped(rows)
    else:
        check_counts(train)
    assert [(r["step"], r["scalars"]["trainer/loss"]) for r in rows if "trainer/loss" in r.get("scalars", {})] == [
        (i, h["loss"]) for i,h in enumerate(logged, start)]
    if not interrupt:
        assert any(r.get("seq") is not None and r["step"] == 0 and r["scalars"].get("eval/loss") == "nan"
                   for r in rows)
        if not start:
            check_loss(rows, terms, faults or {})
    for j, r in enumerate(train):
        layer = r["layers"]["base_model.model.model.layers.0"]
        pair = trace["batches"][2*j:2*j+2]
        check_activation(layer, *(b["hidden"] for b in pair))
        if live:
            check_activation(layer, *(b["live"] for b in pair))
    return rows


def same(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def history(trace):
    return [{k: v for k, v in h.items() if "per_sec" not in k}
            for h in trace["history"] if "loss" in h]


def compare(off, on):
    for key in ("weights", "gradients", "states", "batches"):
        same(off[key], on[key])
    if off["compiled"] or on["compiled"]:
        assert off["regions"] == on["regions"]
    for key in ("callbacks", "plugins", "dynamic", "backend", "compiled", "frames", "breaks"):
        assert off[key] == on[key], (key, off[key], on[key])
    # Graph operands also include parameters and capture buffers. Keep the
    # graph IDs but do not prescribe which cached graph serves a revisit.
    def calls(trace):
        return [(i, [s for s in shapes if s in ([1, 24], [1, 40])]) for i, _, shapes in trace["returned"]]
    assert calls(off) == calls(on)
    assert history(off) == history(on)


def suite(root, *, cuda=False, compile_only=False):
    from test_axolotl_sft_lora import FAULTS, check_frames, check_graphs, check_restart, check_returns

    def arm(name, mode, **options):
        trace = launch(root, name, mode, cuda=cuda, **options)
        rows = validate(root, name, mode, trace, cuda=cuda, **options)
        return trace, rows

    if not compile_only:
        def pair(case, **options):
            off, _ = arm(case + "-off", "off", **options)
            on, rows = arm(case + "-on", "on", **options)
            compare(off, on)
            return on, rows

        clean, clean_rows = pair("clean")
        for mode in ("duplicate", "disabled", "lifecycle"):
            other, _ = arm(mode, mode)
            compare(clean, other)
        for case, faults in [("nan", {2: "nan"}), ("positive", {5: "inf"}), ("negative", {6: "-inf"}),
                             ("combined", FAULTS)]:
            bad, bad_rows = pair(case, faults=faults)
            for key in ("weights", "gradients", "states"):
                same(clean[key], bad[key])
        for step in (4, 2, 1):
            source = "combined" if step == 1 else "clean"
            checkpoint = root / (source + "-on") / "out" / f"checkpoint-{step}"
            suffix, suffix_rows = pair("restart-" + str(step), resume=checkpoint)
            for key in ("weights", "gradients", "states", "batches"):
                same(suffix[key], clean[key][step * (2 if key == "batches" else 1):])
            check_restart((bad_rows if step == 1 else clean_rows) + suffix_rows, step)
        pair("interrupted", interrupt=True)
        print("eager controls passed", flush=True)

    first, _ = arm("compiled-off", "off", graph=True)
    again, _ = arm("compiled-repeat", "off", graph=True)
    captured, _ = arm("compiled-on", "on", graph=True)
    for trace in (first, again, captured):
        check_returns(trace)
        compare(first, trace)
    padded, _ = arm("padded", "off", graph=True, padded=True)
    check_returns(padded, padded=True)
    try:
        check_returns(padded)
    except AssertionError as error:
        assert str(error) == "missing compiled training shape"
    else:
        raise AssertionError("accepted a single padded shape")
    restored, _ = arm("restored", "off", graph=True)
    check_returns(restored)
    compare(first, restored)
    normal, _ = arm("native-off", "off", native=True)
    normal_on, _ = arm("native-on", "on", native=True)
    compare(normal, normal_on)
    for key in ("weights", "gradients", "states", "batches"):
        same(normal[key], first[key])
    check_graphs(first, again, captured, restored)
    live_off, _ = arm("live-off", "off", graph=True, live=True)
    live_on, _ = arm("live-on", "on", graph=True, live=True)
    compare(live_off, live_on)
    for trace in (live_off, live_on):
        check_returns(trace)
    for trace in (padded, normal, normal_on, live_off, live_on):
        assert check_frames(trace) == first["suppressed"]
    print("Inductor numerical and shape controls passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir()
    assert sys.version_info[:3] == (3, 12, 3)
    pins = {"torch": "2.15.0+cu130" if args.cuda else "2.15.0+cpu", "axolotl": "0.22.0",
            "transformers": "5.27.0", "trl": "1.19.0", "accelerate": "1.16.0", "peft": "0.22.0",
            "datasets": "5.2.0", "tokenizers": "0.23.3", "huggingface-hub": "2.4.0", "fsspec": "2026.9.0",
            "pyarrow": "26.0.1", "numpy": "2.3.5", "pytest": "9.2.0", "axolotl-cut-cross-entropy": "0.3.3"}
    for key, value in pins.items():
        assert version(key) == value, (key, version(key), value)
    if args.cuda:
        assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    else:
        assert not torch.cuda.is_available()
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    with (root / "versions.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], check=True, stdout=f)
    fixture(root)
    suite(root, cuda=args.cuda, compile_only=args.compile_only)


if __name__ == "__main__":
    main()
