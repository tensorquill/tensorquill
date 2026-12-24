"""Offline LLaMA-Factory 0.9.5 SFT proof in its own environment, outside pytest collection.

    CUDA_VISIBLE_DEVICES="" python sdk/tests/_llamafactory_sft_run.py /tmp/sft-cpu
    CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python sdk/tests/_llamafactory_sft_run.py /tmp/sft-gpu --cuda

Use a new directory. CUDA also needs Nsight Systems on an A100 80GB. Retain the
directory with the checkout revision, environment and wheel hashes. Before making
any hardware claim inspect each report and SQLite trace by rank, thread, phase,
call site and CUDA correlation ID. Reject added training-thread waits, blocking
copies, synchronization, collectives or compilation. Separate the diagnostic pass
and checkpoint/close costs from the first and steady-state updates.
"""

import argparse
import atexit
from contextlib import ExitStack, closing, nullcontext
import copy
import hashlib
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
import warnings

import pytest
import torch

SDK = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(SDK / "src"))
import test_llamafactory_sft as checks  # noqa: E402 placed after the path setup


def fixture(root):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(17)
    words = ["<pad>", "<s>", "</s>", "<unk>"] + [str(i) for i in range(4, 352)]
    raw = Tokenizer(WordLevel({v: k for k, v in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token=words[0], bos_token=words[1],
                                       eos_token=words[2], unk_token=words[3])
    target = root / "model"
    tokenizer.save_pretrained(target)
    config = LlamaConfig(vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, pad_token_id=0, attention_dropout=0.,
                         tie_word_embeddings=False, use_cache=False)
    LlamaForCausalLM(config).save_pretrained(target)
    info = {}
    for name, lengths, count in (("ordinary", [8], 10), ("neat", [17, 13], 10), ("validation", [8], 2)):
        items = []
        for i in range(count):
            for n in lengths:
                ids, _ = checks.example(i, n)
                prompt, answer = " ".join(map(str, ids[:4])), " ".join(map(str, ids[4:]))
                assert tokenizer.encode(prompt) + tokenizer.encode(answer) == ids
                items.append(dict(instruction=prompt, input="", output=answer))
        (root / f"{name}.json").write_text(json.dumps(items))
        info[name] = {"file_name": f"{name}.json"}
    (root / "dataset_info.json").write_text(json.dumps(info))


def phase(label):
    return torch.cuda.nvtx.range(label) if torch.cuda.is_available() else nullcontext()


def install():
    """Only the test child imports this via its temporary sitecustomize module."""
    from llamafactory.train import tuner
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
    from tensorquill.integrations.huggingface import TensorQuillCallback

    opts = json.loads(os.environ["SFT_PROBE"])
    original = CustomSeq2SeqTrainer.__init__
    callback_init = TensorQuillCallback.__init__
    stack = ExitStack()
    atexit.register(stack.close)

    def init_callback(self, **kwargs):
        kwargs.update(record_folder=True, batch_plan=checks.PLAN, every=1)
        if opts["mode"] == "optout":
            kwargs.update(checkpoint_readers=[], dataset_readers=[])
        if opts["mode"] == "parity":
            kwargs.update(metrics=False, system=False, heartbeat_seconds=None, stack_seconds=None)
        callback_init(self, **kwargs)

    def init_trainer(self, **kwargs):
        assert kwargs["processor"] is None
        original(self, **kwargs)
        observe(self, opts, stack)

    if opts["mode"] == "drop":
        run_sft = tuner.run_sft

        def drop(*args, **kwargs):
            callbacks = args[-1]
            assert sum(isinstance(c, TensorQuillCallback) for c in callbacks) == 1
            callbacks[:] = [c for c in callbacks if not isinstance(c, TensorQuillCallback)]
            return run_sft(*args, **kwargs)

        stack.enter_context(patch.object(tuner, "run_sft", drop))
    stack.enter_context(patch.object(CustomSeq2SeqTrainer, "__init__", init_trainer))
    stack.enter_context(patch.object(TensorQuillCallback, "__init__", init_callback))
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push("initialization")


def observe(trainer, opts, stack):
    from accelerate import Accelerator
    from peft import PeftModelForCausalLM
    from torch._dynamo.utils import counters
    from transformers import Trainer, TrainingArguments
    import tensorquill as tq
    from tensorquill.integrations.huggingface import TensorQuillCallback

    model, args = trainer.model, trainer.args
    assert type(model) is PeftModelForCausalLM and model.config._attn_implementation == "eager"
    assert args.logging_nan_inf_filter and args.logging_steps == args.per_device_train_batch_size == 1
    assert args.gradient_accumulation_steps == 2 and args.max_steps == 5 and args.world_size == 1
    assert not args.torch_compile and not args.load_best_model_at_end and trainer.compute_loss_func is None
    assert not model.is_gradient_checkpointing and trainer.training_step.__func__ is Trainer.training_step
    assert trainer.processing_class.pad_token_id == 0 and trainer.processing_class.eos_token_id == 2
    assert trainer.model_accepts_loss_kwargs and trainer.accelerator.gradient_accumulation_steps == 1
    assert args.seed == args.data_seed == 17 and trainer.finetuning_args.disable_shuffling
    assert trainer.finetuning_args.stage == "sft" and args.device.type == ("cuda" if opts["cuda"] else "cpu")
    assert args.bf16 == opts["cuda"] and not args.fp16
    callbacks = trainer.callback_handler.callbacks
    capture = [c for c in callbacks if type(c) is TensorQuillCallback]
    trace = dict(trainer=f"{type(trainer).__module__}.{type(trainer).__qualname__}",
                 callbacks=[type(c).__name__ for c in callbacks], model=type(model).__name__,
                 trainable=[k for k, p in model.named_parameters() if p.requires_grad],
                 device=str(args.device), bf16=args.bf16, backend=model.config._attn_implementation,
                 weights=[], gradients=[], states=[], batches=[], evals=[], completed=[])
    Path("resolved.json").write_text(args.to_json_string())
    mode = opts["mode"]
    cuda = opts["cuda"]
    if mode == "lifecycle":
        fresh = Trainer(model=copy.deepcopy(model), train_dataset=trainer.train_dataset,
                        data_collator=trainer.data_collator, callbacks=capture,
                        args=TrainingArguments(output_dir="reuse", report_to="none", save_strategy="no",
                                               gradient_accumulation_steps=2, per_device_train_batch_size=1,
                                               max_steps=1, use_cpu=not cuda, bf16=cuda))
    if mode == "parity":
        twin = copy.deepcopy(model)
    original = (trainer.training_step, trainer.get_batch_samples, trainer._save_checkpoint, Accelerator.backward)
    compute_loss, backward = trainer.compute_loss, torch.autograd.backward
    training = ExitStack()
    stack.enter_context(training)
    current = None

    def hooks():
        return [(name, key) for name, module in model.named_modules()
                for key, hook in module._forward_hooks.items() if hook.__module__.startswith("tensorquill")]

    trace["before"] = hooks()

    def snapshot():
        trace["weights"].append({k: p.detach().clone() for k, p in model.named_parameters()})
        trace["states"].append(copy.deepcopy((trainer.optimizer.state_dict(), trainer.lr_scheduler.state_dict())))

    def begin(*a, **kw):
        if cuda:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("training")
        if capture and mode != "disabled":
            cb, = capture
            active = cb.session
            if cuda:
                assert active.pinned_flush
            if mode == "lifecycle":
                before = hooks()
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    cb.on_train_begin(fresh.args, fresh.state, fresh.control, model=fresh.model)
                    cb.on_train_end(fresh.args, fresh.state, fresh.control)
                assert active is not None and cb.session is active and before == hooks()
                assert any("another Trainer" in str(w.message) for w in seen)
                trace["overlap"] = True
            if mode == "lifecycle" or opts["interrupt"]:
                data = active.data

                def note(*args, **kwargs):
                    if mode == "lifecycle" and len(trace["completed"]) == 2:
                        return
                    if opts["interrupt"] and len(trace["completed"]) == 4:
                        trace["observer_failure"] = True
                        tq.warn_safely("TensorQuill observation failed")
                        raise ValueError("batch refused")
                    return data(*args, **kwargs)

                training.enter_context(patch.object(active, "data", note))
        trace["hooks"] = hooks()
        snapshot()

    def compute(model, inputs, return_outputs=False, num_items_in_batch=None):
        nonlocal current
        if not model.training:
            loss, out = compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
            if opts["eval_nan"]:
                loss = loss + float("nan")
            trace["evals"].append(loss.detach().clone())
            return (loss, out) if return_outputs else loss
        index = len(trace["batches"])
        if opts["interrupt"] and index == 4:
            if cuda:
                torch.cuda.nvtx.range_pop()
            raise RuntimeError("interrupted fifth microbatch")
        assert not return_outputs and current is None
        batch = {k: inputs[k].detach().clone() for k in ("input_ids", "labels", "attention_mask", "position_ids")
                 if k in inputs}
        assert trainer.current_gradient_accumulation_steps == 2
        loss, outputs = compute_loss(model, dict(inputs, output_hidden_states=True), return_outputs=True,
                                     num_items_in_batch=num_items_in_batch)
        batch.update(step=trainer.state.global_step, count=num_items_in_batch, logits=outputs.logits.detach().clone(),
                     hidden=outputs.hidden_states[1].detach().clone(), loss=loss.detach().clone(), backward=[])
        if str(index) in opts["faults"]:
            loss = loss + float(opts["faults"][str(index)])
        loss.register_hook(batch["backward"].append)
        trace["batches"].append(batch)
        current = batch
        return loss

    def witness(tensors, *args, **kwargs):
        nonlocal current
        if current is None:
            return backward(tensors, *args, **kwargs)
        current["term"] = tensors.detach().clone()
        result = backward(tensors, *args, **kwargs)
        trace["completed"].append(len(trace["batches"]))
        current = None
        return result

    def gradients(*a, **kw):
        trace["gradients"].append({k: p.grad.detach().clone() for k, p in model.named_parameters()
                                   if p.grad is not None})

    def after(callback, name, observe):
        event = getattr(callback, name)

        def wrapped(*a, **kw):
            value = event(*a, **kw)
            observe(*a, **kw)
            return value

        training.enter_context(patch.object(callback, name, wrapped))

    after(callbacks[-1], "on_train_begin", begin)
    after(callbacks[-1], "on_pre_optimizer_step", gradients)
    after(callbacks[-1], "on_step_end", lambda *a, **kw: snapshot())
    training.enter_context(patch.object(trainer, "compute_loss", compute))
    training.enter_context(patch.object(torch.autograd, "backward", witness))
    if opts["interrupt"]:
        training.enter_context(warnings.catch_warnings())
        warnings.filterwarnings("error", message=".*TensorQuill.*")

    if cuda:
        # Watch the frame without inserting a caller between Trainer and the native writer.
        frames = {trainer._save_checkpoint.__func__.__code__: "checkpoint",
                  trainer.get_batch_samples.__func__.__code__: "fetch"}
        if opts["interrupt"]:
            cb, = capture
            close = cb.close

            def close_after_error():
                torch.cuda.nvtx.range_pop()
                with phase("close"):
                    close()

            training.enter_context(patch.object(cb, "close", close_after_error))
        previous = sys.getprofile()

        def profile(frame, event, arg):
            if frame.f_code in frames and frame.f_locals.get("self") is trainer:
                if event == "call":
                    torch.cuda.nvtx.range_push(f"{frames[frame.f_code]}-{trainer.state.global_step}")
                elif event == "return":
                    torch.cuda.nvtx.range_pop()

        sys.setprofile(profile)
        training.callback(sys.setprofile, previous)
        after(callbacks[0], "on_step_begin",
              lambda *a, **kw: torch.cuda.nvtx.range_push(f"update-{trainer.state.global_step}"))
        after(callbacks[-1], "on_step_end", lambda *a, **kw: torch.cuda.nvtx.range_pop())

        def begin_close(*a, **kw):
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("close")

        after(callbacks[0], "on_train_end", begin_close)
        after(callbacks[-1], "on_train_end", lambda *a, **kw: torch.cuda.nvtx.range_pop())

    def finish():
        training.close()
        assert original == (trainer.training_step, trainer.get_batch_samples, trainer._save_checkpoint,
                            Accelerator.backward)
        assert "save_to_json" not in vars(trainer.state)
        assert not capture or capture[0].session is None
        trace["after"] = hooks()
        trace["history"] = json.loads(json.dumps(trainer.state.log_history, default=float))
        trace["frames"] = dict(counters["frames"])
        trace["breaks"] = dict(counters["graph_break"])
        if mode == "lifecycle":
            destination = Path("reuse-records").resolve()
            with patch.dict(os.environ, TENSORQUILL_DIR=str(destination)):
                fresh.train()
            assert fresh.state.global_step == 1 and capture[0].session is None
            rows = read(next(destination.glob("*.jsonl")))
            only, = checks.steps(rows)
            assert only["step"] == 0 and tq.training_loss(only)["contributions"] == 2
            trace["reuse"] = True
        if mode == "parity":
            plain_loop(twin, trainer)
        if opts["packed"] and not cuda:
            with torch.no_grad(), phase("packing probe"):
                model.eval()
                batch = trace["batches"][0]
                sample = {k: batch[k].clone() for k in ("input_ids", "attention_mask", "position_ids")}
                before = model(**sample).logits
                sample["input_ids"][0, 0] = 3
                changed = model(**sample).logits
                assert not torch.equal(before[:, :17], changed[:, :17])
                trace["isolated"] = torch.equal(before[:, 17:30], changed[:, 17:30])
        torch.save(trace, "trace.pt")

    atexit.register(finish)


def plain_loop(model, trainer):
    """Train on the independently constructed inputs and compare complete records."""
    import tensorquill as tq
    from tensorquill.data import dataset_info

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params}, {"params": []}], lr=0.001, weight_decay=0)
    with tq.init(model, run_id=os.environ["TQ_RECIPE_RUN_ID"], sink=tq.JsonlSink(Path("plain.jsonl")),
                 batch_plan=checks.PLAN, every=1, data_wait=True, system=False, heartbeat_seconds=None,
                 stack_seconds=None, quiet=True) as session:
        loader = torch.utils.data.DataLoader([checks.inputs(i, False) for i in range(10)], batch_size=None)
        drawn = session.loader_pass(loader)
        dataset = dataset_info(trainer.train_dataset, session=session)
        for i, batch in enumerate(loader):
            drawn.data([i], inputs=batch, batch=batch, batch_index=i, epoch=0, shuffle=False,
                       dataset=dataset, pad_token_id=0, shift_labels=True)
            loss = model(**batch, num_items_in_batch=8).loss
            loss.backward()
            session.record_training_loss(loss, log=True)
            if i % 2:
                session.record_microbatches(2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                opt.zero_grad()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def same(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def compare(a, b):
    for key in ("weights", "states", "gradients", "batches", "evals"):
        same(a[key], b[key])
    for key in ("device", "bf16", "trainer", "backend", "model", "frames", "breaks"):
        assert a[key] == b[key]

    def history(trace):
        return [{k: v for k, v in h.items() if "per_sec" not in k and "runtime" not in k}
                for h in trace["history"]]

    same(history(a), history(b))


def launch(root, name, mode, *, cuda=False, faults=None, resume=None, records=None, start=0,
           packed=False, eval_nan=False, interrupt=False, fallback=False, bare_reference=None):
    import yaml
    from tensorquill.sink import read_end_marker

    folder = root / name
    folder.mkdir()
    records = records or folder / "records"
    run = records.parent.name
    path = records / f"{run}.rank0.jsonl"
    previous = read(path)
    cfg = dict(model_name_or_path=str(root / "model"), dataset_dir=str(root),
               dataset="neat" if packed else "ordinary", eval_dataset="validation", template="empty",
               stage="sft", do_train=True, do_eval=True, disable_shuffling=True, packing=packed,
               neat_packing=packed and mode != "reset", flash_attn="disabled", cutoff_len=32,
               finetuning_type="lora", lora_rank=4, lora_alpha=8, lora_dropout=0., lora_target="q_proj,v_proj",
               disable_gradient_checkpointing=True, gradient_checkpointing=False, low_cpu_mem_usage=cuda,
               per_device_train_batch_size=1, per_device_eval_batch_size=2, gradient_accumulation_steps=2,
               max_steps=5, learning_rate=0.001, lr_scheduler_type="constant", weight_decay=0., optim="adamw_torch",
               logging_steps=1, logging_nan_inf_filter=True, eval_strategy="steps", eval_steps=3,
               save_steps=1 if faults == checks.FAULTS or start == 1 else 2, seed=17, data_seed=17, report_to="none",
               overwrite_cache=True, use_cpu=not cuda, bf16=cuda, full_determinism=True, disable_tqdm=True,
               output_dir=str(folder / "out"), dataloader_num_workers=0, dataloader_pin_memory=cuda)
    if mode == "parity":
        cfg.update(eval_strategy="no", do_eval=False, save_strategy="no")
        del cfg["eval_dataset"]
    if resume:
        cfg["resume_from_checkpoint"] = str(resume)
    (folder / "train.yaml").write_text(yaml.safe_dump(cfg))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TENSORQUILL_", "ACCELERATE_", "WANDB_",
            "TORCH_COMPILE_", "MLFLOW_")) and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")}
    opts = dict(mode=mode, faults=faults or {}, interrupt=interrupt, eval_nan=eval_nan, packed=packed, cuda=cuda)
    probe = folder / "probe"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text("from _llamafactory_sft_run import install\ninstall()\n")
    env.update(PYTHONPATH=os.pathsep.join(str(p) for p in (probe, SDK / "src", SDK / "tests")),
               SFT_PROBE=json.dumps(opts), TENSORQUILL_DIR=str(records), TQ_RECIPE_RUN_ID=run,
               HF_HOME=str(folder / "cache"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled",
               DO_NOT_TRACK="1", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
               TORCH_LOGS="recompiles,graph_breaks", TORCHINDUCTOR_CACHE_DIR=str(folder / "inductor"))
    if mode == "disabled":
        env["TENSORQUILL_DISABLED"] = "1"
    if not cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    entry = ["-c", "from llamafactory.train.tuner import run_exp; run_exp()"] if mode == "direct" else [
        str(checks.LAUNCHER)]
    if bare_reference is not None:
        env["PYTHONPATH"] = str(SDK / "src")
    command = [sys.executable, "-B", *entry, "train.yaml", "max_steps=5"]
    if cuda:
        command = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=process-tree",
                   "--cudabacktrace=all:0", "--python-backtrace=cuda", "--osrt-backtrace-threshold=1000",
                   "--export=sqlite", "-o", "cuda", *command]
    print("launch", name, flush=True)
    with (folder / "run.log").open("w") as f:
        print(command, file=f, flush=True)
        result = subprocess.run(command, cwd=folder, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=300)
    (folder / "exit").write_text(str(result.returncode))
    log = (folder / "run.log").read_text()
    assert result.returncode == int(interrupt), (name, log[-3000:])
    if bare_reference is not None:
        assert not (folder / "trace.pt").exists()
        check_checkpoints(folder, bare_reference, 0, 5, 2, mode == "direct", run)
        if mode == "direct":
            assert not list(records.glob("*"))
        else:
            assert read_end_marker(path)["outcome"] == "closed"
            checks.check_loss(read(path), [b["term"] for b in bare_reference["batches"]], {})
        return
    assert (folder / "trace.pt").is_file(), (name, log[-3000:])
    trace = torch.load(folder / "trace.pt", weights_only=True, map_location="cpu")
    stop = 2 if interrupt else 5
    if interrupt:
        assert "RuntimeError: interrupted fifth microbatch" in log.splitlines(), log[-1000:]
        if mode == "on":
            assert trace["observer_failure"] and "TensorQuill observation failed" in log
    if cuda:
        check_gpu(folder, start, stop, cfg["save_steps"])
    assert trace["trainer"] == checks.TRAINER and not trace["frames"] and not trace["breaks"]
    native = mode in ("direct", "drop")
    assert trace["callbacks"] == (checks.BUILTINS if native else checks.ENABLED)
    inactive = native or mode == "disabled"
    if inactive:
        assert trace["hooks"] == trace["before"] == trace["after"] == []
    else:
        assert not trace["before"] and len(trace["hooks"]) == 2 and trace["hooks"] == trace["after"]
    if mode == "lifecycle":
        assert trace["reuse"] and trace["overlap"]
    if mode != "parity":
        saved = check_checkpoints(folder, trace, start, stop, cfg["save_steps"], inactive, run)
    if mode == "drop":
        assert read(path) == previous
        with pytest.raises(AssertionError, match="without a new capture attempt"):
            checks.check_capture(trace, read(path), {r["attempt"] for r in previous})
        print("rejected missing callback after native save", name, flush=True)
        return trace, []
    if mode == "reset":
        assert not cuda and not trace["isolated"]
        assert torch.equal(trace["batches"][0]["position_ids"], checks.inputs(0, True)["position_ids"])
        with pytest.raises(AssertionError):
            checks.check_inputs(trace["batches"][0], 0, True)
        return trace, []
    terms = check_training(folder, trace, start, stop, packed, faults or {})
    if packed and not cuda:
        assert trace["isolated"]
    if inactive:
        assert not list(records.glob("*"))
        return trace, []
    rows = read(path)
    marker = read_end_marker(path)
    assert marker["state"] == "closed" and marker["outcome"] == ("raised" if interrupt else "closed")
    if interrupt:
        assert marker["exception"] == "RuntimeError"
    assert rows[:len(previous)] == previous and {r["run_id"] for r in rows} == {run}
    fresh = checks.check_capture(trace, rows, {r["attempt"] for r in previous}, start, stop)
    assert rows[len(previous):] == fresh and marker["attempt"] == fresh[-1]["attempt"]
    train = checks.steps(fresh)
    checks.check_terms(train, terms)
    checks.check_counts(fresh, packed=packed, missing=mode == "lifecycle")
    if mode == "parity":
        from test_integration_twins import assert_same_records
        assert_same_records(path, folder / "plain.jsonl")
        return trace, rows
    saves = [(r["step"], r["checkpoint"]["save"]) for r in fresh if "save" in r.get("checkpoint", {})]
    assert [s["folder"] for _, s in saves] == saved
    assert all(step == s["after_step"] == int(Path(s["folder"]).name.split("-")[-1])-1 for step, s in saves)
    assert not any("more_saves" in r.get("checkpoint", {}) for r in fresh)
    if resume:
        assert train[0]["checkpoint"]["load"]["folder"] == str(resume)
        checks.check_resume(rows, start, "trainer" if fallback else "tensorquill")
        check_readers(train, checks.tq.build_evidence(rows), mode == "optout")
    elif not interrupt:
        checks.check_loss(rows, terms, faults or {})
    logged = [h["loss"] for h in trace["history"] if "loss" in h][start:]
    assert metrics(fresh, "trainer/loss") == list(enumerate(logged, start))
    expected = [(i, str(t.item()) if not t.isfinite() else t.item())
                for i, t in zip([i for i in (2, 4) if start <= i < stop], trace["evals"][:-1], strict=True)]
    assert metrics(fresh, "eval/loss") == expected
    if not interrupt:
        assert len(trace["evals"]) == len(expected) + 1
        assert all(t.isnan().item() == eval_nan for t in trace["evals"])
    for i, r in enumerate(train):
        hidden = [b["hidden"].double() for b in trace["batches"][2*i:2*i+2]]
        layer = r["layers"]["base_model.model.model.layers.0"]
        values = dict(mean=hidden[-1].mean(), std=hidden[-1].std(),
                      zero_frac=(hidden[-1] == 0).double().mean(), abs_max=max(h.abs().max() for h in hidden))
        for k, v in values.items():
            torch.testing.assert_close(layer[k], v.item(), rtol=1e-5, atol=1e-6)
    resolved = checks.resolve_attempts(rows)
    (folder / "resolved-history.json").write_text(json.dumps(resolved))
    (folder / "evidence.json").write_text(json.dumps(checks.tq.build_evidence(rows)))
    return trace, rows


def check_readers(train, evidence, optout):
    first = train[0]
    step = first["step"]
    note = first["checkpoint"]["load"]
    assert first["resume_position"]["trainer_next_step"] == step
    if optout:
        assert note["layout"] == {} and "counters" not in note and note["components"] == {}
        assert note["contents"] == dict(state="unavailable", why="layout")
        assert note["tensors"] == dict(state="unavailable", why="not_identified")
        assert all("dataset" not in r["data"] for r in train)
        assert evidence["run_state"]["state"] == "degraded"
        assert any(gap["check"] == "resume_state" and gap["rank"] == first["rank"] and gap["step"] == step
                   for gap in evidence.get("not_checked", []))
    else:
        assert note["layout"]["steps_completed"] == note["counters"]["global_step"] == step
        tensors = note["tensors"]
        assert tensors["state"] == "compared"
        assert tensors["model"] == tensors["trainable"] == tensors["checkpoint"] == tensors["matched"] == len(ADAPTERS)
        assert not any(gap["check"] == "resume_state" for gap in evidence.get("not_checked", []))


def metrics(rows, key):
    return [(r["step"], r["scalars"][key]) for r in rows if r.get("seq") is not None and key in r["scalars"]]


ADAPTERS = {f"base_model.model.model.layers.{b}.self_attn.{p}_proj.lora_{m}.default.weight"
            for b in range(2) for p in "qv" for m in "AB"}


def check_checkpoints(folder, trace, start, stop, interval, inactive, run):
    from safetensors.torch import load_file

    saved = []
    for step in range(start + 1, stop + 1):
        if step % interval != 0 and step != 5:
            continue
        path = folder / "out" / f"checkpoint-{step}"
        saved.append(str(path))
        assert json.loads((path / "trainer_state.json").read_text())["global_step"] == step
        assert (path / "rng_state.pth").stat().st_size and (path / "adapter_config.json").stat().st_size
        expected = {k.replace(".default.", "."): trace["weights"][step-start][k] for k in ADAPTERS}
        same(load_file(path / "adapter_model.safetensors"), expected)
        state = tuple(torch.load(path / f, weights_only=True, map_location="cpu")
                      for f in ("optimizer.pt", "scheduler.pt"))
        same(state, trace["states"][step-start])
        progress = path / "tensorquill-progress.json"
        if inactive:
            assert not progress.exists()
        else:
            assert json.loads(progress.read_text())["state"] == dict(version=1, run_id=run, next_step=step)
    return saved


def check_training(folder, trace, start, stop, packed, faults):
    assert trace["completed"] == list(range(1, 2*(stop-start)+1))
    assert set(trace["trainable"]) == ADAPTERS
    checks.check_parameters(trace["weights"], trace["gradients"], ADAPTERS)
    hashes, terms = [], []
    for i, batch in zip(range(2*start, 2*stop), trace["batches"], strict=True):
        checks.check_inputs(batch, i, packed)
        assert batch["step"] == i//2 and len(batch["backward"]) == 1 and batch["backward"][0] == 1
        assert batch["count"] == (44 if packed else 8)
        target = batch["labels"][:, 1:].flatten()
        logits = batch["logits"][:, :-1].double().flatten(0, 1)
        ref = torch.nn.functional.cross_entropy(logits, target, reduction="sum") / batch["count"]
        torch.testing.assert_close(batch["loss"].double(), ref, rtol=1e-6, atol=1e-6)
        expected = batch["loss"] + float(faults.get(i, 0))
        same(batch["term"], expected)
        terms.append(batch["term"])
        hashes.append(hashlib.sha256(batch["input_ids"].numpy().tobytes()).hexdigest())
    (folder / "input_hashes.json").write_text(json.dumps(hashes))
    logged = [h for h in trace["history"] if "loss" in h][start:]
    for i, (h, a, b) in enumerate(zip(logged, terms[::2], terms[1::2], strict=True), start):
        first = a if a.isfinite() else torch.zeros_like(a)
        filtered = first + (b if b.isfinite() else first)
        assert h["step"] == i+1 and h["loss"] == filtered.item()
    return terms


def check_gpu(folder, start, stop, interval):
    import sqlite3

    assert all((folder / file).stat().st_size for file in ("cuda.nsys-rep", "cuda.sqlite"))
    with closing(sqlite3.connect(f"file:{folder}/cuda.sqlite?mode=ro", uri=True)) as db:
        phases = {}
        for name, tid, begin, end in db.execute(
                "SELECT COALESCE(n.text,s.value), n.globalTid, n.start, n.end FROM NVTX_EVENTS n "
                "LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end>n.start"):
            phases.setdefault(name, []).append((tid, begin, end))
        assert len(phases.get("training", [])) == 1
        tid, begin, end = phases["training"][0]

        def interval_for(name):
            assert len(phases.get(name, [])) == 1, name
            owner, first, last = phases[name][0]
            assert owner == tid, name
            return first, last

        assert interval_for("initialization")[1] <= begin and interval_for("close")[0] >= end
        assert db.execute("SELECT 1 FROM OSRT_API WHERE globalTid=? AND start>=? AND end<=? AND end>start LIMIT 1",
                          (tid, begin, end)).fetchone()
        last = begin
        for step in range(start, stop):
            fetch, fetched = interval_for(f"fetch-{step}")
            first, done = interval_for(f"update-{step}")
            assert last <= fetch < fetched <= first < done <= end
            # Match the CPU launch to this host phase. Device execution can finish later.
            assert db.execute("""
                SELECT 1 FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON r.correlationId=k.correlationId
                  AND (r.globalTid >> 24)=(k.globalPid >> 24)
                JOIN CUDA_CALLCHAINS c ON c.id=r.callchainId
                WHERE r.globalTid=? AND r.start>=? AND r.end<=? AND r.end>r.start
                  AND k.start>=r.start AND k.end>k.start LIMIT 1
            """, (tid, first, done)).fetchone(), f"no attributed kernel for update {step}"
            last = done
            if (step + 1) % interval == 0 or step == 4:
                saved, last = interval_for(f"checkpoint-{step + 1}")
                assert done <= saved < last <= end


def suite(root, cuda):
    def arm(name, mode="on", **kw):
        return launch(root, name, mode, cuda=cuda, **kw)

    def pair(name, **options):
        off, _ = arm(name + "-off", "disabled", **options)
        on, rows = arm(name + "-on", **options)
        compare(off, on)
        return on, rows

    direct, _ = arm("direct", "direct")
    clean, clean_rows = pair("clean")
    compare(direct, clean)
    if cuda:
        again, _ = arm("repeat-on")
        reference, _ = arm("repeat-off", "disabled")
        compare(reference, clean)
        compare(reference, again)
    else:
        arm("native", "direct", bare_reference=clean)
        arm("example", bare_reference=clean)
        arm("parity", "parity")
    for name in ("empty", "stale"):
        records = root / name / "records"
        if name == "stale":
            records = root / "clean-on" / "records"
        dropped, _ = arm(name, "drop", records=records)
        compare(direct, dropped)
    lifecycle, _ = arm("reuse", "lifecycle")
    compare(clean, lifecycle)
    pair("interrupted", interrupt=True)
    pair("eval-nan", eval_nan=True)
    pair("packed", packed=True)
    if not cuda:
        arm("reset", "reset", packed=True)
    for name, faults in [("nan", {2: "nan"}), ("positive", {5: "inf"}), ("negative", {6: "-inf"}),
                         ("combined", checks.FAULTS)]:
        trace, raw = pair(name, faults=faults)
        for key in ("weights", "gradients", "states"):
            same(clean[key], trace[key])
    for name, step in (("restart", 4), ("rollback", 2), ("recovery", 1),
                       ("copy", 2), ("missing", 2), ("optout", 2)):
        source = root / ("combined-on" if step == 1 else "clean-on")
        checkpoint = source / "out" / f"checkpoint-{step}"
        if name == "optout":
            checkpoint = root / "missing" / checkpoint.name
        elif name in ("copy", "missing"):
            checkpoint = shutil.copytree(checkpoint, root / name / checkpoint.name,
                                         ignore=shutil.ignore_patterns("tensorquill*") if name == "missing" else None)
        records = source / "records"
        # Preserve the original raw path to branch each restart from the uninterrupted history.
        backup = shutil.copytree(records, root / ("baseline-" + name))
        off, _ = arm(name + "-off", "disabled", resume=checkpoint, start=step)
        on, rows = arm(name + "-on", "optout" if name == "optout" else "on",
                       resume=checkpoint, start=step, records=records, fallback=name in ("copy", "missing", "optout"))
        compare(off, on)
        for key in ("weights", "gradients", "states", "batches"):
            same(clean[key][step * (2 if key == "batches" else 1):], on[key])
        before = raw if step == 1 else clean_rows
        assert rows[:len(before)] == before
        records.rename(root / (name + "-on") / "records")
        backup.rename(records)
    print("SFT numerical, capture, packing and restart checks passed", flush=True)


def check_wheels(cuda, machine):
    suffix = "+cu126" if cuda else "+cpu"
    companion = "" if machine == "aarch64" and not cuda else suffix
    pins = {"torch": "2.6.0" + suffix, "torchvision": "0.21.0" + companion, "torchaudio": "2.6.0" + companion}
    for key, expected in pins.items():
        assert version(key) == expected, (key, version(key), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("assertions must be enabled")
    root = args.output.resolve()
    root.mkdir()
    assert sys.version_info[:3] == (3, 11, 11)
    check_wheels(args.cuda, platform.machine())
    pins = {"torchdata": "0.11.0", "llamafactory": "0.9.5", "transformers": "5.6.0",
            "trl": "0.24.0", "accelerate": "1.11.0", "peft": "0.18.1", "datasets": "4.0.0",
            "fsspec": "2025.3.0", "tokenizers": "0.22.2", "huggingface-hub": "1.5.0",
            "pyarrow": "20.0.0", "numpy": "2.2.6", "pytest": "8.4.2"}
    if args.cuda:
        pins.update(triton="3.2.0")
        assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(including_emulation=False)
        assert "A100" in torch.cuda.get_device_name() and torch.cuda.get_device_properties(0).total_memory > 79*10**9
    else:
        assert not torch.cuda.is_available()
    for key, expected in pins.items():
        assert version(key) == expected, (key, version(key), expected)
    from llamafactory.train.tuner import run_exp
    (root / "environment.json").write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), device=torch.cuda.get_device_name() if args.cuda else "cpu",
        modules={k: sys.modules[k].__file__ for k in ("torch", "torchaudio", "torchvision", *pins, "tensorquill") if k in sys.modules}
    ), indent=2))
    assert callable(run_exp) and Path(checks.tq.__file__).resolve() == SDK / "src/tensorquill/__init__.py"
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    with (root / "versions.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], check=True, stdout=f)
    fixture(root)
    suite(root, args.cuda)


if __name__ == "__main__":
    main()
