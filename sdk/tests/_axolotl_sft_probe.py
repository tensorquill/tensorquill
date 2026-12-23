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
from contextlib import nullcontext
import copy
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import warnings

import torch

SDK = Path(__file__).resolve().parents[1]
PLUGIN = "axolotl_sft_lora.TensorQuillPlugin"


def phase(name):
    return torch.cuda.nvtx.range(name) if torch.cuda.is_available() else nullcontext()


def watched_backend(trace):
    from torch._dynamo.backends.registry import lookup_backend

    inductor = lookup_backend("inductor")

    def backend(gm, inputs, **kwargs):
        graph = len(trace["compiled"])
        trace["compiled"].append(len(trace["batches"]) - 1)
        compiled = inductor(gm, inputs, **kwargs)

        def run(*args):
            shapes = [list(arg.shape) for arg in args if isinstance(arg, torch.Tensor)]
            out = compiled(*args)
            trace["returned"].append((len(trace["batches"]) - 1, graph, shapes))
            return out

        return run
    return backend


def observe(cfg, trainer):
    """Observe outside forward. Leave Accelerator.backward and Trainer.training_step intact."""
    from accelerate import Accelerator
    from axolotl.integrations.base import PluginManager
    from peft import PeftModel
    from torch._dynamo.utils import counters
    from transformers import TrainerCallback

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
    trace["initial_hooks"] = hook_ids()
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

    class Watch(TrainerCallback):
        def on_train_begin(self, *a, **kw):
            trace["hooks"] = hook_ids()
            snapshot()

        def on_substep_end(self, *a, **kw):
            trace["completed"].append(len(trace["batches"]))

        def on_pre_optimizer_step(self, *a, **kw):
            trace["completed"].append(len(trace["batches"]))
            trace["gradients"].append({k: p.grad.detach().clone() for k, p in model.named_parameters()
                                       if p.grad is not None})

        def on_step_end(self, *a, **kw):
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
        with phase(f"training forward {index}"):
            loss, output = compute_loss(model, dict(inputs, output_hidden_states=True),
                                        return_outputs=True, num_items_in_batch=num_items_in_batch)
        batch["hidden"] = output.hidden_states[1].detach().clone()
        if str(index) in opts["faults"]:
            loss = loss + float(opts["faults"][str(index)])
        batch["term"] = loss.detach().clone()
        loss.register_hook(batch["backward"].append)
        return (loss, output) if return_outputs else loss

    observer = Watch()
    trainer.add_callback(observer)
    trainer.compute_loss = compute

    def run(*a, **kw):
        try:
            with phase("train"), warnings.catch_warnings():
                if opts["interrupt"]:
                    warnings.filterwarnings("error", message=".*TensorQuill.*")
                return train(*a, **kw)
        except BaseException as error:
            trace["exception"] = (type(error).__name__, str(error))
            raise
        finally:
            with phase("close"):
                for callback in captured:
                    callback.close()
            trace["restored"] = original == (trainer.training_step, trainer.get_batch_samples,
                                              trainer._save_checkpoint, Accelerator.backward)
            trace["final_hooks"] = hook_ids()
            trace["frames"] = dict(counters["frames"])
            trace["breaks"] = dict(counters["graph_break"])
            trace["history"] = json.loads(json.dumps(trainer.state.log_history, default=float))
            trainer.remove_callback(observer)
            del trainer.train, trainer.compute_loss
            if opts["graph"]:
                del plugin.to_kwargs
            torch.save(trace, "trace.pt")

    trainer.train = run


if __name__ != "__main__":
    from axolotl.integrations.base import BasePlugin

    class Probe(BasePlugin):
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
           padded=False, native=False, cuda=False):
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
        cfg["save_steps"] = 1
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
               AX_TEST=json.dumps(dict(graph=graph, faults=faults or {}, interrupt=interrupt)))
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
