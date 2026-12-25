"""Does the pinned Unsloth run its optimized LoRA path under TRL's SFTTrainer with the TensorQuill callback, and does the
capture leave that training as it was? Run by hand from sdk/, on one CUDA device with bfloat16, in an environment that
holds the versions in `PINS`, each time into a new folder:

    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \\
    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python -B tests/_unsloth_run.py --out unsloth-gpu
    (the same with --break and another folder)

Nothing in this file has run with Unsloth: it was written on Dec 25, 2026 from Unsloth's source at commit ab0478ad7a
and unsloth_zoo's at d768b1ca, read without installing either, on a machine without CUDA. On such a machine Unsloth
takes its CPU backend, which installs none of the patches looked at here (`unsloth/_gpu_init.py` 392-396,
`unsloth/_cpu_init.py` 4-6), so there is no CPU mode. Every pin, name and count below is what the hand run must show,
not something a run has shown. `test_unsloth_recipe.py` holds the checks on the CPU with stand-ins for Unsloth.

The recipe is the TRL one of `examples/trl_sft_lora.py` (its tiny Llama, texts, order, schedule and seed), with what
Unsloth needs for its fused path, each read in its source: Unsloth imported before TRL, Transformers and PEFT
(`_gpu_init.py` 19-20, 141-151: otherwise "the unpatched versions run"); the model loaded through
`FastLanguageModel.from_pretrained` in bfloat16 without 4-bit or 8-bit loading and without changes to the tokenizer
(`models/loader.py` 1900-1913: 4-bit is its default); LoRA on all seven projections with no dropout and no bias,
since a layer is fused only when q, k, v, o, gate, up and down all carry it (`models/llama.py` 6290-6380), a float32
base taking PEFT's forward (6385-6389); no gradient checkpointing (its default is Unsloth's own, `models/llama.py`
5437); packing and padding-free set off, since Unsloth packs SFT data by default (`trainer.py` 243-252).

What is taken as proof is what ran, never a configuration or Unsloth's `_unsloth_fast_path` mark (`models/llama.py`
3919-3922): the autograd nodes of each training forward (`LoRA_QKV`, `LoRA_W`, `LoRA_MLP` in `kernels/fast_lora.py`
1824, 2213, 1034, and unsloth_zoo's `UnslothFusedLoss` in `fused_losses/cross_entropy_loss.py` 322), next to what each
layer binds (`apply_lora_qkv`, `apply_lora_o`; a binding alone proves nothing, since `apply_lora_qkv` itself can call
PEFT's projections, `kernels/fast_lora.py` 2180), the class forwards (`models/llama.py` 4157-4161) and the Trainer methods
Unsloth rewrites (`_fast_inner_training_loop`, `models/llama.py` 5240-5330; `_unsloth_training_step`,
`models/_utils.py` 7833-7883; its wrappers keep the name through `functools.wraps`, 7896, 7911). Unsloth's text
rewrites of `training_step`, applied by hand to Transformers 5.23.0's source on Dec 25, 2026, change only its name
and its `model.train()` call there: the step still calls `self.accelerator.backward(loss, **kwargs)`, where the
callback reads the loss, with Transformers' own scaling. The ranges Unsloth declares (`pyproject.toml` 225-238 at
ab0478ad7a, unsloth_zoo's 31-36 at d768b1ca) admit the recipe's Transformers 5.23.0, TRL 1.19.0, PEFT 0.22.0,
Datasets 5.2.0 and torch below 2.17; torch is pinned at 2.15.0, since on 2.11 unsloth_zoo computes the fused loss in
an opaque operator instead of `UnslothFusedLoss` (`fused_losses/cross_entropy_loss.py` 731). Each fit runs in a process of its own: without the capture, again without it, and with
it. `--break` replaces the last with a fit whose fused LoRA kernels Unsloth's own `_decline_fused_lora_for_fsdp` took
out (`models/llama.py` 4034), mark and configuration unchanged: the run must then exit 1 on the active-path check,
whatever its losses. That function gives nothing back when `UNSLOTH_FORCE_FUSED_LORA` is 1 (4041), so `--break` is
refused at the start while the variable is set, and a break that gave no layer back is refused as not taken; without
`--break` the variable changes nothing on one device with no launcher (`models/loader_utils.py` 200). The recipe's evaluation and checkpoints are left out. When the fit of the tiny Llama (width 32,
head dimension 8) fails, all fits are made again with the same Llama at width 256 (head dimension 64): report.json
names the model that ran and why the tiny one did not. A forward hook of the driver's own, the
same in every fit, counts the training calls of each block and of the head: the head is called in none, since the
fused loss reads its weight (`models/llama.py` 2495-2560), and the callback's records hold the two blocks.

Tolerances: the two fits without the capture decide. When they agree bit for bit, the fit with it must too. When they
do not, all three are compared at `FALLBACK`, the default tolerance of `torch.testing.assert_close` for bfloat16
(`torch/testing/_comparison.py` 98 in torch 2.15.0, read on Dec 25, 2026): a convention fixed before the run, not a
measurement of this stack. The run also records, for the owner to read and not as a check: the device kernels each fit
launched, Dynamo's frame counts, the calls that wait for the device, and the peak of allocated memory.

It exits 0 when every check passed, 1 when one refused, 2 when a package is missing, and report.json in the folder
says which. Several adapters, quantized bases, checkpointed activations, packing, distributed training and other
models are not looked at."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

SDK = Path(__file__).resolve().parents[1]
PINS = {"unsloth": "ab0478ad7adb15b78b8b434d3c6936550a1106b7", "unsloth_zoo": "d768b1ca507e4202581342f0ae7de74b08fac1f5",
        "trl": "1.19.0", "peft": "0.22.0", "transformers": "5.23.0", "datasets": "5.2.0", "accelerate": "1.16.0",
        "torch": "2.15.0"}  # what the owner's run must show: commits of the two installed from git, then versions
FIRST = ("peft", "transformers", "trl")  # what Unsloth must be imported before
FAST = {"apply_qkv": "apply_lora_qkv", "apply_o": "apply_lora_o"}
EXPECTED = {"LoRA_QKV": 2, "LoRA_W": 2, "LoRA_MLP": 2, "UnslothFusedLoss": 1}  # in one training forward of two blocks
CLASSES = {"LlamaAttention": "LlamaAttention_fast_forward", "LlamaDecoderLayer": "LlamaDecoderLayer_fast_forward",
           "LlamaModel": "LlamaModel_fast_forward"}
TRAINER = {"_inner_training_loop": "_fast_inner_training_loop", "training_step": "_unsloth_training_step"}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MODELS = {"tiny": (32, 64), "wide": (256, 512)}  # width and MLP width; "wide" only when the tiny one cannot be fitted
FALLBACK = (1.6e-2, 1e-5)  # rtol, atol: torch.testing.assert_close's default for bfloat16, see the docstring
WAITS = ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy")


def _imported(names):
    """Which of `names` this process has imported: an entry of None in `sys.modules` is an import refused."""
    return sorted({name.split(".")[0] for name, module in list(sys.modules.items()) if module is not None}
                  & set(names))


def executed(loss) -> Counter:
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
        stack.extend(next_node for next_node, _ in node.next_functions)
    return names


def check_active(graphs, bound, expected):
    """Each microbatch ran each optimized Function as often as `expected` says, and each layer binds the fast paths."""
    for at, graph in enumerate(graphs):
        for name, want in expected.items():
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
        for at, (one, two) in enumerate(zip(off["losses"], other["losses"], strict=True)):
            _close(one, two, f"loss of microbatch {at}", rtol, atol)
        for at, (one, two) in enumerate(zip(off["gradients"], other["gradients"], strict=True)):
            for name in one:
                _close(one[name], two[name], f"gradient of {name} at update {at}", rtol, atol)
        for name in off["trained"]:
            _close(off["trained"][name], other["trained"][name], name, rtol, atol)


def check_losses(records, counts):
    """One record for each update, numbered from 0, each with the loss of every microbatch the fit ran for it."""
    import tensorquill as tq

    numbers, want = [r["step"] for r in records], list(range(len(counts)))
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


def _child(mode, out, broken):
    """One fit in this process, saved as `<mode>.pt`: what ran, what each layer binds, losses, gradients, weights."""
    early = _imported(FIRST)
    assert not early, f"order: {', '.join(early)} imported before unsloth"
    import unsloth  # noqa: F401  first, so that its patches are in place before TRL, Transformers and PEFT load
    import torch
    from transformers import Trainer, TrainerCallback
    from transformers.models.llama import modeling_llama
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    import tensorquill as tq
    from tensorquill.integrations.huggingface import TensorQuillCallback

    sys.path.insert(0, str(SDK / "examples"))
    from framework_check import sft_inputs

    torch.use_deterministic_algorithms(True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        str(out / "base"), max_seq_length=32, dtype=torch.bfloat16, load_in_4bit=False, load_in_8bit=False,
        load_in_16bit=True, full_finetuning=False, fix_tokenizer=False)
    model = FastLanguageModel.get_peft_model(
        model, r=4, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules=TARGETS,
        use_gradient_checkpointing=False, random_state=17)
    if broken:
        from unsloth.models.llama import _decline_fused_lora_for_fsdp
        take_out(_decline_fused_lora_for_fsdp, model)
    inputs = sft_inputs([6, 2, 8, 1, 7, 0, 5, 3, 4, 9, 10, 11, 12])
    del inputs["peft_config"]
    conversations = inputs["train_dataset"]
    inputs.update(processing_class=tokenizer, train_dataset=conversations.select(range(11)))
    config = SFTConfig(
        output_dir=str(out / mode), use_cpu=False, bf16=True, activation_checkpointing=False,
        assistant_only_loss=True, loss_type="nll", max_length=32, packing=False, padding_free=False,
        num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=2,
        train_sampling_strategy="sequential", seed=17, data_seed=17, dataloader_pin_memory=False,
        optim="adamw_torch", learning_rate=0.001, lr_scheduler_type="constant", weight_decay=0.0,
        logging_steps=1, logging_nan_inf_filter=True, save_strategy="no", eval_strategy="no",
        report_to=[], disable_tqdm=True)
    capture = mode in ("on", "broken")
    os.environ["TENSORQUILL_DIR"] = str(out / mode / "records")
    callback = TensorQuillCallback(run_id="unsloth-sft-lora", batch_stats=True, shift_labels=True, metrics=True,
                                   every=1) if capture else None
    trainer = SFTTrainer(model=model, args=config, callbacks=[callback] if capture else [], **inputs)
    params = dict(trainer.model.named_parameters())
    trainable = [k for k, p in params.items() if p.requires_grad]
    start = {k: p.detach().clone() for k, p in params.items()}
    losses, graphs, steps, gradients = [], [], [], []

    class Observer(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            gradients.append({k: params[k].grad.detach().clone() for k in trainable})

    compute_loss = trainer.compute_loss

    def observe(model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        if model.training:
            graphs.append(executed(loss[0] if return_outputs else loss))
            losses.append((loss[0] if return_outputs else loss).detach().clone())
            steps.append(trainer.state.global_step)
        return loss

    calls = Counter()
    trainer.add_callback(Observer())
    trainer.compute_loss = observe
    layers = trainer.model.base_model.model.model.layers
    for name, module in [("lm_head", trainer.model.base_model.model.lm_head),
                         *((f"layer {at}", layer) for at, layer in enumerate(layers))]:
        module.register_forward_hook(lambda *_, name=name: calls.update([name] if torch.is_grad_enabled() else []))
    bound = [{slot: getattr(getattr(layer.self_attn, slot), "__name__", None) for slot in FAST} for layer in layers]
    names = {**{c: getattr(modeling_llama, c).forward.__name__ for c in CLASSES},
             **{m: getattr(Trainer, m).__name__ for m in TRAINER}}
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.profiler.profile(activities=activities) as profile:
            trainer.train()
    finally:
        if callback is not None:
            callback.close()
    events = profile.events()
    kernels = sorted({e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA})
    waits = Counter(e.name for e in events if e.name.startswith(WAITS))
    from torch._dynamo.utils import counters

    end = {k: p.detach().clone() for k, p in params.items()}
    torch.save(dict(
        bound=bound, names=names, graphs=graphs, steps=steps, versions=_versions(),
        losses=[t.float().cpu() for t in losses],
        gradients=[{k: g.float().cpu() for k, g in grads.items()} for grads in gradients],
        trained={k: end[k].float().cpu() for k in trainable},
        moved={k: (end[k].float() - start[k].float()).abs().max().item() for k in trainable},
        frozen_changed=[k for k in params if k not in trainable and not torch.equal(start[k], end[k])],
        kernels=kernels, waits=dict(waits), frames=dict(counters["frames"]), calls=dict(calls),
        peak_memory=torch.cuda.max_memory_allocated(),
        records=tq.load_records(out / mode / "records" / "unsloth-sft-lora.rank0.jsonl") if capture else None,
    ), out / f"{mode}.pt")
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


def _fits(out, broken):
    import torch

    runs = {}
    for mode in ("off", "again", "broken" if broken else "on"):
        command = [sys.executable, "-B", __file__, "--child", mode, "--out", str(out)]
        done = subprocess.run(command + (["--break"] if mode == "broken" else []), cwd=SDK, capture_output=True,
                              text=True)
        log = out / f"{mode}.log"
        log.write_text(done.stdout + done.stderr, encoding="utf-8")
        assert done.returncode == 0, fit_failed(mode, done.returncode, done.stdout + done.stderr, log)
        runs[mode] = torch.load(out / f"{mode}.pt", weights_only=False)
    return runs


def main(argv=None):
    """Exit 0 when every check passed, 1 when one refused, 2 when a package is missing; report.json says which."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--break", dest="broken", action="store_true")
    parser.add_argument("--child", choices=("off", "again", "on", "broken"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    if args.child:
        return _child(args.child, out, args.broken)
    out.mkdir(parents=True)
    report = {"passed": False, "missing": [], "refused": None}
    try:
        assert not (args.broken and "UNSLOTH_FORCE_FUSED_LORA" in os.environ), (
            "environment: UNSLOTH_FORCE_FUSED_LORA is set, and --break is refused whenever it is, so that the run's "
            "result cannot depend on it (at 1, Unsloth gives no fused kernel back); unset it")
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
        for model in MODELS:
            _base(model, out / model / "base")
            try:
                runs = _fits(out / model, args.broken)
                break
            except AssertionError as refusal:
                if model != "tiny" or not str(refusal).startswith("off:"):
                    raise
                report["tiny"] = str(refusal)
        report["model"] = model
        last = runs["broken" if args.broken else "on"]
        report["fits"] = {mode: {k: run[k] for k in ("names", "bound", "steps", "calls", "kernels", "waits", "frames",
                                                    "peak_memory", "versions")} for mode, run in runs.items()}
        report["losses"] = {mode: [t.item() for t in run["losses"]] for mode, run in runs.items()}
        for name, want in {**CLASSES, **TRAINER}.items():
            assert last["names"][name] == want, f"active: {name} is {last['names'][name]}, not {want}"
        try:
            check_trace(runs["off"], runs["again"], runs["off"], EXPECTED)
            exact = True
        except AssertionError as refusal:
            if not str(refusal).startswith("parity:"):
                raise
            exact = False
        report["bit_exact"] = exact
        check_trace(runs["off"], runs["again"], last, EXPECTED, *((0.0, 0.0) if exact else FALLBACK))
        counts = [last["steps"].count(step) for step in sorted(set(last["steps"]))]
        check_losses(last["records"], counts)
        microbatches = len(last["steps"])
        assert last["calls"] == {f"layer {at}": microbatches for at in range(2)}, f"hooks: training calls {last['calls']}"
        blocks = sorted(last["records"][0].get("layers", {}))
        assert len(blocks) == 2, f"hooks: the first record holds {blocks}"
        check_hooks(last["records"], blocks, bypassed=[])
        report["passed"] = True
        return 0
    except AssertionError as refusal:
        report["refused"] = str(refusal)
        return 1
    finally:
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
