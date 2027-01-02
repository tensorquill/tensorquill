"""What the Unsloth verification driver (`_unsloth_run.py`) must accept and refuse, on the CPU and without Unsloth,
which is not installed here and on a CPU takes its own backend that skips every GPU patch. Nothing here says that an
Unsloth kernel ran: the "optimized" path below is a stand-in, autograd Functions named as Unsloth's that compute the
LoRA projections and the loss from the weights, so that the module calls are bypassed as Unsloth's fused paths bypass
them. The capture, the Accelerator loop and the evidence run for real, in one process; the driver's fits in processes
of their own run only by hand, on a GPU."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import tensorquill as tq
from _unsloth_run import check_active, check_hooks, check_losses, check_trace, executed, fit_failed, take_out

WIDTH, VOCAB, RANK, SCALE = 16, 32, 4, 2.0
BLOCKS = ["model.layers.0", "model.layers.1"]
EXPECTED = {"LoRA_QKV": 2, "LoRA_W": 2, "UnslothFusedLoss": 1}  # nodes in the graph of one training forward


def _needs(name):
    if importlib.util.find_spec(name) is None:
        pytest.importorskip(name, reason=f"could not import '{name}': No module named '{name}'")


class Fused(torch.autograd.Function):
    """Computes `compute(*tensors)` without recording the module calls, and its gradients by recomputing it."""

    @staticmethod
    def forward(ctx, compute, *tensors):
        ctx.compute = compute
        ctx.save_for_backward(*tensors)
        return compute(*tensors)

    @staticmethod
    def backward(ctx, *grads):
        tensors = ctx.saved_tensors
        with torch.enable_grad():
            inputs = [t.detach().requires_grad_(t.requires_grad) for t in tensors]
            outputs = ctx.compute(*inputs)
            outputs = outputs if isinstance(outputs, tuple) else (outputs,)
            wanted = [t for t in inputs if t.requires_grad]
            found = iter(torch.autograd.grad(outputs, wanted, grads, allow_unused=True))
        return (None, *(next(found) if t.requires_grad else None for t in inputs))


LoRA_QKV, LoRA_W, UnslothFusedLoss = (type(name, (Fused,), {}) for name in EXPECTED)


def _lora(x, weight, a, b):
    return x @ weight.T + (x @ a.T) @ b.T * SCALE


def _weights(*layers):
    return [t for layer in layers for t in (layer.base_layer.weight, layer.lora_A.weight, layer.lora_B.weight)]


class Lora(nn.Module):
    """PEFT's `lora.Linear` as far as it matters here: a frozen base, A and B, scale 2, no dropout, no bias."""

    def __init__(self):
        super().__init__()
        self.base_layer = nn.Linear(WIDTH, WIDTH, bias=False).requires_grad_(False)
        self.lora_A = nn.Linear(WIDTH, RANK, bias=False)
        self.lora_B = nn.Linear(RANK, WIDTH, bias=False)
        nn.init.normal_(self.lora_B.weight, std=0.02)

    def forward(self, x):
        return _lora(x, self.base_layer.weight, self.lora_A.weight, self.lora_B.weight)


def original_apply_qkv(self, x):
    return self.q_proj(x), self.k_proj(x), self.v_proj(x)


def original_apply_o(self, x):
    return self.o_proj(x)


def apply_lora_qkv(self, x):
    return LoRA_QKV.apply(lambda x, *w: tuple(_lora(x, *w[i:i + 3]) for i in (0, 3, 6)),
                          x, *_weights(self.q_proj, self.k_proj, self.v_proj))


def apply_lora_o(self, x):
    return LoRA_W.apply(_lora, x, *_weights(self.o_proj))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (Lora() for _ in range(4))
        self.apply_qkv, self.apply_o = original_apply_qkv, original_apply_o

    def forward(self, x):
        q, k, v = self.apply_qkv(self, x)
        mask = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool).tril()
        scores = (q @ k.transpose(-1, -2) / WIDTH ** 0.5).masked_fill(~mask, float("-inf"))
        return x + self.apply_o(self, scores.softmax(-1) @ v)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, WIDTH).requires_grad_(False)
        self.layers = nn.ModuleList(Attention() for _ in BLOCKS)
        self.skip = None  # a block called through its forward, so that its hook never fires

    def forward(self, ids):
        x = self.embed_tokens(ids)
        for at, layer in enumerate(self.layers):
            x = layer.forward(x) if at == self.skip else layer(x)
        return x


def _ce(logits, labels):
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())


class CausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = {"model_type": "llama", "use_fused_lora": True}  # what a label says, never read as proof
        self.model = Model()
        self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False).requires_grad_(False)
        self.fused_loss = False

    def forward(self, input_ids, labels):
        hidden = self.model(input_ids)
        if self.fused_loss:  # the head's weight is read, and the head is never called
            return UnslothFusedLoss.apply(lambda h, w: _ce(h @ w.T, labels), hidden, self.lm_head.weight)
        return _ce(self.lm_head(hidden), labels)


def _patch(model):
    for layer in model.model.layers:
        layer.apply_qkv, layer.apply_o = apply_lora_qkv, apply_lora_o
    model.fused_loss = True
    for module in model.modules():
        module._unsloth_fast_path = True


def _unpatched(model):
    """The deliberate break: the optimized paths are taken out, and the label and the configuration stay. Like Unsloth's
    own, it says how many layers gave their fast paths back."""
    given = 0
    for layer in model.model.layers:
        given += layer.apply_qkv is apply_lora_qkv
        layer.apply_qkv, layer.apply_o = original_apply_qkv, original_apply_o
    model.fused_loss = False
    return given


def _train(kind, capture=True, bypass_at=None, skip=None, plant=None, updates=3, accumulation=2, hold=None, touch=None,
           watch=(*BLOCKS, "lm_head")):
    """Three updates of two microbatches each through a real Accelerator, with or without the capture. The microbatch at
    `bypass_at` calls `backward` on its loss itself, outside the Accelerator; `plant` adds a value to the loss of one
    microbatch, which leaves its gradients as they were. The adapter `hold` gets zero gradients, so it never moves; the
    frozen weight `touch` is changed once training is over; the capture watches the modules `watch`."""
    _needs("accelerate")
    from accelerate import Accelerator
    from accelerate.utils import GradientAccumulationPlugin

    from tensorquill.integrations.accelerator import watch_accelerator

    torch.manual_seed(17)
    model = CausalLM()
    if kind != "plain":
        _patch(model)
    if kind == "unpatched":
        _unpatched(model)
    model.model.skip = skip
    frozen = {k: p.detach().clone() for k, p in model.named_parameters() if not p.requires_grad}
    start = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    # These batches come from a list. A loader left open by another fit never ends their window.
    plugin = GradientAccumulationPlugin(num_steps=accumulation, sync_with_dataloader=False)
    accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=plugin)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    gradients, params = [], dict(model.named_parameters())
    if hold is not None:
        def zero(*_):
            params[hold].grad.zero_()
        optimizer.register_step_pre_hook(zero)
    optimizer.register_step_pre_hook(lambda *_: gradients.append(
        {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.requires_grad}))
    model, optimizer = accelerator.prepare(model, optimizer)
    sink = tq.MemorySink()
    session = tq.init(model, sink=sink, every=1, layers=list(watch), grads=True, heartbeat_seconds=None,
                      stack_seconds=None) if capture else None
    watcher = watch_accelerator(session, accelerator=accelerator) if capture else None
    generator = torch.Generator().manual_seed(42)
    batches = [torch.randint(0, VOCAB, (2, 8), generator=generator) for _ in range(updates * accumulation)]
    losses, graphs = [], []
    try:
        for at, ids in enumerate(batches):
            with accelerator.accumulate(model):
                loss = model(ids, ids)
                if plant is not None and at == plant[0]:
                    loss = loss + plant[1]
                graphs.append(executed(loss))
                losses.append(loss.detach().clone())
                if at == bypass_at:
                    (loss / accumulation).backward()
                else:
                    accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()
    finally:
        if capture:
            watcher.close()
            session.close()
    if touch is not None:
        with torch.no_grad():
            params[touch].add_(1.0)
    trained = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    after = {k: p.detach().clone() for k, p in model.named_parameters() if not p.requires_grad}
    bound = [{"apply_qkv": layer.apply_qkv.__name__, "apply_o": layer.apply_o.__name__} for layer in model.model.layers]
    return dict(records=sink.records if capture else None, losses=losses, graphs=graphs, bound=bound,
                gradients=gradients, trained=trained, steps=[at // accumulation for at in range(len(batches))],
                label=all(getattr(m, "_unsloth_fast_path", False) for m in model.modules()),
                moved={k: (trained[k] - start[k]).abs().max().item() for k in start},
                frozen_changed=[k for k in frozen if not torch.equal(frozen[k], after[k])])


def test_stand_in_optimized_path_is_shown_by_what_ran_in_every_microbatch():
    run = _train("patched")
    assert run["label"] and not run["frozen_changed"] and min(run["moved"].values()) > 0
    assert len(run["graphs"]) == 6 and len(run["gradients"]) == 3
    check_active(run["graphs"], run["bound"], EXPECTED)


def test_stand_in_trace_whose_patch_was_taken_out_is_rejected_though_its_losses_agree():
    """The deliberate break: the same configuration and label, the patch taken out. The losses agree with the patched
    control to float rounding, and the trace must still be rejected, on what ran and not on the losses."""
    patched, unpatched = _train("patched"), _train("unpatched")
    assert unpatched["label"] and unpatched["bound"] == [{"apply_qkv": "original_apply_qkv",
                                                          "apply_o": "original_apply_o"}] * 2
    for one, two in zip(patched["losses"], unpatched["losses"], strict=True):
        torch.testing.assert_close(one, two, rtol=1e-5, atol=1e-6)
    with pytest.raises(AssertionError, match=r"^active: microbatch 0 ran LoRA_QKV 0 times, not 2"):
        check_active(unpatched["graphs"], unpatched["bound"], EXPECTED)


def test_stand_in_label_and_bindings_without_the_runs_establish_nothing():
    """Bindings that name the fast functions, with graphs in which they never ran (a forward that does not go through
    them): refused. And graphs that hold them, with bindings that name the originals: refused too."""
    patched, plain = _train("patched"), _train("plain")
    with pytest.raises(AssertionError, match=r"^active: microbatch 0 ran LoRA_QKV 0 times"):
        check_active(plain["graphs"], patched["bound"], EXPECTED)
    with pytest.raises(AssertionError, match=r"^active: layer 0 binds original_apply_qkv"):
        check_active(patched["graphs"], plain["bound"], EXPECTED)


def test_stand_in_controls_off_and_on_agree_and_a_changed_update_or_gradient_is_refused():
    """Off, again off, and on, each from the same seed, inputs, model state and optimizer, in this one process."""
    off, again, on = _train("patched", capture=False), _train("patched", capture=False), _train("patched")
    check_trace(off, again, on, EXPECTED)
    nudged = dict(on, trained={k: v + (1e-3 if k.endswith("lora_B.weight") else 0) for k, v in on["trained"].items()})
    with pytest.raises(AssertionError, match=r"^parity: .*lora_B"):
        check_trace(off, again, nudged, EXPECTED)
    pushed = dict(on, gradients=[*on["gradients"][:2], {k: v * 1.01 for k, v in on["gradients"][2].items()}])
    with pytest.raises(AssertionError, match=r"^parity: gradient of .* at update 2"):
        check_trace(off, again, pushed, EXPECTED)
    with pytest.raises(AssertionError, match=r"^active:"):
        check_trace(off, again, _train("unpatched"), EXPECTED)


def test_stand_in_backward_outside_the_accelerator_is_reported_and_refused():
    """The callback reads the loss at `Accelerator.backward`; a microbatch whose backward bypasses it leaves its
    update with one contribution of two, and the check names the update."""
    clean, bypassed = _train("patched"), _train("patched", bypass_at=2)
    check_losses(clean["records"], [2, 2, 2])
    assert [tq.training_loss(r)["contributions"] for r in bypassed["records"]] == [2, 1, 2]
    with pytest.raises(AssertionError, match=r"^losses: update 1 has 1 contribution\(s\), not 2"):
        check_losses(bypassed["records"], [2, 2, 2])


def test_stand_in_non_finite_loss_is_read_at_the_backward_of_its_update():
    """A NaN added to the loss of the third microbatch leaves the gradients finite: the evidence names update 1 and the
    training loss, as it would before a Trainer's logging filter, and the next update is clean."""
    run = _train("patched", plant=(2, float("nan")))
    assert all(math.isfinite(g.abs().max().item()) for grads in run["gradients"] for g in grads.values())
    evidence = tq.build_evidence(run["records"])
    first = evidence["training_loss"]["first_non_finite"]
    assert (first["step"], first["name"], first["contributions"], first["value"]) == (1, "train/loss", 2, "nan")
    hit, = [hit for hit in evidence["incidents"] if hit["kind"] == "non_finite"]
    assert hit["step"] == 1 and hit["gradients"] == []
    assert math.isfinite(tq.training_loss(run["records"][2])["value"])


def test_stand_in_missing_block_hook_is_reported_and_refused_and_the_bypassed_head_is_expected():
    clean, skipped = _train("patched"), _train("patched", skip=1)
    for run, unread in ((clean, ["lm_head"]), (skipped, ["lm_head", "model.layers.1"])):
        entry = next(n for n in tq.build_evidence(run["records"])["not_checked"] if n.get("check") == "layers")
        assert sorted(entry["modules"]) == unread and "not called on any step" in entry["reason"]
    check_hooks(clean["records"], BLOCKS, bypassed=["lm_head"])
    with pytest.raises(AssertionError, match=r"^hooks: model.layers.1 is in no record"):
        check_hooks(skipped["records"], BLOCKS, bypassed=["lm_head"])
    with pytest.raises(AssertionError, match=r"^hooks: lm_head"):
        check_hooks(_train("plain")["records"], BLOCKS, bypassed=["lm_head"])


def _three(**options):
    """Off, again off, and on, each from the same seed and with the same options."""
    return (_train("patched", capture=False, **options), _train("patched", capture=False, **options),
            _train("patched", **options))


def test_stand_in_a_frozen_weight_that_changed_is_refused_by_name():
    """The same frozen weight changed in all three fits, which agree in everything else."""
    check_trace(*_three(), EXPECTED)
    with pytest.raises(AssertionError, match=r"^frozen: in off, model\.layers\.0\.q_proj\.base_layer\.weight changed$"):
        check_trace(*_three(touch="model.layers.0.q_proj.base_layer.weight"), EXPECTED)


def test_stand_in_an_adapter_that_did_not_move_is_refused_by_name():
    """One adapter held where it started in all three fits, which agree in everything else."""
    check_trace(*_three(), EXPECTED)
    with pytest.raises(AssertionError, match=r"^adapters: in off, model\.layers\.1\.k_proj\.lora_B\.weight did not move$"):
        check_trace(*_three(hold="model.layers.1.k_proj.lora_B.weight"), EXPECTED)


def test_stand_in_a_microbatch_too_few_or_too_many_is_refused():
    """The fit with the capture without its last microbatch, and with its last microbatch counted twice."""
    off, again, on = _three()
    check_trace(off, again, on, EXPECTED)
    fewer = dict(on, losses=on["losses"][:-1], graphs=on["graphs"][:-1], steps=on["steps"][:-1])
    with pytest.raises(AssertionError, match=r"^microbatches: on ran 5 microbatch\(es\), off ran 6$"):
        check_trace(off, again, fewer, EXPECTED)
    more = dict(on, losses=[*on["losses"], on["losses"][-1]], graphs=[*on["graphs"], on["graphs"][-1]],
                steps=[*on["steps"], on["steps"][-1]])
    with pytest.raises(AssertionError, match=r"^microbatches: on ran 7 microbatch\(es\), off ran 6$"):
        check_trace(off, again, more, EXPECTED)


def test_stand_in_fits_that_made_different_numbers_of_updates_are_refused_with_both_counts():
    """The same six microbatches grouped into four updates in the fit with the capture, each update with its set."""
    off, again, on = _three()
    check_trace(off, again, on, EXPECTED)
    regrouped = dict(on, steps=[0, 0, 1, 1, 2, 3], gradients=[*on["gradients"], on["gradients"][2]])
    with pytest.raises(AssertionError, match=r"^updates: on made 4 update\(s\), off made 3$"):
        check_trace(off, again, regrouped, EXPECTED)


def test_stand_in_each_fit_holds_one_set_of_gradients_for_each_update():
    """No gradients in any fit, then one fit with a set too few, a set too many, and an empty set."""
    off, again, on = _three()
    check_trace(off, again, on, EXPECTED)
    with pytest.raises(AssertionError, match=r"^gradients: off holds 0 set\(s\) of gradients for 3 update\(s\)$"):
        check_trace(*(dict(run, gradients=[]) for run in (off, again, on)), EXPECTED)
    with pytest.raises(AssertionError, match=r"^gradients: on holds 2 set\(s\) of gradients for 3 update\(s\)$"):
        check_trace(off, again, dict(on, gradients=on["gradients"][:2]), EXPECTED)
    with pytest.raises(AssertionError, match=r"^gradients: on holds 4 set\(s\) of gradients for 3 update\(s\)$"):
        check_trace(off, again, dict(on, gradients=[*on["gradients"], on["gradients"][2]]), EXPECTED)
    with pytest.raises(AssertionError, match=r"^gradients: in on, update 1 holds 0 of 16 adapters' gradients$"):
        check_trace(off, again, dict(on, gradients=[on["gradients"][0], {}, on["gradients"][2]]), EXPECTED)


def test_stand_in_updates_numbered_with_a_repeat_or_a_gap_are_refused():
    records = _train("patched")["records"]
    check_losses(records, [2, 2, 2])
    repeated = [dict(record, step=step) for record, step in zip(records, [0, 1, 1], strict=True)]
    with pytest.raises(AssertionError, match=r"^steps: the records are numbered \[0, 1, 1\], not \[0, 1, 2\]$"):
        check_losses(repeated, [2, 2, 2])
    skipped = [dict(record, step=step) for record, step in zip(records, [0, 1, 3], strict=True)]
    with pytest.raises(AssertionError, match=r"^steps: the records are numbered \[0, 1, 3\], not \[0, 1, 2\]$"):
        check_losses(skipped, [2, 2, 2])


def test_stand_in_a_module_listed_unread_that_should_be_read_and_the_reverse_are_refused():
    """A block whose hook never fired, listed unread where the head alone should be; and a bypassed head that the
    capture never watched, so that nothing lists it unread."""
    clean, skipped, unwatched = _train("patched"), _train("patched", skip=1), _train("patched", watch=BLOCKS)
    check_hooks(clean["records"], BLOCKS, bypassed=["lm_head"])
    check_hooks(unwatched["records"], BLOCKS, bypassed=[])
    with pytest.raises(AssertionError, match=r"^hooks: not_checked names model\.layers\.1 as unread, which should "):
        check_hooks(skipped["records"], BLOCKS[:1], bypassed=["lm_head"])
    with pytest.raises(AssertionError, match=r"^hooks: not_checked does not name lm_head as unread"):
        check_hooks(unwatched["records"], BLOCKS, bypassed=["lm_head"])


def test_stand_in_a_block_missing_from_some_records_is_refused_with_its_steps():
    """A block lost on steps 0 and 2 and kept on step 1: `not_checked` names only modules never called, so the check
    itself names the block and the steps."""
    records = _train("patched")["records"]
    check_hooks(records, BLOCKS, bypassed=["lm_head"])
    lost = [dict(record, layers={k: v for k, v in record["layers"].items() if k != "model.layers.1"})
            if record["step"] in (0, 2) else record for record in records]
    with pytest.raises(AssertionError, match=r"^hooks: model\.layers\.1 is missing from the records of steps \[0, 2\]$"):
        check_hooks(lost, BLOCKS, bypassed=["lm_head"])


def test_a_failed_fit_is_refused_with_how_it_ended_and_its_whole_log(tmp_path):
    """A fit killed by a signal prints nothing and says so; otherwise the log's last line is quoted as written, and the
    log is named in the same sentence."""
    log = tmp_path / "off.log"
    assert fit_failed("off", -9, "", log) == (
        f"off: the fit was killed by signal 9; it printed nothing; its whole output is in {log}")
    assert fit_failed("broken", 1, "Traceback (most recent call last):\nAssertionError: break: the break did not take\n",
                      log) == (f"broken: the fit exited 1; the last line of its log is 'AssertionError: break: the "
                               f"break did not take'; its whole output is in {log}")


def test_stand_in_a_break_that_takes_nothing_out_is_refused():
    """The break gives both layers back; given again, as Unsloth's does under UNSLOTH_FORCE_FUSED_LORA=1, it gives none."""
    model = CausalLM()
    _patch(model)
    assert take_out(_unpatched, model) == 2
    with pytest.raises(AssertionError, match=r"^break: the break did not take"):
        take_out(_unpatched, model)


def _driver(tmp_path, name, *prelude, args=(), **environment):
    tests = Path(__file__).resolve().parent
    code = "".join(f"import {module}\n" for module in prelude) + (
        f"import sys\nsys.path.insert(0, {str(tests)!r})\nimport _unsloth_run\n"
        f"sys.exit(_unsloth_run.main({['--out', str(tmp_path / name), *args]!r}))\n")
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **environment))
    return done, json.loads((tmp_path / name / "report.json").read_text())


def test_the_driver_requires_assertions_in_parent_and_child(tmp_path):
    driver = Path(__file__).with_name("_unsloth_run.py")
    out = tmp_path / "result"
    for level in ("1", "2"):
        for args in (("--break",), ("--child", "broken")):
            done = subprocess.run([sys.executable, "-S", "-B", driver, "--out", out, *args],
                                  env=dict(os.environ, PYTHONPATH="", PYTHONOPTIMIZE=level),
                                  capture_output=True, text=True, timeout=30)
            assert done.returncode == 2 and "assert" in done.stderr, done.stderr
            assert not out.exists()


def test_the_driver_stops_naming_unsloth_when_it_is_missing(tmp_path):
    """Nothing is skipped: without Unsloth the driver exits 2 and names it."""
    if importlib.util.find_spec("unsloth") is not None:
        pytest.skip("unsloth is installed here")
    done, report = _driver(tmp_path, "alone")
    assert (done.returncode, report["missing"], report["passed"]) == (2, ["unsloth"], False), done.stderr


def test_the_driver_refuses_a_break_while_unsloth_is_told_to_keep_its_fused_kernels(tmp_path):
    """With UNSLOTH_FORCE_FUSED_LORA set, Unsloth's decline gives nothing back: --break is refused before anything runs,
    and a run without --break, which the variable does not change on one device, is not."""
    done, report = _driver(tmp_path, "forced", args=["--break"], UNSLOTH_FORCE_FUSED_LORA="1")
    assert done.returncode == 1 and report["refused"].startswith("environment: UNSLOTH_FORCE_FUSED_LORA is set"), report
    if importlib.util.find_spec("unsloth") is None:
        done, report = _driver(tmp_path, "kept", UNSLOTH_FORCE_FUSED_LORA="1")
        assert (done.returncode, report["missing"], report["refused"]) == (2, ["unsloth"], None), report


def test_the_driver_refuses_when_the_callback_module_was_imported_before_unsloth(tmp_path):
    """The callback's module loads Transformers, PEFT and Accelerate, so a script that imports it before Unsloth gets
    Unsloth's unpatched classes: the driver refuses with 1 before it tries Unsloth."""
    for name in ("transformers", "peft", "accelerate"):
        _needs(name)
    done, report = _driver(tmp_path, "late", "tensorquill", "tensorquill.integrations.huggingface")
    assert done.returncode == 1 and report["refused"] == "order: peft, transformers imported before unsloth", report


def test_the_driver_saves_the_recipe_model_and_its_widened_twin(tmp_path):
    """The tiny Llama is the TRL recipe's, weight for weight; the widened one has head dimension 64, not a stale 8."""
    for name in ("transformers", "datasets", "peft", "tokenizers"):
        _needs(name)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    from framework_check import tiny_lm
    from transformers import AutoConfig, LlamaForCausalLM

    from _unsloth_run import _base

    for model in ("tiny", "wide"):
        _base(model, tmp_path / model)
    tiny = LlamaForCausalLM.from_pretrained(tmp_path / "tiny")
    reference = tiny_lm().state_dict()
    assert all(torch.equal(tensor, reference[name]) for name, tensor in tiny.state_dict().items())
    wide = AutoConfig.from_pretrained(tmp_path / "wide")
    assert (wide.hidden_size, wide.intermediate_size, wide.num_attention_heads, wide.head_dim) == (256, 512, 4, 64)
    assert (tmp_path / "wide" / "tokenizer.json").exists()


def test_qualification_controls_bucketing_and_packing_before_child_import(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from _unsloth_run import _fits

    buckets, workers = "UNSLOTH_BLOCK_CUDAGRAPHS_BUCKETS", "UNSLOTH_DATASET_NUM_PROC"
    monkeypatch.setenv(buckets, "4")
    monkeypatch.setenv(workers, "8")
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "auto")

    def fit(command, *, env, **kwargs):
        assert env["UNSLOTH_GC_KEEP_LAYERS"] == ("0" if "--checkpointing" in command else "auto")
        mode = command[command.index("--child") + 1]
        folder = tmp_path / ("resume" if "--restore" in command else "initial") / mode
        folder.mkdir(parents=True, exist_ok=True)
        torch.save((env[buckets], env[workers]), folder / "trace.pt")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fit)
    for batching, settings in (("packed", ("0", "1")), ("padding_free", ("0", "8")), ("unpacked", ("4", "8"))):
        for timing in (False, True):
            args = SimpleNamespace(batching=batching, timing=timing, updates=20, checkpointing=batching == "unpacked",
                                   broken=False)
            runs = _fits(tmp_path, args, restore=timing)
            assert runs == dict.fromkeys(("off", "again", "callback", "on"), settings)
    assert (os.environ[buckets], os.environ[workers]) == ("4", "8")
    assert os.environ["UNSLOTH_GC_KEEP_LAYERS"] == "auto"


def test_qualification_requires_dispatch_and_exact_group_and_rng_identity():
    off, again, on = _three()
    for run in (off, again, on):
        run.update(rng=[12, 7], waits={"cudaStreamSynchronize": 4}, breaks=0, recompiles=0)
    check_trace(off, again, on, EXPECTED)
    for change, reason in ((dict(graphs=[]), "active"), (dict(steps=[0, 1, 1, 1, 2, 2]), "groups"),
                           (dict(rng=[7, 12]), "rng"), (dict(waits={"cudaStreamSynchronize": 5}), "waits"),
                           (dict(breaks=1), "breaks"), (dict(recompiles=1), "recompiles")):
        with pytest.raises(AssertionError, match="^" + reason):
            check_trace(off, again, dict(on, **change), EXPECTED)


def _lora_sites():
    from types import SimpleNamespace

    def op(caller, role, line):
        frames = [(caller, role), (46, "_apply"), (line, "forward")]
        stack = "\n".join(f'  File "/env/unsloth/kernels/fast_lora.py", line {at}, in {fn}' for at, fn in frames)
        return SimpleNamespace(op="call_function", target="unsloth.lora_first_addmm.default", meta={"stack_trace": stack})

    nodes = [op(2188, "apply_lora_qkv", at) for at in (1904, 1907, 1910)]
    nodes += [op(2362, "apply_lora_o", 2260)]
    nodes += [op(1626, "apply_lora_mlp_swiglu", at) for at in (1120, 1131, 1164)]
    return nodes, op


def test_compiled_dispatch_requires_complete_live_blocks_and_adjacent_fused_loss():
    from types import SimpleNamespace
    from _unsloth_run import observe_lowerings

    nodes, op = _lora_sites()
    ce = "GeneratedBackwardFor_unsloth_zoo_fused_linear_ce_v2_default"
    want = dict(EXPECTED, LoRA_MLP=2)
    bound = [{"apply_qkv": "apply_lora_qkv", "apply_o": "apply_lora_o"}] * 2
    metadata = object()

    def apply(x, name, key=7, evidence=metadata):
        class Layer(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.cos()

        return type(name, (Layer,), {"_aot_id": key, "metadata": evidence}).apply(x)

    def trace(ops=nodes, key=7, evidence=metadata, delta=1, loss=ce):
        logger = SimpleNamespace(_log_fw_bw_graphs=lambda *args: 42)
        module = SimpleNamespace(graph=SimpleNamespace(nodes=ops))
        with observe_lowerings(logger) as lowered:
            assert logger._log_fw_bw_graphs(module, None, None, metadata, SimpleNamespace(aot_id=7)) == 42
            first = apply(torch.ones(1, requires_grad=True), "CompiledFunction")
            second = apply(first, "CompiledFunction", key, evidence)
            return executed(apply(second, loss), lowered, delta)

    good = trace()
    check_active([good], bound, want)
    assert good[ce] == 1 and not good["UnslothFusedLoss"]
    for wrong in (trace(key=8), trace(evidence=object()), trace(delta=0), trace(delta=2),
                  trace(loss=ce + "_other"), trace(nodes[:-1]), trace([*nodes[:-1], nodes[0]]),
                  trace([op(2180, "apply_lora_qkv", 1904), *nodes[1:]])):
        with pytest.raises(AssertionError, match="^active:"):
            check_active([good, wrong], bound, want)


def test_checkpointing_requires_completed_fused_forward_and_recomputation_for_each_microbatch():
    from types import SimpleNamespace
    from _unsloth_run import CHECKPOINT_EXPECTED, observe_checkpoint_dispatch

    class Compiled:
        __hash__ = None

        def __call__(self, fail=False):
            if fail:
                raise RuntimeError
            return 42

    nodes, _ = _lora_sites()
    compiler = SimpleNamespace(_compile_fx_inner=lambda gm, **kwargs: Compiled())
    original, call = compiler._compile_fx_inner, Compiled.__call__

    def lower(inference, ops=nodes, backward=False):
        module = SimpleNamespace(graph=SimpleNamespace(nodes=ops))
        return compiler._compile_fx_inner(module, is_inference=inference, is_backward=backward)

    bound = [{"apply_qkv": "apply_lora_qkv", "apply_o": "apply_lora_o"}] * 2
    with observe_checkpoint_dispatch(compiler, Compiled) as (forward, replay):
        first, again = lower(True), lower(False)
        missing, backward = lower(True, nodes[:-1]), lower(False, backward=True)
        assert not forward and not replay
        Compiled()()
        missing()
        backward()
        with pytest.raises(RuntimeError):
            first(fail=True)
        assert not forward and not replay
        for _ in range(2):
            again()  # Training graphs can run during the first compilation.
            assert first() == 42
        graph = dict(forward, UnslothRoutingCheckpointFunction=2, ce_calls=1,
                     GeneratedBackwardFor_unsloth_zoo_fused_linear_ce_v2_default=1)
        replay.clear()
        again()
        again()
        graph.update(replay)
        check_active([graph], bound, CHECKPOINT_EXPECTED)
        for key in ("checkpoint_forwards", "checkpoint_recomputations", "UnslothRoutingCheckpointFunction"):
            for count in (0, 1, 3):
                with pytest.raises(AssertionError, match="^active:"):
                    check_active([graph, dict(graph, **{key: count})], bound, CHECKPOINT_EXPECTED)
    assert compiler._compile_fx_inner is original and Compiled.__call__ is call


def test_native_wait_counts_separate_background_work_and_require_a_live_training_thread():
    from types import SimpleNamespace
    from _unsloth_run import native_waits

    def event(name, native):
        return SimpleNamespace(name=name, thread=1, device_resource_id=native)

    launch = event("cudaLaunchKernel", 101)
    step = event("cudaStreamSynchronize", 101)
    writer = event("cudaEventSynchronize", 202)
    assert native_waits([launch, step, step, writer, event("cudaMemcpyAsync", 101)], 101) == (
        {"cudaStreamSynchronize": 2}, {"cudaEventSynchronize": 1})
    for incomplete in ([writer], [step], [launch, event("cudaMemcpy", None)]):
        with pytest.raises(AssertionError, match="waits:"):
            native_waits(incomplete, 101)
