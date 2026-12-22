"""Observe one fit of the published recipe in a fresh interpreter."""

import json
from pathlib import Path
import sys

import torch
from peft import PeftModel
from transformers import TrainerCallback

import tensorquill as tq

SDK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK / "examples"))
from trl_sft_lora import build_trainer


def run(mode, case):
    assert Path(tq.__file__).resolve() == SDK / "src/tensorquill/__init__.py"
    trainer, callback = build_trainer(case, capture=mode == "on")
    assert isinstance(trainer.model, PeftModel)
    assert trainer.args.device.type == "cpu" and trainer.args.world_size == 1
    if case == "broken-sink":
        def fail_write(self, records):
            raise OSError("write refused")
        tq.JsonlSink.write = fail_write
    elif case not in ("first", "restarted"):
        trainer.train_dataset = trainer.train_dataset.select(range(10))
    filtering = trainer.args.logging_nan_inf_filter
    faults = {"nan": (3, float("nan")), "positive-inf": (6, float("inf")), "negative-inf": (7, -float("inf"))}
    plants = {index: value for name, (index, value) in faults.items() if case in (name, "combined")}
    weights, gradients, steps, batches = [], [], [], []
    params = dict(trainer.model.named_parameters())
    trainable = [k for k, p in params.items() if p.requires_grad]

    class Observer(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            steps.append(state.global_step)
            weights.append({k: p.detach().clone() for k, p in params.items()})

        on_step_end = on_train_begin

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            gradients.append({k: p.grad.detach().clone() for k, p in params.items() if p.grad is not None})

    def fused_output(model, inputs, output):
        if model.training:
            batches[-1].update(log_probs=output.log_probs.detach(), targets=output.label_mask.detach())

    compute_loss = trainer.compute_loss

    def observe(model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training:
            batch = dict(step=trainer.state.global_step, ids=inputs["input_ids"].detach(),
                         labels=inputs["labels"].detach(), mask=inputs["attention_mask"].detach(),
                         count=num_items_in_batch, backward=[])
            batches.append(batch)
        loss = compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        if model.training:
            if len(batches) in plants:
                loss = loss + loss.new_tensor(plants[len(batches)])
            batch["loss"] = loss.detach()
            loss.register_hook(batch["backward"].append)
        elif case == "eval-nan":
            loss = loss + loss.new_tensor(float("nan"))
        return loss

    trainer.add_callback(Observer())
    trainer.compute_loss = observe
    trainer.model.register_forward_hook(fused_output)
    resume = str(Path("first/checkpoint-3").resolve()) if case == "restarted" else None
    try:
        trainer.train(resume_from_checkpoint=resume)
    finally:
        if callback is not None:
            callback.close()
    history = trainer.state.log_history
    torch.save(dict(steps=steps, weights=weights, gradients=gradients, trainable=trainable, batches=batches,
                    filtering=filtering,
                    history=dict(loss=[r["loss"] for r in history if "loss" in r],
                                 eval=[r["eval_loss"] for r in history if "eval_loss" in r])),
               f"{case}.pt")


if __name__ == "__main__":
    run(*sys.argv[1:])
