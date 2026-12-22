"""Train a tiny offline Llama with TRL and LoRA. Run from sdk/ with the framework pins.

    python examples/trl_sft_lora.py --output-dir first
    python examples/trl_sft_lora.py --output-dir restarted --resume-from-checkpoint first/checkpoint-3

Keep the same TENSORQUILL_DIR and run ID across a restart. Use a new directory for
independent runs. The records include the path of the checkpoint loaded.
"""

import argparse

from framework_check import sft_inputs, tiny_lm
from tensorquill.integrations.huggingface import TensorQuillCallback
from trl import SFTConfig, SFTTrainer


def build_trainer(output_dir, *, capture=True, cuda_bf16=False):
    """The CLI uses CPU. cuda_bf16 is reserved for the unverified manual hardware check."""
    model = tiny_lm()
    inputs = sft_inputs([6, 2, 8, 1, 7, 0, 5, 3, 4, 9, 10, 11, 12])
    conversations = inputs["train_dataset"]
    inputs["train_dataset"] = conversations.select(range(11))
    config = SFTConfig(
        output_dir=str(output_dir), use_cpu=not cuda_bf16, bf16=cuda_bf16, activation_checkpointing=False,
        assistant_only_loss=True, loss_type="nll", max_length=32,
        num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=2,
        train_sampling_strategy="sequential", seed=17, data_seed=17, dataloader_pin_memory=False,
        optim="adamw_torch", learning_rate=0.001, lr_scheduler_type="constant", weight_decay=0.0,
        logging_steps=1, logging_nan_inf_filter=True, save_steps=3,
        eval_strategy="steps", eval_steps=3, per_device_eval_batch_size=2, prediction_loss_only=True,
        report_to=[], disable_tqdm=True,
    )
    callback = TensorQuillCallback(
        run_id="trl-sft-lora", batch_stats=True, shift_labels=True, metrics=True,
        record_folder=True, every=1,
    ) if capture else None
    trainer = SFTTrainer(
        model=model, args=config, eval_dataset=conversations.select([11, 12]),
        callbacks=[callback] if capture else [], **inputs,
    )
    return trainer, callback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--no-capture", action="store_true")
    args = parser.parse_args()
    trainer, callback = build_trainer(args.output_dir, capture=not args.no_capture)
    try:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    finally:
        if callback is not None:
            callback.close()


if __name__ == "__main__":
    main()
