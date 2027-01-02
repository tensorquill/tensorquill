"""Monitor SFT around trainer.train(). Use --cpu for the offline, ordinary TRL control."""

import argparse
from pathlib import Path


def build_trainer(output_dir, base=None, *, updates=20, batching="unpacked", checkpointing=False):
    """Use the local tiny Llama from the qualification recipe, or construct its CPU control."""
    if base is not None:
        from unsloth import FastLanguageModel

    import torch
    from trl import SFTConfig, SFTTrainer
    from framework_check import sft_inputs, tiny_lm

    examples = {"unpacked": 1, "padding_free": 2, "packed": 4}[batching] * (2 * updates - 1)
    inputs = sft_inputs([i % 64 for i in range(examples + 2)])
    conversations = inputs["train_dataset"]
    inputs.update(train_dataset=conversations.select(range(examples)),
                  eval_dataset=conversations.select([examples, examples + 1]))
    if base is None:
        model = tiny_lm()
    else:
        model, inputs["processing_class"] = FastLanguageModel.from_pretrained(
            str(base), max_seq_length=32, dtype=torch.bfloat16, load_in_4bit=False, load_in_8bit=False,
            load_in_16bit=True, full_finetuning=False, fix_tokenizer=False, local_files_only=True)
        del inputs["peft_config"]
        model = FastLanguageModel.get_peft_model(
            model, r=4, lora_alpha=8, lora_dropout=0.0, bias="none", random_state=17,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing=checkpointing)
    config = SFTConfig(
        output_dir=str(output_dir), use_cpu=base is None, bf16=base is not None,
        assistant_only_loss=True, loss_type="nll", max_length=32, activation_checkpointing=checkpointing,
        packing=batching == "packed", padding_free=batching != "unpacked", eval_packing=False,
        pad_to_multiple_of=1 if batching != "unpacked" else "auto",
        num_train_epochs=1, per_device_train_batch_size=2 if batching == "padding_free" else 1,
        gradient_accumulation_steps=2, train_sampling_strategy="sequential", seed=17, data_seed=17,
        dataloader_pin_memory=False, optim="adamw_torch", learning_rate=0.001, lr_scheduler_type="constant",
        weight_decay=0.0, logging_steps=1, logging_nan_inf_filter=True, save_steps=updates // 2,
        eval_strategy="steps", eval_steps=updates // 2 - 1, per_device_eval_batch_size=2, prediction_loss_only=True,
        report_to=[], disable_tqdm=True)
    return SFTTrainer(model=model, args=config, **inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--base", type=Path, help="Local tiny Llama directory from the GPU recipe")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args()
    trainer = build_trainer(args.output_dir, args.base)
    from tensorquill.integrations.unsloth import monitor

    with monitor(trainer, run_id="unsloth-sft-lora") as status:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    print(status)


if __name__ == "__main__":
    main()
