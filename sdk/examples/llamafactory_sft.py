"""Use a LLaMA-Factory SFT YAML with one process and the standard Hugging Face Trainer.

    TQ_RECIPE_RUN_ID=my-run TENSORQUILL_DIR=records python llamafactory_sft.py sft.yaml

LLaMA-Factory reads the YAML and ordinary key=value overrides. Reuse the run ID with
resume_from_checkpoint=/path/to/checkpoint-4 to continue. Set TENSORQUILL_DISABLED=1
to turn capture off. This example excludes alternate engines, distributed launch,
compilation, FlashAttention and custom objectives. Token counts alone cannot show
whether packed examples attended to one another.
"""

import os


def main():
    from llamafactory.train.tuner import run_exp

    from tensorquill import brief_error, warn_safely
    from tensorquill.integrations.huggingface import TensorQuillCallback

    callback = TensorQuillCallback(run_id=os.environ["TQ_RECIPE_RUN_ID"], batch_stats=True,
                                   shift_labels=True, metrics=True)
    try:
        run_exp(callbacks=[callback])
    finally:
        try:
            callback.close()
        except Exception as error:
            warn_safely(f"TensorQuill could not close capture ({brief_error(error)})")


if __name__ == "__main__":
    main()
