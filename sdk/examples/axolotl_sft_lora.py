"""Opt in to capture for axolotl_sft_lora.yaml.

Put this directory on PYTHONPATH, set TQ_RECIPE_RUN_ID to a new ID for each
job, and run `axolotl train axolotl_sft_lora.yaml`. Reuse the ID and set
resume_from_checkpoint in the YAML to restart from a native full checkpoint.
The Trainer count supplies the restored position. Native saves need not have
a matching capture event. Remove this plugin from the YAML to omit capture.
"""

import os

from axolotl.integrations.base import BasePlugin


class TensorQuillPlugin(BasePlugin):
    def add_callbacks_pre_trainer(self, cfg, model):
        from tensorquill.integrations.huggingface import TensorQuillCallback

        return [TensorQuillCallback(
            run_id=os.environ["TQ_RECIPE_RUN_ID"], batch_stats=True, shift_labels=True,
            metrics=True, record_folder=True,
            batch_plan={"microbatches": 2, "rows": 2, "updates": 5, "tail": "flush", "scope": "rank"},
        )]
