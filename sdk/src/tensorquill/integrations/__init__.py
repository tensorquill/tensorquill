"""The integrations: opt-in entry points for training frameworks.

`lightning` (`TensorQuillCallback` for a Lightning `Trainer`), `huggingface` (`TensorQuillCallback` for a Hugging
Face `Trainer`), `accelerator` (`watch_accelerator` for an Accelerate `Accelerator`) and `olmo_core`
(`TensorQuillCallback` for an OLMo-core trainer), `torchtitan` and `unsloth` (`monitor` around an existing SFT fit). This package imports none of them, so `import
tensorquill.integrations` loads no framework and no torch.
"""
