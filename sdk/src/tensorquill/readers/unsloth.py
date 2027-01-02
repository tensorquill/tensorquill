"""Read live training markers without importing Unsloth or replaying any of its patches."""

import os
import re
import sys


def _sft_class():
    module = sys.modules.get("trl.trainer.sft_trainer")
    return vars(module).get("SFTTrainer") if module is not None else None


def _import_order():
    # Unsloth deletes its early-import list. A retained warning can still prove a conflict.
    for name in ("unsloth", "unsloth._gpu_init"):
        registry = getattr(sys.modules.get(name), "__warningregistry__", {})
        for key in registry:
            if (type(key) is tuple and len(key) >= 2 and key[1] is UserWarning and type(key[0]) is str
                    and key[0].startswith("WARNING: Unsloth should be imported before [")):
                return "conflict"
    return "unknown"


def observations(trainer):
    """Only report versions of modules already loaded. Method names show bindings, never dispatch."""
    versions = {}
    for name in ("unsloth", "unsloth_zoo", "trl", "transformers", "accelerate", "peft", "datasets", "torch"):
        version = getattr(sys.modules.get(name), "__version__", None)
        if isinstance(version, str) and re.fullmatch(r"[0-9][a-zA-Z0-9.+_-]{0,47}", version):
            versions[name] = str(version)
    base = getattr(sys.modules.get("transformers.trainer"), "Trainer", None)
    marks = (("_inner_training_loop", "_fast_inner_training_loop"), ("training_step", "_unsloth_training_step"))
    patched = all(getattr(getattr(base, key, None), "__name__", None) == expected for key, expected in marks)
    asynchronous = (os.environ.get("UNSLOTH_ASYNC_CHECKPOINT", "").strip().lower() in ("1", "true", "on", "yes")
                    or getattr(trainer, "_unsloth_async_checkpoint", False))
    return dict(versions=versions, trainer="SFTTrainer" if type(trainer) is _sft_class() else "unsupported",
                batching=_batching(trainer), patch_state="trainer_methods" if patched else "unknown", import_order=_import_order(),
                save_configured="asynchronous" if asynchronous else "synchronous", save_observed="unknown")


def _batching(trainer):
    collator = getattr(trainer, "data_collator", None)
    if getattr(collator, "_unsloth_packing_wrapped", False):
        return "packed"
    if getattr(collator, "_unsloth_padding_free_lengths_wrapped", False):
        return "padding_free"
    module = sys.modules.get("trl.trainer.sft_trainer")
    if (type(collator) is getattr(module, "DataCollatorForLanguageModeling", None)
            and not collator.padding_free and not trainer.args.packing):
        return "unpacked"
    return "unknown"


def _lengths(tensor, width):
    import torch

    if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 1 or not 0 < tensor.numel() <= width
            or tensor.dtype not in (torch.int32, torch.int64)):
        return None
    # Unsloth carries this tuple across Accelerate's move. Never inspect device values.
    values = tensor.tolist() if tensor.device.type == "cpu" else getattr(tensor, "_unsloth_lengths_tuple", None)
    if (type(values) in (tuple, list) and len(values) == tensor.numel()
            and all(type(x) is int and x > 0 for x in values) and sum(values) <= width):
        return values
    return None


def training_batch(trainer, inputs, stats):
    """Return token statistics, original example count and independent layout for a training microbatch.

    Pass SFTTrainer, its training inputs and batch_token_stats(..., defer_device=True)
    without a padding ID. Missing lengths leave flattened example counts unknown.
    """
    from ..data import explicit_token_stats

    rows, width = inputs["input_ids"].shape
    mode = _batching(trainer)
    if inputs.get("attention_mask") is not None:
        return stats, rows if mode == "unpacked" else None, None
    if stats is None or "position_ids" not in inputs:
        return stats, None, None
    layout = {"position_policy": "reset", "padding_side": "right"}
    lengths = _lengths(inputs.get("packed_seq_lengths"), width) if rows == 1 else None
    if lengths is None or mode not in ("packed", "padding_free"):
        return stats, None, layout
    multiple = getattr(trainer.data_collator, "pad_to_multiple_of", None)
    if multiple is None:
        multiple = 1
    valid = sum(lengths)
    if type(multiple) is not int or multiple <= 0 or ((valid + multiple - 1) // multiple) * multiple != width:
        return stats, None, layout
    # The train loader can append a pad document while leaving trainer.data_collator unchanged.
    loader = getattr(getattr(trainer, "callback_handler", None), "train_dataloader", None)
    collate = getattr(loader, "collate_fn", None)
    if valid == width and len(lengths) > 1 and getattr(collate, "_unsloth_bucket_collator", False):
        backend = sys.modules.get("unsloth.models._block_compile")
        bucket = getattr(backend, "graph_bucket_length", None)
        if bucket is None or bucket(width - lengths[-1]) == width:
            return stats, None, layout
    layout["lengths"] = [lengths]
    stats = explicit_token_stats(input_tokens=width, pad_tokens=width - valid,
                                 loss_tokens=stats.get("loss_tokens"), convention=stats.get("convention"),
                                 defer_device=True)
    intact = mode == "padding_free" or mode == "packed" and trainer.args.packing_strategy == "bfd"
    return stats, len(lengths) if intact else None, layout
