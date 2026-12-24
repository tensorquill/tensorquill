"""The readers that belong to one library, a module for each, passed at `init` to read that library's specifics.

`olmo_core` holds OLMo-core's (`SkipStepAdamWReader`, `OlmoCoreAttentionReader`). This package imports none of its
modules, since a reader's base class comes from a module that imports torch: `import tensorquill.readers` loads no
library and no torch. A reader module imports no library either; it finds what it reads in `sys.modules`.
"""

import re


# Credential formats are recognized by their text alone, regardless of the active tracker.
_CREDENTIAL_TOKEN = re.compile(
    r"(?<![a-zA-Z0-9])(?:gh[pousr]_|github_pat_|(?:hf_|sk-)[a-zA-Z0-9_-]{17,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[\w-]{35}"
    r"|xox[baprs]-|glpat-|wandb_[a-zA-Z0-9_-]{20,})|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|(?<![\w-])eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}|(?i:\b(?:Bearer|Basic)\s+\S+)"
)


def _reader_error(error: Exception) -> str:
    """Keep plain exception arguments. Formatting other objects can fetch tensor values."""
    kind = type(error).__name__
    try:
        args = BaseException.args.__get__(error)
        if args and all(type(arg) in (str, int, float, bool, type(None)) for arg in args):
            return f"{kind}: {BaseException.__str__(error)}"[:200]
    except Exception:
        pass
    return kind


def _reason_text(why: str) -> str:
    return " ".join(why.split())[:200].encode("utf-8", "replace").decode() or "no reason given"


def _attention_error(error: Exception) -> str:
    """Keep the established one-line formatting without formatting device values."""
    kind = type(error).__name__
    try:
        args = BaseException.args.__get__(error)
        formatter = BaseException.__str__
        if isinstance(error, KeyError):
            formatter = KeyError.__str__
        elif isinstance(error, OSError):
            args += tuple(attr.__get__(error) for attr in (
                OSError.errno, OSError.strerror, OSError.filename, OSError.filename2))
            formatter = OSError.__str__
        if any(type(a) not in (str, int, float, bool, bytes, type(None)) for a in args):
            return kind
        text = " ".join(f"{kind}: {formatter(error)}".split())
        return text if len(text) <= 200 else text[:199] + "…"
    except Exception:
        return kind


class _RestoreFailed(RuntimeError):
    """The switch failed and its immediate rollback failed too."""


def _gradient_defaults():
    from .megatron import MegatronGradientReader

    return (MegatronGradientReader,)


def _gradient_policy(reader):
    from .megatron import MegatronGradientReader

    if reader is MegatronGradientReader:
        return True, reader._notice, reader._zero
    return False, None, None


def _gradient_sharding(modules, trainable, holds_shard):
    from .megatron import _shard_observation, _SHARD_NOTE, _NO_SHARD_MARK

    return _shard_observation(modules, trainable, holds_shard), _SHARD_NOTE, _NO_SHARD_MARK


def _dataset_attr(obj, key):
    """Distinguish a missing field from a declared property that failed while reading it."""
    from inspect import getattr_static

    try:
        return getattr(obj, key)
    except AttributeError:
        if getattr_static(obj, key, None) is not None:
            raise
        return None


def _dataset_text(value):
    """Format host metadata, including library version and split objects."""
    import sys
    from collections.abc import Iterable

    torch = sys.modules.get("torch")
    if value is None or (torch is not None and isinstance(value, torch.Tensor)):
        return None
    if callable(value) or (not isinstance(value, (str, bytes)) and isinstance(value, Iterable)):
        return None
    scalars = (str, int, float, bool, bytes, type(None))
    if type(value) not in scalars:
        # Version and split objects have flat host fields. Formatting a record with
        # nested values could invoke a tensor's repr, even for a CPU-only loader.
        fields = getattr(value, "__dict__", None)
        if (type(fields) is not dict or len(fields) > 128
                or any(type(k) is not str or type(v) not in scalars for k, v in fields.items())):
            return None
    return str(value).strip()[:128] or None


def _revision(dataset, *attributes):
    for attr in attributes:
        value = _dataset_attr(dataset, attr)
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            text = _dataset_text(value)
            if text:
                return text
    return None


def _dataset_name(dataset, attr="name"):
    value = _dataset_attr(dataset, attr)
    return _dataset_text(value) if isinstance(value, str) else None


def _dataset_defaults():
    from .huggingface import HuggingFaceDatasetReader

    return (HuggingFaceDatasetReader,)


def _reads_plain_fields(reader):
    from .huggingface import HuggingFaceDatasetReader

    return reader is HuggingFaceDatasetReader


def _attention_defaults():
    from .huggingface import HuggingFaceAttentionReader

    return (HuggingFaceAttentionReader(),)


def _checkpoint_defaults():
    from .accelerate import AccelerateCheckpointReader
    from .huggingface import HuggingFaceCheckpointReader
    from .lightning import LightningCheckpointReader
    from .peft import PeftCheckpointReader
    from .torchdata import TorchDataCheckpointReader

    return (HuggingFaceCheckpointReader, AccelerateCheckpointReader, LightningCheckpointReader,
            PeftCheckpointReader, TorchDataCheckpointReader)


def _is_checkpoint_counter(key):
    """Counter fields inside a component never name a separate component."""
    from .torchdata import TorchDataCheckpointReader

    return type(key) is str and key in TorchDataCheckpointReader._iterator_fields


def _valid_layout(facts):
    return type(facts) is dict and all(
        type(key) is str and (
            (key in ("rng_optional", "data_optional") and type(value) is bool) or
            (key == "steps_completed" and type(value) is int and 0 <= value < 2**63)
        ) for key, value in facts.items()
    )


def _adapter_intent(check, module, path, params, value):
    from .peft import _embedding_row, _linear_target

    read = _linear_target if check == "lora_target" else _embedding_row
    return read(module, path, params, value)
