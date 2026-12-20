"""The readers that belong to one library, a module for each, passed at `init` to read that library's specifics.

`olmo_core` holds OLMo-core's (`SkipStepAdamWReader`, `OlmoCoreAttentionReader`). This package imports none of its
modules, since a reader's base class comes from a module that imports torch: `import tensorquill.readers` loads no
library and no torch. A reader module imports no library either; it finds what it reads in `sys.modules`.
"""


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


class _RestoreFailed(RuntimeError):
    """The switch failed and its immediate rollback failed too."""


def _attention_defaults():
    from .huggingface import HuggingFaceAttentionReader

    return (HuggingFaceAttentionReader(),)


def _checkpoint_defaults():
    from .accelerate import AccelerateCheckpointReader
    from .huggingface import HuggingFaceCheckpointReader
    from .lightning import LightningCheckpointReader
    from .peft import PeftCheckpointReader

    return HuggingFaceCheckpointReader, AccelerateCheckpointReader, LightningCheckpointReader, PeftCheckpointReader


def _valid_layout(facts):
    return type(facts) is dict and all(
        type(key) is str and (
            (key in ("rng_optional", "data_optional") and type(value) is bool) or
            (key == "steps_completed" and type(value) is int and 0 <= value < 2**63)
        ) for key, value in facts.items()
    )
