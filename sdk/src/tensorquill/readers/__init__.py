"""The readers that belong to one library, a module for each, passed at `init` to read that library's specifics.

`olmo_core` holds OLMo-core's (`SkipStepAdamWReader`, `OlmoCoreAttentionReader`). This package imports none of its
modules, since a reader's base class comes from a module that imports torch: `import tensorquill.readers` loads no
library and no torch. A reader module imports no library either; it finds what it reads in `sys.modules`.
"""

import re


_CLIP_SOURCES = ("accelerate",)


# Credential formats are recognized by their text alone, regardless of the active tracker.
# `hf_` or `sk-` and 17 or more letters, digits, `_` and `-` is read as a key. A name of that shape (a module or
# a run named so) is replaced too: a key chosen by hand or issued with a separator cannot be told from a name.
# Each shape is a named group, so that a refused run ID can be told which shape it has (`manifest._CLEANER_RULES`
# holds the words of each); the shapes are tried in this order, as one pattern.
_CREDENTIAL_SHAPES = (
    ("github", r"(?<![a-zA-Z0-9])(?:gh[pousr]_|github_pat_)"),
    ("hugging_face", r"(?<![a-zA-Z0-9])hf_[a-zA-Z0-9_-]{17,}"),
    ("sk", r"(?<![a-zA-Z0-9])sk-[a-zA-Z0-9_-]{17,}"),
    ("aws", r"(?<![a-zA-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}"),
    ("google", r"(?<![a-zA-Z0-9])AIza[\w-]{35}"),
    ("slack", r"(?<![a-zA-Z0-9])xox[baprs]-"),
    ("gitlab", r"(?<![a-zA-Z0-9])glpat-"),
    ("wandb", r"(?<![a-zA-Z0-9])wandb_[a-zA-Z0-9_-]{20,}"),
    ("private_key", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ("jwt", r"(?<![\w-])eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}"),
    ("authorization", r"(?i:\b(?:Bearer|Basic)\s+\S+)"),
)
_CREDENTIAL_TOKEN = re.compile("|".join(f"(?P<{name}>{shape})" for name, shape in _CREDENTIAL_SHAPES))
# The same shapes as one search, quicker than the named groups' own look-behinds: it finds where the first credential
# begins, and `_CREDENTIAL_TOKEN.match` there names it (`manifest._credential_rule`). Right while every shape with
# that look-behind comes before the others, as above.
_NOT_AFTER = r"(?<![a-zA-Z0-9])"
_CREDENTIAL_SEARCH = re.compile(
    _NOT_AFTER + "(?:" + "|".join(s[len(_NOT_AFTER):] for _, s in _CREDENTIAL_SHAPES if s.startswith(_NOT_AFTER))
    + ")|" + "|".join(s for _, s in _CREDENTIAL_SHAPES if not s.startswith(_NOT_AFTER)))


def _reader_error(error: Exception) -> str:
    """Keep plain exception arguments. Formatting other objects can fetch tensor values. The text passes the shared
    cleaner (`manifest.sanitize_text`) before it is cut, so a private path or a credential in it reaches no output."""
    from ..manifest import sanitize_text

    kind = type(error).__name__
    try:
        args = BaseException.args.__get__(error)
        if args and all(type(arg) in (str, int, float, bool, type(None)) for arg in args):
            return sanitize_text(f"{kind}: {BaseException.__str__(error)}")[:200]
    except Exception:
        pass
    return kind


def _reason_text(why: str) -> str:
    return " ".join(why.split())[:200].encode("utf-8", "replace").decode() or "no reason given"


class _RestoreFailed(RuntimeError):
    """The switch failed and its immediate rollback failed too."""


class _Refused(ValueError, RuntimeError):
    """A refusal a shipped reader raises, in TensorQuill's own fixed words. A ValueError and a RuntimeError both, so
    what caught the type a reader raised before still catches it. `said` is the text a record keeps, the type the
    reader raised before and the sentence (`ValueError: unsupported dropout_p`), set when the error is made."""

    def __init__(self, kind: type[Exception], sentence: str) -> None:
        super().__init__(sentence)
        self.said = f"{kind.__name__}: {sentence}"


def _refusal_or_type(error: BaseException) -> str:
    """What a hook or the step's path keeps of `error`: a shipped reader's own refusal (of the class `_Refused`
    exactly, so no subclass and no class of a script's that shares its name) by its stored sentence, read as an
    attribute; any other error by its type's name alone. No code of the error is called."""
    return error.said if type(error) is _Refused else type(error).__name__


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
    """Accept host scalars only. Never invoke a sample or container's formatter."""
    if issubclass(type(value), str):
        return str.strip(value) or None
    if type(value) is int or type(value) is float or type(value) is bool:
        return str(value)
    return None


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


def _tensor_defaults():
    from .torchao import TORCHAO_TENSORS
    from .transformer_engine import TE_TENSORS

    return TORCHAO_TENSORS, TE_TENSORS


def _attention_defaults():
    from .flex_attention import FlexAttentionReader
    from .huggingface import HuggingFaceAttentionReader
    from .transformer_engine_attention import TransformerEngineAttentionReader

    return (HuggingFaceAttentionReader(), FlexAttentionReader(), TransformerEngineAttentionReader())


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


def _prepared_linear_type():
    from . import torchao

    return torchao._prepared_linear_type()


def _prepared_linear_hook(hook):
    from . import torchao

    return torchao._prepared_linear_hook(hook)
