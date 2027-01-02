"""TensorQuill capture SDK.

    import tensorquill
    session = tensorquill.init(model)   # after model.to(device), before the first compiled call
    model = torch.compile(model)
    ...train as usual...
    session.close()

The readers (`build_evidence` and the other detectors, `compare_runs`, `list_runs`, the sinks) are imported
with the package and need no PyTorch. The names that capture inside a training job (`init`, `Session`, `Router`,
`batch_hash`, `checkpoint_manifest`, `load_manifest`, `parameter_fingerprints`, `replica_spread`, `spread_from_fingerprints`,
`sampler_info`, `tap_sampler`, and the pre-flight report `scan`, which lives in `preflight.py`) are
imported on first use (PEP 562), which imports torch then; `warn_safely` and `brief_error` are bound the same way from
`tracker.py` and need no torch; so are the submodules that importing them used to bind
(`tensorquill.capture` and the others in `_SUBMODULES`); a type checker or an editor sees them through the
imports under `TYPE_CHECKING`, which never run. Without torch, asking for one of those names raises one
ImportError that names `pip install 'tensorquill[torch]'`. Measured on Dec 10, 2026 on an Apple M1 Pro (Python 3.12,
torch 2.15.0), three runs each, the cumulative time `python -X importtime` gives the package: 1.23 to 1.68 s when it
imported torch, 0.050 to 0.053 s since.
"""

import importlib as _importlib
import sys as _sys
from typing import TYPE_CHECKING as _TYPE_CHECKING

from .disabled import DisabledSession
from .evidence_experts import ExpertParameter, expert_parameters
from .evidence_passes import Passes, pass_diagnostics
from .data_checks import detect_duplicate_batches
from .evidence import (
    DEAD_COLOR,
    IDLE_COLOR,
    STARVED_COLOR,
    MISSING_COLOR,
    build_evidence,
    detect_activation_anomalies,
    detect_grad_spikes,
    detect_update_spikes,
    scalar_context,
    detect_replica_drift,
    detect_stalled_weights,
    weight_norm_trends,
    head_logit_trends,
    detect_starved_experts,
    effective_overload_threshold,
    expert_load_table,
    first_incident,
    incident_summary,
    load_records,
    routing_colors,
)
from .compare import compare_runs
from .evidence_records import resume_position, training_loss
from .evidence_system import detect_memory_imbalance, latest_memory
from .resume_config import training_config
from .runs import list_runs
from .sink import JsonlSink, MemorySink, Sink
from .tracker import RunInfo, resolve_run

if _TYPE_CHECKING:
    from .capture_options import RestoredProgress
    from .capture import Router, Session, init
    from .capture_tensors import TensorReader
    from .data import batch_hash, checkpoint_manifest, load_manifest, sampler_info, tap_sampler
    from .distributed import parameter_fingerprints, replica_spread, spread_from_fingerprints
    from .preflight import scan
    from ._compiled_comparison import compare_compiled
    from ._update_rounding import UpdateRounding
    from .tracker import brief_error, warn_safely

__all__ = [
    "DEAD_COLOR",
    "DisabledSession",
    "ExpertParameter",
    "expert_parameters",
    "IDLE_COLOR",
    "STARVED_COLOR",
    "JsonlSink",
    "MISSING_COLOR",
    "MemorySink",
    "Passes",
    "pass_diagnostics",
    "RestoredProgress",
    "Router",
    "RunInfo",
    "Session",
    "TensorReader",
    "Sink",
    "batch_hash",
    "brief_error",
    "build_evidence",
    "checkpoint_manifest",
    "compare_runs",
    "detect_duplicate_batches",
    "detect_activation_anomalies",
    "detect_grad_spikes",
    "detect_update_spikes",
    "detect_memory_imbalance",
    "scalar_context",
    "detect_replica_drift",
    "detect_stalled_weights",
    "weight_norm_trends",
    "head_logit_trends",
    "detect_starved_experts",
    "effective_overload_threshold",
    "expert_load_table",
    "first_incident",
    "incident_summary",
    "init",
    "latest_memory",
    "list_runs",
    "load_manifest",
    "load_records",
    "parameter_fingerprints",
    "replica_spread",
    "resolve_run",
    "resume_position",
    "routing_colors",
    "sampler_info",
    "scan",
    "compare_compiled",
    "UpdateRounding",
    "spread_from_fingerprints",
    "tap_sampler",
    "training_config",
    "training_loss",
    "warn_safely",
]
__version__ = "0.1.0"

TORCH_EXTRA = "pip install 'tensorquill[torch]'"

_LAZY = {
    "RestoredProgress": ".capture_options",
    "Router": ".capture",
    "Session": ".capture",
    "TensorReader": ".capture_tensors",
    "init": ".capture",
    "batch_hash": ".data",
    "checkpoint_manifest": ".data",
    "load_manifest": ".data",
    "sampler_info": ".data",
    "tap_sampler": ".data",
    "parameter_fingerprints": ".distributed",
    "replica_spread": ".distributed",
    "spread_from_fingerprints": ".distributed",
    "scan": ".preflight",
    "compare_compiled": "._compiled_comparison",
    "UpdateRounding": "._update_rounding",
    "brief_error": ".tracker",
    "warn_safely": ".tracker",
}

_SUBMODULES = frozenset({
    "beatfile", "capture", "capture_files", "capture_options", "capture_routers", "capture_stats",
    "capture_step", "capture_transfer", "data", "datawait", "distributed", "environment", "probe",
    "router_registry", "system",
})


def _import(module: str, name: str):
    """Import `module` of this package for `name`. A torch that is not installed becomes one ImportError naming the
    extra to install; any other failure, a torch that is installed and fails to load among them, is raised as it is."""
    try:
        return _importlib.import_module(module, __name__)
    except ImportError as error:
        missing = error.name or ""
        if missing != "torch" and not missing.startswith("torch."):
            raise
        raise ImportError(f"tensorquill.{name} needs PyTorch, which is not installed: {TORCH_EXTRA}",
                          name="torch") from None


def __getattr__(name: str):
    """The names of `_LAZY` and the submodules in `_SUBMODULES`, imported on first use and kept."""
    if name in _LAZY:
        value = getattr(_import(_LAZY[name], name), name)
    elif name in _SUBMODULES:
        value = _import("." + name, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def _bind_where_torch_is_loaded() -> None:
    """Binds the torch-backed names at `import tensorquill` in a process that has already imported torch, which is
    the order of a training script (`import torch`, then `import tensorquill`). The capture modules, and the parts of
    torch they load (`torch._dynamo`, through `torch.compiler.allow_in_graph`), are then imported where they were
    before the names became lazy, and not inside `tensorquill.init`: torch's compiler settings read the working folder
    when imported (`os.getcwd()` in `torch/_dynamo/config.py` at v2.6.0, and `os.path.realpath("")` in
    `torch/_inductor/config.py` at v2.15.0), so with the folder deleted or unreadable by then, that import raised
    FileNotFoundError or PermissionError out of `init` into training (three CI jobs, Dec 10, 2026). A process without
    torch loaded (a reader, the command line, the MCP server) imports none of it here. A failure here is not raised:
    the names stay unbound and the first use raises it.

    Not covered: `import tensorquill` before torch, then the working folder deleted, then `init`. torch's own import
    fails there, as `torch.compile` would."""
    if _sys.modules.get("torch") is None:
        return
    try:
        for name in _LAZY:
            __getattr__(name)
    except Exception:
        return


def __dir__():
    return sorted(set(globals()) | set(_LAZY) | _SUBMODULES)


_bind_where_torch_is_loaded()
