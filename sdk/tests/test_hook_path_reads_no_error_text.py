"""No handler on the hook and optimizer-step path reads a caught error's text: the error a hook or a step's reading
caught is said by its type's name (or by TensorQuill's own refusal, `probe._refusal_or_type`), never by its message,
which can hold a path or a value of the job. The other tests of that path hold each place by running it; this one
reads the source with `ast`, so a new handler there that reads the message fails it before any row reaches it.

The functions walked, each whole with the functions it defines inside it (`WALKED`):

- forward hooks: `capture_routers._router_hook`, `capture_stats._stats_hook`, and in `probe.py` `_note_block`,
  `install_head_hook` and `_note_attention`;
- the optimizer's step and the step's end: the classes `_StepAccount` and `NotAStep` of `capture_step.py`, in
  `capture_updates.py` `UpdateTracker.before_step`, `UpdateTracker.read_step` and `UpdateTracker._read_by_reader`, in
  `capture.py` `Session._read_grads`, `Session._probe`, `Session._observed_device_name` and
  `Session._observe_replicas`, `capture_stats._foreach_norm`, `capture_gradients._Reader.read`,
  `readers/megatron.MegatronGradientReader.read`, `capture_frozen.FrozenWatch.step_end`, in `distributed.py`
  `_fingerprint_table`, `_observation_table` and `_gather_problem`, `manifest.observation_settings`, and in `probe.py`
  `_note_buffers`, `input_signature`, `_units_held_gathered`, `_reshard`, `run_probe` and `_readers_switched`.

In those, every use of the name an `except ... as` binds must be the first argument of `type`, `isinstance`,
`_refusal_or_type` or `_from_signal_handler` (which reads the traceback alone). Two kinds of use stand on this tree
and are taken apart, not held here: the error handed to `_stop` or to `_short` inside the arguments of a `_warn` or
`_stop` call (the text of TensorQuill's own warning, held by that warning's tests), and the uses listed in `KNOWN`.
"""

from __future__ import annotations

import ast
from pathlib import Path

import tensorquill

PACKAGE = Path(tensorquill.__file__).parent

WALKED: dict[str, tuple[str, ...]] = {
    "capture_routers.py": ("_router_hook",),
    "capture_stats.py": ("_stats_hook", "_foreach_norm"),
    "capture_step.py": ("_StepAccount", "NotAStep"),
    "capture_updates.py": ("UpdateTracker.before_step", "UpdateTracker.read_step", "UpdateTracker._read_by_reader"),
    "capture.py": ("Session._read_grads", "Session._probe", "Session._observed_device_name",
                   "Session._observe_replicas"),
    "capture_gradients.py": ("_Reader.read",),
    "readers/megatron.py": ("MegatronGradientReader.read",),
    "capture_frozen.py": ("FrozenWatch.step_end",),
    "distributed.py": ("_fingerprint_table", "_observation_table", "_gather_problem"),
    "manifest.py": ("observation_settings",),
    "probe.py": ("_note_block", "install_head_hook", "_note_attention", "_note_buffers", "input_signature",
                 "_units_held_gathered", "_reshard", "run_probe", "_readers_switched"),
}

TYPE_ONLY = {"type", "isinstance", "_refusal_or_type", "_from_signal_handler"}
WARNINGS = {"_warn", "_stop"}

# (file, walked function, the use's source): reads that stand on this tree, each for its own reason.
KNOWN = {
    # TensorQuill's own `_RestoreFailed` is said by its text, which TensorQuill wrote (a private class).
    ("probe.py", "_readers_switched", "str(error)"),
    # The errors of a step taken back are gathered and the first is said by the warning after the loop.
    ("capture_step.py", "_StepAccount", "failed.append(error)"),
}


def _called(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
    return None


def _definitions(tree: ast.Module) -> dict[str, ast.AST]:
    found: dict[str, ast.AST] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                found.setdefault(name, child)
                visit(child, f"{name}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    return found


def _reads(source: str, walked: ast.AST) -> list[str]:
    """The source of each use of a caught error's name, in `walked`, that is not one of the allowed forms."""
    parents = {child: node for node in ast.walk(walked) for child in ast.iter_child_nodes(node)}
    out = []
    for handler in ast.walk(walked):
        if not isinstance(handler, ast.ExceptHandler) or handler.name is None:
            continue
        for statement in handler.body:
            for node in ast.walk(statement):
                if not (isinstance(node, ast.Name) and node.id == handler.name and isinstance(node.ctx, ast.Load)):
                    continue
                parent = parents[node]
                if _called(parent) in TYPE_ONLY and parent.args and parent.args[0] is node:
                    continue
                if _called(parent) == "_stop" and parent.args and parent.args[0] is node:
                    continue
                if _called(parent) == "_short" and _inside_warning(parent, parents):
                    continue
                out.append(ast.get_source_segment(source, parent) or ast.dump(parent))
    return out


def _inside_warning(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    while node in parents:
        node = parents[node]
        if _called(node) in WARNINGS:
            return True
        if isinstance(node, ast.stmt):
            return False
    return False


def test_every_walked_function_is_found_in_the_source():
    missing = []
    for file, names in WALKED.items():
        defined = _definitions(ast.parse((PACKAGE / file).read_text(encoding="utf-8")))
        missing += [f"{file}:{name}" for name in names if name not in defined]
    assert missing == []


def test_no_handler_on_the_hook_and_step_path_reads_a_caught_errors_text():
    found = set()
    for file, names in WALKED.items():
        source = (PACKAGE / file).read_text(encoding="utf-8")
        defined = _definitions(ast.parse(source))
        for name in names:
            found |= {(file, name, use) for use in _reads(source, defined[name])}
    assert found - KNOWN == set()
