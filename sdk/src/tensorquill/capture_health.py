"""Compact host facts for the numerical summaries, without new tensor transfers."""

from . import capture_context as _context

# One still means seen, without an identified peak dtype.
DTYPES = {2: "float16", 3: "bfloat16", 4: "float32"}


def declaration(options):
    _context._require(type(options) is dict and options.keys() <= {"output_weights", "loss_window"})
    outputs, size = options.get("output_weights", []), options.get("loss_window", 3)
    _context._require(type(size) is int and 3 <= size <= 128)
    _context._require(type(outputs) in (list, tuple) and len(outputs) <= 32
                      and all(map(_context._name, outputs)) and len(set(outputs)) == len(outputs))
    return {"v": 1, "loss_window": size, "output_weights": list(outputs)}


def prepare(model, options):
    chosen = declaration(options)
    _context._require(set(chosen["output_weights"]) <= dict(model.named_parameters()).keys())
    return chosen


def trainability(params, frozen):
    """Freeze host metadata at the same check as the existing comparison flags."""
    try:
        return tuple(p.requires_grad for p in params), len(frozen)
    except Exception as error:
        from .capture_stats import _from_signal_handler

        if _from_signal_handler(error):
            raise
        return None


def full_clip(session, parameters):
    """An eager L2 call covered every tracked parameter once and included a real gradient."""
    from .capture_stats import _PLAIN_TYPES, _from_signal_handler

    try:
        if type(parameters) not in (tuple, list):
            parameters = (parameters,)
        remaining = session._param_ids.copy()
        present = False
        for p in parameters:
            if type(p) not in _PLAIN_TYPES or not p.is_leaf:
                return False
            if id(p) in remaining:
                remaining.remove(id(p))
                present |= p.grad is not None
            elif id(p) not in session._frozen_ids or p.requires_grad or p.grad is not None:
                return False
        return present and not remaining and all(
            (p := ref()) is not None and type(p) in _PLAIN_TYPES and not p.requires_grad and p.grad is None
            for _, ref in session._frozen)
    except Exception as error:
        if _from_signal_handler(error):
            raise
        return False


def settled(options, layers, seen, check, rows, gradients):
    dtypes = {}
    for name, flag in zip(layers, seen):
        if flag in DTYPES and _context._name(name):
            dtypes[name] = DTYPES[flag]
            if len(dtypes) == 128:
                break
    counts = None
    if check and rows:
        flags, frozen = check
        if len(flags) == len(rows):
            comparable = unchanged = unreadable = 0
            for trainable, row in zip(flags, rows):
                if not trainable:
                    frozen += 1
                elif row[3] < 0:
                    unreadable += 1
                else:
                    comparable += 1
                    unchanged += row[3] > 0
            counts = dict(unchanged=unchanged, comparable=comparable, excluded=frozen, unreadable=unreadable)
    pre, post = gradients
    return dict(options, output_weights=options["output_weights"].copy(), dtypes=dtypes, weights=counts,
                pre_complete=pre, post_complete=post)
