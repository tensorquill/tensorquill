"""Optional host facts used by descriptive training summaries."""

import copy
import math
import re

from .measurements import _label, _private_name


def _require(condition):
    if not condition:
        raise ValueError("invalid diagnostics declaration")


def _name(value):
    return (type(value) is str and 0 < len(value) <= 160 and re.fullmatch(r"[\w.-]+", value)
            and not _private_name(value))


def _coordinate(value):
    return type(value) is int and 0 <= value < 2**53


def _declaration(options):
    budget, warmup, interval = (options.get(k) for k in ("budget", "warmup", "canary"))
    _require(budget is None or _coordinate(budget) and budget > 0)
    _require(warmup is None or _coordinate(warmup))
    if interval is not None:
        _require(type(interval) in (tuple, list) and len(interval) == 2
                 and all(map(_coordinate, interval)) and interval[0] < interval[1])
    routers = options.get("routers", {})
    _require(type(routers) is dict and len(routers) <= 32)
    linked = set()
    mapping = {}
    for name, parameters in routers.items():
        _require(_name(name) and type(parameters) in (tuple, list) and 0 < len(parameters) <= 32)
        mapping[name] = list(parameters)
        for parameter in parameters:
            _require(_name(parameter) and parameter not in linked)
            linked.add(parameter)
    return budget, warmup, list(interval) if interval else None, mapping, linked


def _factor(name, item, *, stored=False):
    keys = {"adapter", "role", "factor", "scale"}
    _require(_name(name) and type(item) is dict)
    if stored:
        _require(item.keys() == keys | {"shape", "trainable"} and type(item["trainable"]) is bool)
        shape = item["shape"]
        _require(type(shape) is list and len(shape) == 2 and all(type(d) is int and 0 < d < 2**31 for d in shape))
    else:
        _require(item.keys() <= keys)
    _require(_label(item.get("adapter")) and _label(item.get("role")) and item.get("factor") in ("a", "b"))
    scale = item.get("scale")
    _require(scale is None or type(scale) in (int, float) and 0 < scale <= 1e15 and math.isfinite(scale))


def checked(raw):
    """Verify the bounded, versioned host declaration from an original training row."""
    try:
        _require(type(raw) is dict and raw.keys() == {"v", "budget", "warmup", "canary", "factors",
                                                       "routers", "omitted", "timing", "outcome"})
        _require(type(raw["v"]) is int and raw["v"] == 1 and _coordinate(raw["omitted"]))
        _require(raw["timing"] in (None, "optimizer_pre") and raw["outcome"] in (None, "skipped", "applied"))
        _declaration(raw)
        _require(type(raw["factors"]) is dict and len(raw["factors"]) <= 128)
        for name, item in raw["factors"].items():
            _factor(name, item, stored=True)
        return raw
    except (ValueError, TypeError, KeyError, OverflowError):
        return None


def prepare(model, options):
    from .readers import peft

    _require(type(options) is dict and options.keys() <= {"budget", "warmup", "canary", "factors", "routers"})
    budget, warmup, interval, mapping, linked = _declaration(options)
    parameters = dict(model.named_parameters())
    _require(linked <= parameters.keys())
    explicit = "factors" in options
    factors, bind = (options["factors"], None) if explicit else peft._factor_groups(model, parameters)
    _require(type(factors) is dict)
    chosen = {}
    for name, item in factors.items():
        if not explicit and not (_name(name) and _label(item["adapter"]) and _label(item["role"])):
            continue
        _factor(name, item)
        _require(name in parameters)
        scale = item.get("scale")
        p = parameters[name]
        _require(p.ndim == 2 and all(type(d) is int and 0 < d < 2**31 for d in p.shape))
        if len(chosen) < 128:
            chosen[name] = dict(item, scale=scale, shape=list(p.shape), trainable=p.requires_grad)
    declaration = dict(v=1, budget=budget, warmup=warmup, canary=interval,
                       factors=chosen, routers=mapping, omitted=len(factors) - len(chosen))
    return declaration, bind(chosen) if bind and chosen else None


def settled(context, boundary, row):
    stepped, before, scales = boundary
    context = copy.deepcopy(context)
    if scales is not None:
        for name, factor in context["factors"].items():
            factor["scale"] = scales.get(name)
    outcome = None
    if "step_skipped_part" not in row and "step_skipped_not_read" not in row:
        if row.get("step_skipped"):
            outcome = "skipped"
        elif stepped or row.get("step_skipped") is False:
            outcome = "applied"
    return dict(context, outcome=outcome, timing="optimizer_pre" if before and stepped else None)


def observed_application(row):
    """The optimizer boundary can confirm completion where there was no scale or skip flag."""
    if any(key in row for key in ("step_skipped", "step_skipped_by", "step_skipped_from",
                                  "step_skipped_part", "step_skipped_not_read", "scaler_applied", "capture_stopped")):
        return "unknown"
    context = checked(row.get("diagnostic_context"))
    return "applied" if context and context["outcome"] == "applied" else "unknown"
