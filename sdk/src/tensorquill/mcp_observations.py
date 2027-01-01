"""Authorize captured observations and give withheld labels process-local identities."""

from __future__ import annotations

import hashlib
import math
import secrets

from . import data_checks, evidence_common, manifest, measurements


_KEY = secrets.token_bytes(32)
_NUMERIC = {"scalars", "grad_norms", "weight_norms", "update_rms", "moe_top_k", "moe_unassigned"}
_VECTORS = {("replica_spread",), ("moe",), ("moe_left_out",), ("moe_counts",), ("probe", "maps")}
_SUMMARIES = {("layers",), ("moe_stats",), ("token_entropy",), ("probe", "attention"),
              ("probe", "histograms"), ("replica", "params")}
_REFUSALS = {("layers_not_read",), ("weights_not_read",), ("grads_not_read",), ("update_not_read",),
             ("moe_refused",), ("token_entropy_refused",), ("replica", "unread"), ("frozen_weights", "refused"),
             ("probe", "attention_restore_failed"), ("probe", "attention_reader_failed"), ("probe", "attention_not_read")}
_LABELS = {("names",), ("training_loss", "name"), ("probe", "head", "module"),
           ("weights_unchanged",), ("weights_unchanged_16bit",)}
_PACKED_CHECKS = {*data_checks._PACKED_KINDS, "last_token"}


def label(name, *, capture=False):
    if private_name(name) or capture and name.startswith("~"):
        return opaque(name, capture=capture)
    return name


def private_name(name):
    """Use the same secret-key and measurement-boundary rules for every label."""
    return (manifest._secret_key(name) or bool(measurements._PRIVATE.search(name.replace(".", "_")))
            or manifest.sanitize_text(name) != name)


def opaque(name, *, capture=False):
    """The helper prefix is deliberately outside the stored reader's label alphabet."""
    digest = hashlib.blake2b(name.encode("utf-8", "surrogatepass"), key=_KEY, digest_size=16).hexdigest()
    return ("~" if capture else "hidden_") + digest


def _numeric(value):
    if type(value) in (int, float) or value in ("nan", "inf", "-inf"):
        return value
    if isinstance(value, list):
        return [_numeric(item) for item in value]
    return None


def _summary(item, name, capture):
    if name == "map_scope" and item == "packed":
        return item
    if type(item) is bool or name == "scoring" and item in ("sigmoid", "softmax"):
        return item
    if isinstance(item, str):
        if name == "dtype" and not private_name(item):
            return item
        if item not in ("nan", "inf", "-inf"):
            return opaque(item, capture=True) if capture else None
    return _numeric(item)


def scalar_reading(reading):
    if not isinstance(reading, dict):
        return None
    return {field: _numeric(value) for field, value in reading.items()
            if field in ("value", "median_before") and not isinstance(value, list)}


def scalar_context(context):
    """The incident reader attaches an observation and its earlier median to a scalar."""
    if not isinstance(context, dict):
        return context
    return {label(key): scalar_reading(reading) for key, reading in context.items()}


def observations(value, field=None, *, capture=False):
    """Authorize a projection of selected row fields before report or capture transport.

    The caller selects the top-level schema. Entity map keys are measurement
    labels, including those named after fixed fields. Only those slots can
    retain a sample under a private name. Unknown private metadata is withheld.
    """
    def visit(item, path):
        if isinstance(item, (list, tuple)):
            return [visit(v, path if path in _LABELS else path + (None,)) for v in item]
        if isinstance(item, str):
            if path in _LABELS:
                return label(item, capture=capture)
            if capture and (item.startswith("~") or manifest._safe_text(item, ()) != item):
                return opaque(item, capture=True)
            return item
        if isinstance(item, float) and capture and not math.isfinite(item):
            return str(item)
        if not isinstance(item, dict):
            return item
        if capture and path == ("moe_source",):
            return {label(name, capture=True): evidence_common._routing_source(entry)
                    for name, entry in item.items()}
        if not capture and path in (("record", "scalars"), ("incident", "record", "scalars")):
            return scalar_context(item)
        result = {}
        numeric = len(path) == 1 and path[0] in _NUMERIC
        named = numeric or path in _VECTORS or path in _SUMMARIES or path in _REFUSALS
        for name, data in item.items():
            child = path + (name,)
            # The NVML poll sequence orders readings within one observer's attempt.
            if (capture and child == ("system", "nvml", "activity", "sample_id")
                    and type(data) is int and 0 < data < 2**63
                    and item.get("source") == "nvml" and item.get("scope") == "shared"
                    and item.get("clock") == "unix_seconds" and type(item.get("version")) is int and item["version"] == 1):
                result[name] = data
                continue
            if not path or path == ("data", "packed", None) and name in _PACKED_CHECKS:
                result[name] = visit(data, child)
                continue
            if not isinstance(name, str) or not (private_name(name) or capture and name.startswith("~")):
                result[name] = visit(data, child)
                continue
            if not named:
                if capture:
                    result[opaque(name, capture=True)] = None
                continue
            key = opaque(name, capture=capture)
            if numeric:
                result[key] = visit(_numeric(data), child) if not isinstance(data, list) else None
            elif path in _VECTORS:
                result[key] = visit(_numeric(data), child)
            elif path in _SUMMARIES and isinstance(data, dict):
                result[key] = {k: visit(_summary(v, k, capture), child + (k,)) for k, v in data.items()
                               if isinstance(k, str) and not private_name(k)}
            else:
                result[key] = None
        return result

    return visit(value, () if field is None else (field,))
