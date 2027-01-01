"""Optional `init(provenance=...)` facts for a rank-zero start.

Supply a plain dict. Use a 7–64 digit lowercase hex `source_revision`, boolean `dirty`,
`tokenizer` and `architecture` aliases and integer `seed.<component>` values. For `packages`,
`lockfile` and `model_config` give a dict with `algorithm` (sha256, sha3_256 or sha512),
`scope` (what was fingerprinted) and `digest` (full lowercase hex).

Use `requested.<setting>` and `effective.<setting>` independently. Settings are batch_size,
every, grads, weights, probe_every, replica_every, probe, pinned_flush, precision, attention,
experts, sharding and reader. Use integer counts, boolean switches or aliases as applicable.
Use `reader.<family>`, `alias.<name>`, `adapter.<name>`, `embedding.<name>` and `tie.<name>`
for public aliases, `intent.<name>` for trainable or frozen, and `preflight.<check>` for
ok, found or not_checked. A dict with `inferred` and a `basis` alias identifies an inference.
A dict with just `state` can report refused, unavailable, withheld or redacted.

A plain dictionary whose backing storage exceeds 1 MiB is omitted before traversing it.
Aliases use ASCII letters, digits, underscores and hyphens, starting with a letter or digit.
Use at most 62 characters for names, readers, scope and basis, 190 for other aliases. Only
give public facts. The metadata cleaner cannot recognize every secret. The manifest allows
16 KiB and 128 members including nested items, diagnostics and retained history, or less
when the manifest fills. It keeps current diagnostics first, then supplied fields in order
and whole prior snapshots while they fit. A warning gives omission counts.
"""

import re
from itertools import islice

from . import manifest
from .measurements import _PRIVATE

KEY = "setup_provenance"
IDENTITY = ("source_revision", "dirty", "packages", "lockfile", "model_config", "tokenizer", "architecture")
_STATES = {"redacted": "redacted", "refused": "reader_refused", "withheld": "withheld",
           "unavailable": "not_declared"}
_COUNTS = ("redacted", "invalid", "limit")
_REDACTED = {"state": "redacted", "reason": "unsafe"}
_DIGITS = {"sha256": 64, "sha3_256": 64, "sha512": 128}
_READERS = ("gradient", "router", "attention", "dataset", "checkpoint", "update", "tensor")


_INPUT_BYTES = 1 << 20


class _Limit(ValueError):
    pass


def _object(value, limit):
    if type(value) is dict and len(value) <= limit:
        if dict.__sizeof__(value) > _INPUT_BYTES:
            raise _Limit
        out = {}
        for name, item in value.items():
            if type(name) is not str or len(name) > 128 or len(out) >= limit:
                return {}
            out[name] = item
        return out
    return {}


class _Redacted(ValueError):
    pass


def _identifier(text, limit=190):
    if type(text) is not str:
        raise ValueError
    if (not 0 < len(text) <= limit or manifest.sanitize_text(text) != text
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", text)
            or manifest._secret_key(text) or _PRIVATE.search(text)
            or text.lower() in ("redacted", "unknown", "unavailable", "withheld", "omitted", "truncated")):
        raise _Redacted
    return text


def _kind(name, sdk):
    if type(name) is not str or len(name) > 126:
        raise ValueError
    if name in IDENTITY:
        return name
    group, _, key = name.partition(".")
    if sdk:
        if group == "capture_requested" and key in ("mode", "grads", "weights", "pinned_flush"):
            return name
        if name == "capture_resolved.pinned_flush":
            return name
        if group == "capture_effective" and key in (
                "mode", "grads", "weights", "every", "probe_every", "replica_every"):
            return name
        if group == "capture_refused" and key in ("gradient", "attention", "router"):
            return name
    if group in ("seed", "tie", "alias", "intent", "adapter", "embedding", "preflight"):
        _identifier(key, 62)
        return group
    if group == "reader" and key in _READERS:
        return "reader"
    if group in ("requested", "effective") and key in (
            "batch_size", "every", "grads", "weights", "precision", "attention", "experts",
            "sharding", "reader", "probe", "probe_every", "replica_every", "pinned_flush"):
        return key
    raise ValueError


def _value(kind, value):
    if kind in ("packages", "lockfile", "model_config"):
        fp = _object(value, 3)
        algorithm, digest = fp.get("algorithm"), fp.get("digest")
        if (type(algorithm) is str and len(algorithm) <= 8 and algorithm in _DIGITS
                and type(digest) is str and len(digest) == _DIGITS[algorithm] and re.fullmatch("[a-f0-9]+", digest)):
            _identifier(fp.get("scope"), 62)
            return fp
    elif kind == "source_revision":
        if type(value) is str and re.fullmatch("[a-f0-9]{7,64}", value):
            return value
    elif kind in ("dirty", "probe", "pinned_flush"):
        if type(value) is bool:
            return value
    elif kind == "seed":
        if type(value) is int and -(2**63) <= value < 2**64:
            return value
    elif kind in ("batch_size", "every", "grads", "weights", "probe_every", "replica_every"):
        if type(value) is int and 0 < value < 2**63 or kind in ("grads", "weights") and type(value) is bool:
            return value
    elif kind == "intent":
        if type(value) is str and value in ("frozen", "trainable"):
            return value
    elif kind == "preflight":
        if type(value) is str and value in ("ok", "found", "not_checked"):
            return value
    else:
        return _identifier(value, 62 if kind == "reader" else 190)
    raise ValueError


def _entry(kind, item, sdk, counts):
    data = _object(item, 2)
    if sdk and type(data.get("reason")) is str and type(data.get("state")) is str and data == _REDACTED:
        return data
    if kind.startswith("capture_refused."):
        if type(item) is not list:
            raise ValueError
        names = []
        for name in item[:16]:
            try:
                names.append(_identifier(name, 62))
            except ValueError:
                counts["redacted"] = counts.get("redacted", 0) + 1
        if len(item) > 16:
            counts["limit"] = counts.get("limit", 0) + len(item) - 16
        return names
    if kind.startswith("capture_"):
        group, _, key = kind.partition(".")
        if group == "capture_requested":
            if type(item) is str and item == "default" or key in ("grads", "weights") and type(item) is bool:
                return item
        if key == "mode" and type(item) is str and item in ("full", "routers"):
            return item
        if key in ("grads", "weights") and type(item) is int and 0 <= item < 2**63:
            return item
        if key in ("pinned_flush", "every", "probe_every", "replica_every"):
            return _value(key, item)
        raise ValueError
    if data.keys() == {"state"} and type(data["state"]) is str:
        if len(data["state"]) > 11:
            raise _Limit
        if data["state"] in _STATES:
            return data
    if data.keys() == {"inferred", "basis"}:
        return {"inferred": _value(kind, data["inferred"]), "basis": _identifier(data["basis"], 62)}
    return _value(kind, item)


def _fields(supplied, counts, *, sdk):
    fields = {}
    if not supplied:
        return fields
    if dict.__sizeof__(supplied) > _INPUT_BYTES:
        counts["limit"] = counts.get("limit", 0) + len(supplied)
        return fields
    if len(supplied) > 128:
        counts["limit"] = counts.get("limit", 0) + len(supplied) - 128
    for name, item in islice(supplied.items(), 128):
        try:
            kind = _kind(name, sdk)
            try:
                fields[name] = _entry(kind, item, sdk, counts)
            except _Redacted:
                fields[name] = dict(_REDACTED)
                raise
        except _Redacted:
            counts["redacted"] = counts.get("redacted", 0) + 1
        except _Limit:
            counts["limit"] = counts.get("limit", 0) + 1
        except ValueError:
            counts["invalid"] = counts.get("invalid", 0) + 1
    return fields


def snapshot(supplied):
    """Take a bounded copy before setup can call any user code."""
    if type(supplied) is dict:
        counts = {}
        try:
            return _fields(supplied, counts, sdk=False), counts
        except RuntimeError:  # A dictionary changed during iteration.
            pass
    return {}, {"invalid": 1}


def record(supplied, attempt, capture, plan, mode, grads, weights):
    fields, counts = supplied
    try:
        observed = {"capture_requested." + key: "default" if value is None else value
                    for key, value in (("mode", mode), ("grads", grads), ("weights", weights),
                                       ("pinned_flush", capture["pinned_flush_requested"]))}
        observed.update({"capture_effective." + key: capture[key] for key in (
            "mode", "grads", "weights", "every", "probe_every", "replica_every")})
        observed["capture_resolved.pinned_flush"] = capture["pinned_flush_resolved"]
        for family, choices in (("gradient", plan.gradient_readers), ("attention", plan.attention_readers)):
            refused = []
            for choice in choices:
                if choice.failure:
                    if len(refused) < 16:
                        refused.append(choice.name)
                    else:
                        counts["limit"] = counts.get("limit", 0) + 1
            if refused:
                observed["capture_refused." + family] = refused
        if plan.auto and plan.auto.refused:
            observed["capture_refused.router"] = ["auto"]
        fields = {**_fields(observed, counts, sdk=True), **fields}
    except Exception:
        counts["invalid"] = counts.get("invalid", 0) + 1
    current = {"attempt": attempt, "fields": fields}
    if counts:
        current["omitted"] = counts
    return {"v": 1, "current": current}


def warn(document):
    block = (document or {}).get(KEY, {})
    if not block or "error" in block:
        manifest._say("TensorQuill omitted setup provenance to fit the run manifest.")
    elif counts := block.get("current", {}).get("omitted"):
        manifest._say(f"TensorQuill omitted {sum(counts.values())} setup provenance fields ({', '.join(counts)}).")


def _entries(item):
    values = item.values() if type(item) is dict else item if type(item) is list else ()
    return len(values) + sum(map(_entries, values))


def _bytes(block):
    return manifest._block_bytes({KEY: block}) - 1


def fit(document):
    """Charge every member and list element, including the wire envelope and omission counters."""
    block = document[KEY]
    if "error" in block:
        return
    limit = min(16384, manifest.MANIFEST_SEND_BYTES -
                manifest._block_bytes({k: v for k, v in document.items() if k != KEY}))
    history = block.get("earlier", [])
    while history and (len(history) > manifest.EARLIER_STARTS_MAX or manifest._block_bytes(history) > 6144
                       or _bytes(block) > limit or 1 + _entries(block) > 128):
        del history[0]
        block["earlier_left_out"] = block.get("earlier_left_out", 0) + 1
        if not history:
            del block["earlier"]
    if _bytes(block) <= limit and 1 + _entries(block) <= 128:
        return
    current = block.get("current")
    if not current:
        document[KEY] = {"v": 1, "error": "field_truncated_size_limit"}
        return
    candidates, current["fields"] = current["fields"], {}
    fields = current["fields"]
    omitted = current.setdefault("omitted", {})
    omitted.setdefault("limit", 0)
    used, count = _bytes(block), 1 + _entries(block)
    for name, item in candidates.items():
        cost = manifest._block_bytes({name: item}) - (1 if fields else 2)
        keys = 1 + _entries(item)
        if used + cost <= limit and count + keys <= 128:
            fields[name] = item
            used += cost
            count += keys
        elif item != _REDACTED:
            omitted["limit"] += 1
    while fields and _bytes(block) > limit:
        _, item = fields.popitem()
        if item != _REDACTED:
            omitted["limit"] += 1
    if not omitted["limit"]:
        del omitted["limit"]
    if _bytes(block) > limit:
        document[KEY] = {"v": 1, "error": "field_truncated_size_limit"}


def _read_snapshot(raw):
    snapshot = _object(raw, 5)
    attempt, fields = snapshot.get("attempt"), snapshot.get("fields")
    if type(attempt) is not int or not 0 <= attempt < 2**63 or type(fields) is not dict:
        return None
    counts = {k: n for k, n in _object(snapshot.get("omitted"), 3).items()
              if k in _COUNTS and type(n) is int and 0 < n < 2**63}
    kept = {"attempt": attempt, "fields": _fields(fields, counts, sdk=True)}
    if counts:
        kept["omitted"] = counts
    kept.update(manifest._origin_of(snapshot))
    return kept


def clean(raw):
    """Recheck supplied documents on every read. Never promote a saved earlier start to current."""
    error = {"v": 1, "error": "read_error"}
    try:
        block = _object(raw, 5)
        if type(block.get("v")) is not int:
            return error
        if block["v"] != 1:
            return {"v": 1, "error": "unsupported_version"}
        if type(block.get("error")) is str and block["error"] in ("unsupported_version", "field_truncated_size_limit"):
            return {"v": 1, "error": block["error"]}
        result = {"v": 1}
        if "current" in block:
            if not (current := _read_snapshot(block["current"])):
                return error
            result["current"] = current
        earlier = block.get("earlier", [])
        left = block.get("earlier_left_out", 0)
        if block.get("earlier_incomplete") is True:
            result["earlier_incomplete"] = True
        if type(left) is not int or not 0 <= left < 2**63:
            result["earlier_incomplete"] = True
            left = 0
        if type(earlier) is list:
            items = [x for item in earlier[-8:] if (x := _read_snapshot(item))]
            if items:
                result["earlier"] = items
            if len(items) != min(len(earlier), 8):
                result["earlier_incomplete"] = True
            left += len(earlier) - len(items)
        else:
            result["earlier_incomplete"] = True
        if left:
            result["earlier_left_out"] = left
        if len(result) > 1:
            checked = {KEY: result}
            fit(checked)
            return checked[KEY]
    except Exception:
        pass
    return error


def restart(earlier, document):
    """Keep a bounded local history independent of coalescing hardware and numerical settings."""
    pair = manifest._origin_of(document.get("numerical_settings"))
    block = document.get(KEY, {"v": 1})
    if "current" in block:
        block["current"].update(pair)
    if not earlier or earlier.get("run_id") != document.get("run_id") or "error" in block:
        return
    saved = earlier.get(KEY, {})
    if saved.get("earlier_incomplete"):
        block["earlier_incomplete"] = True
    history = list(saved.get("earlier", []))
    if "current" in saved:
        history.append(saved["current"])
    if history:
        block["earlier"] = history
    left = saved.get("earlier_left_out", 0) + int("current" not in saved)
    if left:
        block["earlier_left_out"] = left
    document[KEY] = block
