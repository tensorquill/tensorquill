"""Recorded setup and its gaps. No discovery of the machine doing the reading."""

from __future__ import annotations

import json
import re
from typing import Any

from . import data_checks as _data
from . import evidence_batch as _ev_batch
from . import evidence_loss as _ev_loss
from . import evidence_provenance_replica as _ev_provenance_replica
from . import evidence_records as _ev_records
from . import evidence_system as _ev_system
from . import evidence_whole as _ev_whole
from . import manifest as _manifest
from . import resume_config as _resume
from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead
from .readers import _valid_layout

_ABSENT = object()
_SETUP_CONFLICT = object()
_OLDER = "not_recorded_older_sdk"
_LATER = "not_collected_in_0_1_0"
_CUT = "field_truncated_size_limit"
_HISTORY_BYTES = 20_480
_LEGACY_FAMILIES = ("gradient", "router", "attention", "dataset", "checkpoint", "update")
_FAMILIES = (*_LEGACY_FAMILIES, "tensor")
_DATASET = ("name", "revision", "config", "split")
_HARDWARE = ("device_type", "accelerator", "device_count", "memory_per_device_bytes",
             "cpu_count", "platform", "machine", "runtime_version")


def _object(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _bounded(value, size):
    if value is _ABSENT:
        return value
    try:
        if len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()) <= size:
            return value
    except (ValueError, RecursionError):
        pass
    return _ABSENT


def _fact(source, value=_ABSENT, *, state="observed", scope="attempt", at="init", missing=_OLDER, **context):
    fact = {"source": source, "scope": scope, "observed_at": at, **context}
    if value is _ABSENT:
        return {**fact, "state": "unavailable", "reason_code": missing}
    if isinstance(value, str):
        value = _manifest.sanitize_text(value)
        if value in _manifest._REDACTIONS:
            return {**fact, "state": "redacted", "reason_code": _manifest._REDACTIONS[value]}
    if isinstance(value, dict) and "_tq_redacted" in value and source != "manifest.config":
        reason = value["_tq_redacted"]
        return {**fact, "state": "redacted", "reason_code": reason if reason in _manifest._REDACTIONS.values()
                else "redacted_credential"}
    if _bounded(value, _HISTORY_BYTES) is _ABSENT:
        return {**fact, "state": "unavailable", "reason_code": _CUT}
    return {**fact, "state": state, "value": value}


def _reading(source, entry, missing, **context):
    entry = _object(entry)
    if "not_read" in entry:
        why = entry["not_read"] if isinstance(entry["not_read"], str) else "reading failed"
        missing = ("cuda_uninitialized" if why.startswith(("CUDA is not initialized", "CUDA is not initialised"))
                   else "torch_not_imported" if why == "torch is not imported" else "read_error")
        return _fact(source, missing=missing, detail=_manifest.sanitize_text(why)[:256], **context)
    value = entry.get("value", _ABSENT)
    if value is None and source.startswith("manifest.hardware."):
        return _fact(source, missing="read_error", **context)
    if isinstance(value, dict) or (isinstance(value, list) and not all(type(v) is int for v in value)):
        return _fact(source, missing="read_error", **context)
    fact = _fact(source, value, missing=missing, **context)
    if "value" in fact and ("cut_from_length" in entry or "devices_left_out" in entry):
        fact["reason_code"] = _CUT
    return fact


def _config_key_aliases(value):
    # Sanitization numbers collisions in insertion order.
    return {key for key in value if re.fullmatch(r"<redacted:key>#[0-9]+", key)}


def limitation(value, ledger=None):
    """Only a complete fingerprint stands for a truncated value. Never compare privacy placeholders."""
    if isinstance(value, str):
        return _CUT if value.startswith("<cut:") or value == "<truncated>" else _manifest._REDACTIONS.get(value)
    if isinstance(value, dict):
        if "_tq_redacted" in value:
            return _fact("", value)["reason_code"]
        if "_tq_truncated" in value:
            if (set(value) == {"_tq_truncated", "type", "len", "sha256"} and value["_tq_truncated"] is True
                    and value["type"] in ("dict", "list", "str") and type(value["len"]) is int and value["len"] >= 0
                    and isinstance(value["sha256"], str) and re.fullmatch("[0-9a-f]{16}", value["sha256"])):
                return None
            return _CUT
        if reason := next((why for key in value if (why := _unsafe_name(key))), None):
            return reason
    if isinstance(value, (dict, list)):
        children = value.values() if isinstance(value, dict) else value
        if reason := next((why for item in children if (why := limitation(item, ledger))), None):
            return reason
        if isinstance(value, dict) and _config_key_aliases(value):
            # The same alias can follow stripping user info or a signed query.
            counts = (ledger or {}).get("counts", {})
            reasons = [k for k in ("redacted_credential", "redacted_signed_url") if counts.get(k)]
            return reasons[0] if len(reasons) == 1 and any("://" in k for k in value) else _OLDER
    return None


def _omissions(summary, ledger):
    """Visit the fact envelopes, never interpret a caller's config as our schema."""
    items = []

    def visit(group):
        for item in group.values():
            if not isinstance(item, dict):
                continue
            if not isinstance(item.get("source"), str) or "observed_at" not in item:
                visit(item)
            elif "reason_code" in item:
                items.append({k: item[k] for k in ("source", "scope", "state", "reason_code",
                                                    "rank", "attempt", "observed_at", "omitted") if k in item})

    visit(summary)
    readers = summary["capture"]["readers"]
    if readers.get("families_missing") and "value" in readers:
        items.append({"source": readers["source"], "scope": "attempt", "state": "unavailable",
                      "reason_code": _OLDER, "families_missing": readers["families_missing"]})
    for name in ("datasets", "checkpoints", "weights_not_read", "slices", "resume_position", "batch_plan",
                 "loss_weighting"):
        history = summary.get(name, summary["capture"].get(name, {}))
        for event in history.get("value", ()):
            if name in ("datasets", "checkpoints"):
                visit(event)
            else:
                visit({name: event})
    for key, value in summary["config"].get("value", {}).items():
        why = limitation(value, ledger)
        if why or _object(value).get("_tq_truncated") is True:
            state = "unavailable" if why == _OLDER else "redacted" if why and why.startswith("redacted_") else "declared"
            items.append({"source": f"manifest.config.{key}", "scope": "attempt", "reason_code": why or _CUT,
                          "state": state})
    for reason, count in ledger.get("counts", {}).items():
        items.append({"source": "manifest", "scope": "attempt", "count": count,
                      "reason_code": reason if reason.startswith("redacted_") else _CUT, "category": reason})
    return items


def _unsafe_name(key):
    if not isinstance(key, str) or len(key) > 192:
        return _CUT
    counts = {}
    _manifest._metadata_text(key, counts)
    if counts:
        return next(iter(counts))
    if _manifest._secret_key(key) or key in _manifest._REDACTIONS:
        return "redacted_credential"
    return None


def numerical_settings(doc):
    """Never relabel a private setting. Two different names can have the same safe prefix."""
    block = _manifest.numerical_settings(doc)
    for start in [block, *_list(block.get("earlier_starts"))]:
        if not isinstance(start, dict) or not isinstance(start.get("settings"), dict):
            continue
        clean = {}
        for name, item in start["settings"].items():
            if why := _unsafe_name(name):
                start["omitted_reason"] = why
            elif len(clean) >= 32:
                start["omitted_reason"] = _CUT
            elif isinstance(item, dict):
                clean[name] = {k: v for k, v in item.items() if k in _manifest.SETTING_COMPARED
                               and (k != "cut_from_length" or type(v) is int) and not isinstance(v, (list, dict))}
        start["settings"] = clean
    return block


def _capture(doc, missing):
    options = _object(doc.get("capture"))
    keys = ("mode", "layers", "every", "grads", "weights", "updates", "system", "data_wait",
            "auto_step", "probe", "probe_every", "replica", "replica_every", "token_entropy",
            "frozen_check", "reader_overrides", "reader_matches", "pinned_flush_requested")
    capture = {key: _fact(f"manifest.capture.{key}", options.get(key, _ABSENT), state="declared", missing=missing)
               for key in (*keys, *(k for k in ("probe_status", "probe_requested") if k in options))}
    if type(options.get("pinned_flush_resolved")) is bool:
        capture["pinned_flush_resolved"] = _fact("manifest.capture.pinned_flush_resolved",
                                                  options["pinned_flush_resolved"])
    else:
        switch = _manifest.pinned_flush_of(doc)
        capture["pinned_flush_resolved"] = _fact("manifest.pinned_flush", switch if switch is not None else _ABSENT,
                                                 missing=missing)
    configured = _object(doc.get("readers"))
    readers = {k: configured[k] for k in _FAMILIES
               if isinstance(configured.get(k), list) and all(isinstance(x, str) for x in configured[k])}
    capture["readers"] = _fact("manifest.readers", readers if readers else _ABSENT, missing=missing)
    # Preserve replay of records predating reader inventories. A partial plan
    # still needs to distinguish an unknown tensor policy from an explicit opt-out.
    expected = _FAMILIES if configured else _LEGACY_FAMILIES
    absent = [key for key in expected if key not in readers]
    if absent:
        capture["readers"]["families_missing"] = absent
    counts = doc.get("omissions_and_redactions", {}).get("counts", {})
    omitted = counts.get("setup_fields_omitted")
    if counts.get(_CUT) and any(isinstance(layer, str) and _manifest._block_bytes(layer) > 128 - 6
                                for layer in _list(capture["layers"].get("value"))):
        capture["layers"]["reason_code"] = _CUT
    for fact in capture.values():
        if "value" in fact:
            if reason := limitation(fact["value"]):
                fact.pop("value")
                fact.update(state="redacted" if reason.startswith("redacted_") else "unavailable", reason_code=reason)
            elif omitted and isinstance(fact["value"], (list, dict)):
                # The setup ledger counts dropped names without identifying their families.
                fact["reason_code"] = _CUT
    return capture


def _setup_snapshot(current):
    from . import setup_provenance as setup

    source = "manifest.setup_provenance"
    if not current:
        return _fact(source, missing="not_declared")
    attempt = current["attempt"]
    fields = {}
    for key in dict.fromkeys((*setup.IDENTITY, *current["fields"])):
        item = current["fields"].get(key, _ABSENT)
        data = _object(item)
        name = source + "." + key
        if key.startswith("preflight.") and data.get("inferred", item) == "not_checked":
            fields[key] = _fact(name, missing="not_checked", attempt=attempt)
        elif key.startswith("capture_refused.") and type(item) is list:
            fields[key] = dict(_fact(name, missing="reader_refused", attempt=attempt), state="refused", readers=item)
        elif "state" in data:
            state = data["state"]
            fields[key] = dict(_fact(name, missing=setup._STATES[state], attempt=attempt), state=state)
        elif "inferred" in data:
            fields[key] = _fact(name, data["inferred"], state="inferred", basis=data["basis"], attempt=attempt)
        else:
            state = "observed" if key.startswith(("capture_effective.", "capture_resolved.")) else "declared"
            fields[key] = _fact(name, item, state=state, missing="not_declared", attempt=attempt)
    return {"attempt": attempt, "fields": fields, "omitted": current.get("omitted", {})}


def _setup_change(a, b):
    if ("value" not in a or "value" not in b or a["state"] != b["state"]
            or a.get("basis") != b.get("basis")):
        return "not_comparable"
    left, right = a["value"], b["value"]
    if isinstance(left, dict) and any(left[key] != right[key] for key in ("scope", "algorithm")):
        return "not_comparable"
    return "same" if type(left) is type(right) and left == right else "changed"


def _setup_origin(settings):
    """An origin ordinal must cover at least the starts the settings block accounts for."""
    pair = _manifest._origin_of(settings)
    groups = settings.get("earlier_starts", [])
    omitted = settings.get("earlier_starts_left_out", 0)
    if (not pair or pair["origin_start"] >= 2**64 or not isinstance(groups, list)
            or len(groups) > _manifest.EARLIER_STARTS_MAX or type(omitted) is not int or omitted < 0
            or not any(key in settings for key in _manifest._START_KEYS)):
        return {}
    total = omitted
    for group in [settings, *groups]:
        starts = group.get("starts", 1) if isinstance(group, dict) else None
        if type(starts) is not int or starts < 1:
            return {}
        total += starts
    return pair if total <= pair["origin_start"] else {}


def _setup_provenance(doc, order):
    block = doc["setup_provenance"]
    if "error" in block:
        return _fact("manifest.setup_provenance", missing=block["error"])
    history = block.get("earlier", [])
    raw = block.get("current")
    earlier = [_setup_snapshot(entry) for entry in history]
    current = _setup_snapshot(raw)
    comparisons = []
    result = {"current": current, "earlier": earlier, "comparisons": comparisons}
    if left := block.get("earlier_left_out"):
        result.update(earlier_left_out=left, earlier_incomplete=True)
    if order is None or order is _SETUP_CONFLICT:
        if order is _SETUP_CONFLICT and raw:
            result["earlier"] = [*earlier, current]
            result["current"] = _fact("manifest.setup_provenance", missing="not_checked")
        result["earlier_incomplete"] = True
        return result
    stale = raw and raw["attempt"] in order and order[raw["attempt"]] != len(order) - 1
    if stale:
        result["earlier"] = [*earlier, current]
        result["current"] = _fact("manifest.setup_provenance", missing="not_current")
        result["earlier_incomplete"] = True
    settings = _object(doc.get("numerical_settings"))
    if block.get("earlier_incomplete") or settings.get("earlier_starts_not_recorded"):
        result["earlier_incomplete"] = True
    pair = _setup_origin(settings)
    sequence = [*history, raw] if raw else history
    ordinals = [entry.get("origin_start", 0) for entry in sequence]
    if (not pair or not raw or block.get("earlier_incomplete") or _manifest._origin_of(raw) != pair
            or len(sequence) + block.get("earlier_left_out", 0) > pair["origin_start"]
            or len({entry["attempt"] for entry in sequence}) != len(sequence)
            or any(a >= b for a, b in zip(ordinals, ordinals[1:]))):
        result["earlier_incomplete"] = True
        return result
    if pair["origin_start"] > len(earlier) + 1:
        result["earlier_incomplete"] = True
    positions = [order.get(entry["attempt"]) for entry in sequence]
    seen = set(positions)
    for i, (old, new, before, after) in enumerate(zip(history, sequence[1:], earlier, [*earlier[1:], current]), 1):
        left, right = positions[i - 1:i + 1]
        # A reversal or extra attempt can span several starts whose rows are absent.
        latest_left = max((p for p in positions[:i] if p is not None), default=-1)
        first_right = min((p for p in positions[i:] if p is not None), default=len(order))
        if (old.get("origin") != pair["origin"] or new.get("origin") != pair["origin"]
                or old["origin_start"] + 1 != new["origin_start"]
                or latest_left + 1 != first_right
                or left is not None and right is not None and left + 1 != right
                or left is not None and left + 1 < len(order) and left + 1 not in seen
                or right is not None and right > 0 and right - 1 not in seen):
            result["earlier_incomplete"] = True
            continue
        a, b = before["fields"], after["fields"]
        comparisons.append({"before": before["attempt"], "after": after["attempt"],
                            "fields": {k: _setup_change(a.get(k, {}), b.get(k, {})) for k in sorted(a.keys() | b)}})
    return result


class _LegacyConfigBudget(_manifest._ConfigBudget):
    """A sanitized legacy subtree can already have lost a URL query or user info."""

    def truncate(self, value, *, complete=False):
        if complete:
            stripped = self.counts.get("redacted_credential") or self.counts.get("redacted_signed_url")
            has_url = stripped and any(b"://" in part for part in _manifest._config_chunks(value))
            complete = not (has_url or limitation(value))
        return super().truncate(value, complete=complete)


def provenance_summary(manifest, records=(), *, source_kind="local", ranks=(), rank_settings=None,
                       starts_differ=None, evidence=None, rank_ends=None, unread=None, parts_closed=False,
                       setup_order=_ABSENT, setup_run_id=_ABSENT) -> dict[str, Any]:
    """Summarize a run from the supplied manifest and records, without reopening any source.

    With `source_kind` `evidence` the run was read from a saved evidence document, which holds no records: every fact
    that only the records give reads `not_in_saved_evidence`. A deliberately closed store part gives
    `not_checked` for those facts. A failed read gives `read_error`. `setup_order` is the supplied
    rank-zero chronology including scalar-only starts (None if unreliable). Otherwise the records supply it.
    A selected run's chronology applies only to a manifest of that same run, including unnamed legacy runs."""
    doc = _manifest._safe_manifest(manifest) if manifest is not None else None
    missing = "manifest_missing" if doc is None else _OLDER
    doc = doc or {}
    ledger = _object(doc.get("omissions_and_redactions"))
    counts = ledger.get("counts", {})
    identity = {}
    for key in ("run_id", "run_id_source", "project", "name", "group", "tags", "role", "created_at"):
        value = doc.get(key, _ABSENT)
        valid = (isinstance(value, list) and all(isinstance(tag, str) for tag in value)
                 if key == "tags" else isinstance(value, str) or (key == "group" and value is None))
        given = key in ("tags", "role") or (key == "run_id" and doc.get("run_id_source") == "explicit")
        identity[key] = _fact(f"manifest.{key}", value if valid else _ABSENT, missing=missing,
                              scope="run" if key in ("run_id", "created_at") else "attempt",
                              state="declared" if given else "observed")
        if key == "project" and value == "redacted":
            # Manifest totals cannot attribute a config secret to a project called "redacted".
            reasons = [k for k in counts if k.startswith("redacted_") and counts[k]]
            other = ("config", "name", "group", "tags", "role", "capture", "readers", "hardware", "numerical_settings")
            if (len(reasons) == 1 and reasons[0] in _manifest._REDACTIONS.values()
                    and not any(limitation(doc.get(k)) == reasons[0] for k in other)):
                identity[key].pop("value")
                identity[key].update(state="redacted", reason_code=reasons[0])
            else:
                identity[key] = _fact("manifest.project", missing=_OLDER,
                                      detail="possible redaction placeholder, field-specific reason was not recorded")
        # The ledger names no field. Only a label within one JSON character of
        # the byte limit could have been cut (an escaped control takes six bytes).
        if (key in ("name", "group") and isinstance(value, str) and counts.get(_CUT)
                and _manifest._block_bytes(value) > 256 - 6):
            identity[key]["reason_code"] = _CUT
    versions = {key: _fact(f"manifest.{key}", doc[key] if isinstance(doc.get(key), str) and doc[key] else _ABSENT,
                           missing=missing)
                for key in ("sdk_version", "torch_version", "python_version")}
    machine = _object(doc.get("hardware"))
    hardware = {key: _reading(f"manifest.hardware.{key}", machine.get(key, machine), missing, rank=0)
                for key in _HARDWARE}
    world = doc.get("world_size")
    hardware["world_size"] = _fact("manifest.world_size", world if _manifest._valid_world_size(world) else _ABSENT,
                                    missing=missing)
    versions["runtime_version"] = hardware["runtime_version"]
    versions["frameworks"] = _fact("manifest.versions.frameworks", missing=_LATER)
    versions["lockfile_sha256"] = _fact("manifest.versions.lockfile_sha256", missing=_LATER)
    versions["driver_version"] = _fact("manifest.hardware.driver_version", missing=_LATER)
    history = doc.get("earlier_attempts")
    if isinstance(history, list):
        earlier = history if len(history) <= 8 else [history[0], *history[-7:]]
        saved = [_manifest._plain(_manifest._attempt_facts(item)) for item in earlier if isinstance(item, dict)]
        hardware["attempt_drift"] = _fact("manifest.earlier_attempts", saved)
        lost = doc.get("earlier_attempts_left_out", 0)
        omitted = len(history) - len(saved) + (lost if type(lost) is int and lost > 0 else 0)
        if omitted:
            hardware["attempt_drift"].update(omitted=omitted, reason_code=_CUT)
    capture = _capture(doc, missing)
    left_out = doc.get("config_left_out") is True
    config = {} if left_out else _object(doc.get("config"))
    original_size = len(config)
    if _bounded(config, _manifest._CONFIG_BYTES) is _ABSENT:
        # Legacy files predate the write budget. Keep their scalar settings and
        # apply the same limits after scrubbing, without modifying the file.
        counts = ledger.setdefault("counts", {})
        budget = _LegacyConfigBudget(counts, [])
        config = budget.fit(_manifest._plain(config, counts=counts, budget=budget))
        _manifest._count_unsampled(ledger)
    summary = {
        "capture": capture, "manifest_ledger": ledger,
        "version": 1, "identity": identity, "versions": versions, "hardware": hardware,
        "automatic_seeds": _fact("manifest.seeds", missing=_LATER),
        "git": _fact("manifest.config.git", config.get("git", _ABSENT), state="declared", missing=_LATER),
        "config": _fact("manifest.config", config if not left_out and isinstance(doc.get("config"), dict) else _ABSENT,
                        state="declared", missing="config_left_out_size_limit" if left_out else missing),
    }
    if len(config) < original_size:
        summary["config"].update(omitted=original_size - len(config), reason_code=_CUT)
    ranks = list(ranks)
    observations = _ev_provenance_replica.Observations(ranks)
    run_id = _ev_records.run_of(doc)
    same_run = setup_run_id is _ABSENT or setup_run_id == run_id
    # The local reader binds setup to the active physical files. Its separate training
    # selection can still contain an older file after discovery is retried.
    physical = source_kind == "local" and setup_order is not _ABSENT and setup_run_id is not _ABSENT
    observed = {} if same_run and "setup_provenance" in doc and not physical else None
    summary.update(_steps(records, rank_ends, observations, observed, run_id))
    if unread:  # an incomplete step scan cannot establish replica coverage
        observations = _ev_provenance_replica.Observations(ranks)
    summary["numerical_settings"] = _settings(doc, source_kind, missing, ranks, rank_settings,
                                               starts_differ, evidence or {}, observations)
    if parts_closed or unread:
        for name in ("datasets", "checkpoints", "resume_position", "weights_not_read", "slices", "batch_plan",
                     "loss_weighting", "pinned_flush_fallback"):
            summary[name]["reason_code"] = "read_error" if unread else "not_checked"
            summary[name]["detail"] = "records unreadable" if unread else "stored parts not opened"
        summary["records_unreadable"] = sorted(unread or {})
    elif source_kind == "evidence":
        for name in ("datasets", "checkpoints", "resume_position", "weights_not_read", "slices", "batch_plan",
                     "loss_weighting", "pinned_flush_fallback"):
            summary[name]["reason_code"] = "not_in_saved_evidence"

    capture["batch_plan"] = summary.pop("batch_plan")
    capture["loss_weighting"] = summary.pop("loss_weighting")
    capture["pinned_flush_fallback"] = summary.pop("pinned_flush_fallback")
    below = _object(_object(_object(evidence).get("kind_checks")).get("stalled_weights")).get("below_precision")
    if isinstance(below, dict):
        # step names onset. A delayed classification can only be known at a later check.
        step = below.get("step")
        if "classed_at" in below:
            classed = _object(below["classed_at"])
            steps = [classed.get(p) for p in _list(below.get("parameters")) if isinstance(p, str)]
            step = min(steps) if steps and all(type(n) is int for n in steps) else None
        at = f"step:{step}" if type(step) is int else "evidence"
        summary["below_precision"] = _fact("kind_checks.stalled_weights.below_precision", _manifest._plain(below),
                                           scope="run", at=at)
    omissions = summary["omissions_and_redactions"] = _omissions(summary, ledger)
    if "setup_provenance" in doc:
        if not same_run:
            order = {}
        elif setup_order is _ABSENT:
            order = observed
        elif setup_order is None or setup_order is _SETUP_CONFLICT:
            order = setup_order
        else:
            order = {a: i for i, a in enumerate(setup_order)}
            if observed is not None:
                compatible = (_stored_subsequence(observed, order) if source_kind == "store"
                              else observed.keys() <= order.keys())
                if not compatible:
                    order = _SETUP_CONFLICT
        setup = summary["setup_provenance"] = _setup_provenance(doc, order)
        current = setup.get("current", {})
        for category, count in current.get("omitted", {}).items():
            omissions.append({"source": "manifest.setup_provenance", "scope": "attempt", "count": count,
                              "attempt": current["attempt"], "category": category,
                              "reason_code": _CUT if category == "limit" else category})
    else:
        summary["setup_provenance"] = _fact("manifest.setup_provenance", missing=missing)
    return summary


def comparable_config(fact, manifest):
    """Keep per-key comparisons for small, public scalars beyond the legacy summary's total limit."""
    config = fact["value"]
    if not fact.get("omitted"):
        return config
    legacy = _object((_manifest._safe_manifest(manifest) or {}).get("config"))
    values = dict(config)
    size = _manifest._block_bytes(values)
    for key, value in legacy.items():
        if (key in values or _unsafe_name(key) or _bounded(key, _manifest.MAX_KEY_JSON_BYTES) is _ABSENT
                or type(value) not in (bool, int, float, str, type(None))
                or _bounded(value, _manifest.MAX_STR_JSON_BYTES) is _ABSENT):
            continue
        size += _manifest._block_bytes({key: value})
        if size > _manifest.MANIFEST_SEND_BYTES or len(values) >= _manifest.MAX_NODES:
            break
        values[key] = value
    return values


def _datasets(record):
    """Only identity fields, including identities carried by a retained reference. Never copy a batch."""
    data = _object(record.get("data"))
    for item in _list(data.get("datasets")):
        yield "step.data.datasets", item
    if isinstance(data.get("dataset"), dict):
        yield "step.data.dataset", data["dataset"]
    elif not _list(data.get("datasets")):
        if _list(data.get("dataset_revisions")):
            for revision in data["dataset_revisions"]:
                yield "step.data.dataset_revisions", {"revision": revision}
        elif isinstance(data.get("dataset_revision"), str):
            yield "step.data.dataset_revision", {"revision": data["dataset_revision"]}
    for batch in _list(data.get("microbatches")):
        batch = _object(batch)
        ref = _object(batch.get("ref"))
        if isinstance(batch.get("dataset"), dict):
            yield "step.data.microbatches.dataset", batch["dataset"]
        if isinstance(ref.get("dataset"), dict):
            yield "step.data.microbatches.ref.dataset", ref["dataset"]
        elif not batch.get("dataset"):
            yield "step.data.microbatches.ref", {k: ref.get(f"dataset_{k}") for k in _DATASET}


def _dataset_event(found, source, ds, where, order):
    fields = {k: _manifest.sanitize_text(ds[k]) for k in _DATASET if isinstance(ds.get(k), str) and ds[k]}
    if not fields:
        return
    origins = {k: ds.get(k + "_origin", ds.get("origin")) for k in fields}
    origins = {k: v if v in ("declared", "observed") else "unavailable" for k, v in origins.items()}
    key = (where["rank"], where["attempt"], *fields.items(), *origins.items())
    step = where["step"]
    if key in found.kept:
        found.kept[key]["last_observed_step"] = step
        return
    context = {"scope": "step", "at": f"step:{step}", "rank": where["rank"], "attempt": where["attempt"]}
    entry = {}
    for name in _DATASET:
        path = (source if source.endswith(("dataset_revision", "dataset_revisions")) else
                source + ".dataset_" + name if source.endswith(".ref") else source + "." + name)
        state = origins.get(name)
        field = _fact(path, fields.get(name, _ABSENT), **context, state=state or "observed",
                      missing="streaming_dataset_no_revision" if name == "revision" else "not_declared")
        if state == "unavailable" and "value" in field:
            # Older labels remain readable, but they do not say how they were obtained.
            field.update(recorded_value=field.pop("value"), reason_code=_OLDER)
        entry[name] = field
    origin = ds.get("origin")
    entry.update(rank=where["rank"], attempt=where["attempt"], attempt_index=order,
                 origin=origin if origin in ("observed", "declared") else "unavailable",
                 first_observed_step=step, last_observed_step=step, discovered_after_init=True,
                 observed_at=context["at"],
                 before=_fact(source, **context, missing="late_discovered_not_present_at_init"))
    found.append(entry, key)


class _Timeline:
    """Retain the first observations and the newest one, counting omitted events as they arrive."""

    def __init__(self):
        self.kept = {}
        self.count = 0
        self.bytes = 2

    def append(self, item, key=None):
        self.count += 1
        size = _manifest._block_bytes(item) + 1
        # Distinct identities keep a prefix. Re-admitting an evicted identity
        # would manufacture a new first observation when it appears again.
        if size > _HISTORY_BYTES - 2 or (key is not None and
                                        (self.count > len(self.kept) + 1 or self.bytes + size > _HISTORY_BYTES)):
            return
        while self.kept and self.bytes + size > _HISTORY_BYTES:
            _, previous = self.kept.popitem()
            self.bytes -= _manifest._block_bytes(previous) + 1
        self.kept[self.count if key is None else key] = item
        self.bytes += size

    def fact(self, source):
        values = list(self.kept.values())
        omitted = self.count - len(values)
        # last_observed_step can grow by a few digits on later observations.
        while values and _bounded(values, _HISTORY_BYTES) is _ABSENT:
            del values[-2 if len(values) > 1 else -1]
            omitted += 1
        result = _fact(source, values or _ABSENT, scope="step", missing="not_configured",
                       at=values[0]["observed_at"] if values else "first_step")
        if omitted:
            result.update(omitted=omitted, reason_code=_CUT)
        return result


def _weighting(note):
    """The declaration only. Loss terms and the judgment belong to the loss reader."""
    if (note.get("objective") not in _ev_loss.OBJECTIVES or note.get("rank_reduction") not in _ev_loss.REDUCTIONS
            or note.get("precision") not in _ev_loss.PRECISIONS):
        return _ABSENT
    fields = {key: note[key] for key in ("objective", "rank_reduction", "precision")}
    if note["rank_reduction"] != "local":
        size, window = note.get("world_size"), note.get("window_id")
        if type(size) is not int or not 2 <= size < 2**53 or type(window) is not str or not window.strip():
            return _ABSENT
        fields.update(world_size=size, window_id=_manifest.sanitize_text(window))
    return fields


def _load_event(history, load, where, previous):
    history.append(_checkpoint(load, "load", where))
    if "after_step" in load or previous is None or history.count not in history.kept:
        return
    # An immediate save after a restore can ride the preceding record. Move
    # only that marked suffix behind this load, retaining every carrier step.
    start, end = previous
    later = []
    for key in range(end, start, -1):
        save = history.kept.get(key)
        if not save or save.get("after_load") is not True or save.get("saved_after_step") != save["step"]:
            break
        later.append(key)
    for key in reversed(later):
        history.kept[key] = history.kept.pop(key)


def _observe_setup(order, record, run_id):
    """Keep first appearance, including scalar-only starts, independent of the training timeline."""
    attempt = record.get("attempt", 0)
    if record.get("rank", 0) == 0 and _ev_records.run_of(record) == run_id and type(attempt) is int:
        order.setdefault(attempt, len(order))


def _stored_subsequence(observed, order):
    """Records can omit attempts, but each first appearance must follow the supplied store order."""
    remaining = iter(order)
    return all(attempt in remaining for attempt in observed)


def _setup_rows(path, run_id):
    """Stream valid identities from a discovered file outside the training selection."""
    from .identity import MalformedRecordError, check

    for _, row in _ev_records._jsonl_lines(path):
        if row is None or _ev_records.run_of(row) != run_id or row.get("rank", 0) != 0:
            continue
        try:
            check(row)
        except MalformedRecordError:
            continue
        yield row


class _LocalSetup:
    """Rank-zero first appearances by input file and run, scoped to one reading."""

    def __init__(self, paths):
        self._files = dict.fromkeys(paths)

    @classmethod
    def for_run(cls, run):
        """Membership precedes training selection. Any of the run's files can hold several ranks."""
        from .runs_find import _setup_files

        files = _setup_files(run)
        if not files or 0 in (run.get("other_writers") or {}):
            return None
        return cls(files)

    def observe(self, path, records):
        """Observe physical inputs once, including scalar starts, before training selection.
        A failed read supplies no rows and must not be retried within this reading.
        """
        if path not in self._files:
            return
        runs = self._files[path] = {}
        for record in records:
            attempt = record.get("attempt", 0)
            if record.get("rank", 0) == 0 and type(attempt) is int:
                attempts = runs.setdefault(_ev_records.run_of(record), {})
                if attempt not in attempts:
                    attempts[attempt] = _ev_system._number(record.get("ts"))

    def order(self, run_id, rank=None):
        """Complete the actual rank's setup inputs even when training skipped a run member."""
        if rank not in (None, 0):
            return ()
        for path, runs in self._files.items():
            if runs is None:
                try:
                    self.observe(path, _setup_rows(path, run_id))
                except OSError:
                    self.observe(path, ())
        files = [runs[run_id] for runs in self._files.values() if run_id in runs]
        if len(files) <= 1:
            return list(files[0]) if files else ()
        firsts = ([{"run_id": run_id, "attempt": a, "ts": ts} for a, ts in file.items()] for file in files)
        info = _ev_records.attempt_order_report(firsts)[run_id, 0]
        if info.get("attempt_order") == "numeric" or info.get("by_number"):
            return None
        return info["order"]


def _steps(records, rank_ends, observations, setup_order, run_id):
    attempts = {}
    found, plans, previous = _Timeline(), {}, {}
    fields = ("batch_plan", "resume_position", "weights_not_read", "slices", "loss_weighting")
    events = {name: _Timeline() for name in ("checkpoint", *fields)}
    unread = set()
    for record in records:
        step = record.get("step")
        if type(step) is not int:
            continue
        if setup_order is not None:
            _observe_setup(setup_order, record, run_id)
        if record.get("seq") is not None:
            continue
        observations.add(record)
        rank, attempt = record.get("rank", 0), record.get("attempt", 0)
        order = attempts.setdefault(rank, {})
        order.setdefault(attempt, len(order))
        columns = record.get(COLUMNS_NOT_READ)
        if isinstance(columns, ColumnsNotRead):
            if "data_json" in columns:
                unread.add("datasets")
            if "checkpoint_json" in columns:
                unread.add("checkpoints")
            if "extra_json" in columns:
                unread.update(fields)
        where = {"rank": rank, "attempt": attempt, "step": step}
        followed = previous.pop((rank, attempt), None)
        if "checkpoint" in record:
            # Two consecutive records can have the same step. Bound the preceding
            # record's events by their sequence numbers, independent of the step.
            start = events["checkpoint"].count
            load = _data._load(record)
            for note in _data.record_saves(record):
                # A normal load precedes its carrier step. A load at close followed the step.
                position = note.get("after_step", step)
                if load is not None and (note.get("after_load") is True or
                                         ("after_step" not in load and type(position) is int and position >= step)):
                    _load_event(events["checkpoint"], load, where, followed)
                    load = None
                events["checkpoint"].append(_checkpoint(note, "save", where))
            if load is not None:
                _load_event(events["checkpoint"], load, where, followed)
            previous[rank, attempt] = start, events["checkpoint"].count
        for name in fields:
            if name not in record:
                continue
            if name == "weights_not_read" and not isinstance(record[name], dict):
                unread.add(name)
                continue
            value = _object(record[name])
            if name == "resume_position":
                value = _ev_records.resume_position(record)
                if value.get("state") == "not_checked":
                    unread.add(name)
                    continue
            if name == "slices":
                value = _ev_whole.label_of(record)
                if value is None:
                    unread.add(name)
                    continue
            if name == "batch_plan":
                plan = _ev_batch.read_plan(record)
                if plan is None:
                    value = _ABSENT
                else:
                    count = plan["completed"] if plan["known"] is not False else None
                    statement = (plan["digest"], plan["world_size"], plan["known"], count)
                    if plans.get((rank, attempt)) == statement:
                        continue
                    plans[rank, attempt] = statement
                    value = {"v": 1, "digest": plan["digest"], "plan": plan["plan"], "completed": plan["completed"]}
                    if plan["world_size"] is not None:
                        value["world_size"] = plan["world_size"]
                    if plan["known"] is not None:
                        value["completed_known"] = plan["known"]
            if name == "loss_weighting":
                if value.get("state") == "not_checked":
                    reason = value.get("reason")
                    if reason not in (_ev_loss.SCOPE, _ev_loss.PRECISION, _ev_loss.WINDOW,
                                      _ev_loss.INVALID, _ev_loss.RANGE, _ev_loss.RANKS):
                        reason = _ev_loss.INVALID
                    events[name].append(_fact("step.loss_weighting", scope="step", at=f"step:{step}", **where,
                                              missing="not_declared", recorded_state="not_checked", detail=reason))
                    continue
                value = _weighting(value)
            state = "declared" if name in ("batch_plan", "loss_weighting") else "observed"
            cleaned = _manifest._plain(value) if value is not _ABSENT else _ABSENT
            events[name].append(_fact(f"step.{name}", cleaned, scope="step", at=f"step:{step}",
                                      missing="read_error", state=state, **where))
        for source, ds in _datasets(record):
            _dataset_event(found, source, _object(ds), where, order[attempt])
    revisions = {}
    for entry in found.kept.values():
        if "value" in entry["revision"]:
            key = (entry["rank"], entry["name"].get("value"), entry["config"].get("value"), entry["split"].get("value"))
            revisions.setdefault(key, set()).add(entry["revision"]["value"])
    result = {}
    events["data.dataset"] = found
    for name, rows in events.items():
        key = {"checkpoint": "checkpoints", "data.dataset": "datasets"}.get(name, name)
        result[key] = rows.fact("step." + name)
        if key in unread:
            result[key].update(reason_code="read_error", detail="a stored column could not be read")
    if found.count:
        changed = any(len(revs) > 1 for revs in revisions.values())
        if changed or not result["datasets"].get("omitted"):
            result["datasets"]["revision_changed"] = changed
    latest = {rank: next(reversed(order)) for rank, order in attempts.items()}
    fallbacks = [{"rank": rank, "attempt": attempt} for rank, attempt in latest.items()
                 if attempt is not None and (end := _object((rank_ends or {}).get(rank))).get("attempt") == attempt
                 and end.get("pinned_flush_fallback") is True]
    result["pinned_flush_fallback"] = _fact("rank_end.pinned_flush_fallback", True if fallbacks else _ABSENT,
                                            scope="rank", at="close", ranks=fallbacks)
    return result


def batch_plan_comparison(timeline):
    """Compare the plans across attempts without treating a session ID or completed count as a setting."""
    if "reason_code" in timeline:
        return timeline
    plans = []
    for event in timeline["value"]:
        plan = _object(event.get("value"))
        if not plan.get("digest") or not isinstance(plan.get("plan"), dict):
            return {"reason_code": event.get("reason_code", _OLDER)}
        entry = {"rank": event["rank"], "digest": plan["digest"], "plan": plan["plan"]}
        if not plans or plans[-1] != entry:
            plans.append(entry)
    return {"value": plans}


def dataset_comparison(timelines):
    """A partial identity can explain a missing observation only in its own run and scope."""
    facts, known, incomplete = {}, {}, {}
    for label, timeline in timelines.items():
        if "reason_code" in timeline:
            facts[label] = timeline
            continue
        entries = {}
        gaps = incomplete[label] = []
        fact = facts[label] = {}
        for event in timeline["value"]:
            item = {k: event[k] for k in ("rank", "attempt_index", "first_observed_step")}
            item.update({k: event[k]["value"] for k in _DATASET if "value" in event[k]})
            reason = next((event[k]["reason_code"] for k in _DATASET if event[k]["state"] == "redacted"), None)
            if reason or "name" not in item or "revision" not in item:
                fact["partial"] = reason or event["revision"].get("reason_code") or event["name"]["reason_code"]
                gaps.append(item)
            else:
                entries[json.dumps(item, sort_keys=True)] = item
        if entries:
            known[label] = entries
            fact["value"] = [entries[key] for key in sorted(entries)]
        else:
            fact["reason_code"] = fact.get("partial", "not_declared")

    # Only common known fields can conflict. A missing split or config
    # can explain a one-sided identity just as a missing revision can.
    changed = False
    for label, entries in known.items():
        candidates = [*entries.values(), *incomplete[label]]
        for other, observed in known.items():
            for key in observed.keys() - entries.keys():
                item = observed[key]
                match = next((row for row in candidates
                              if all(row[k] == item[k] for k in row.keys() & item.keys())), None)
                if match is None:
                    changed = True
                    continue
                if item.keys() - match.keys():
                    facts[label].setdefault("partial", "not_declared")
                if match.keys() - item.keys():
                    facts[other].setdefault("partial", "not_declared")
    return facts, changed

def _settings(doc, source_kind, missing, ranks, by_rank, starts, evidence, observations):
    block = numerical_settings(doc)
    source = "manifest.numerical_settings"
    result = {"settings": {key: _reading(f"{source}.{key}", entry, missing, scope="rank", rank=0)
                           for key, entry in _object(block.get("settings")).items()}}
    if "omitted_reason" in block:
        result["omitted"] = _fact(source, missing=block["omitted_reason"])
    if block.get("earlier_starts_not_recorded") is True:
        result["earlier_starts_not_recorded"] = _fact(source + ".earlier_starts_not_recorded", True,
                                                      rank=0, reason_code=_OLDER)
    if not result["settings"]:
        result["unavailable"] = _reading(source, block, missing, scope="rank", rank=0)
    if starts:
        result["starts_differ"] = _fact(source + ".earlier_starts", starts, rank=0)
    if type(block.get("starts")) is int:
        result["starts"] = _fact(source + ".starts", block["starts"], rank=0)
    world = doc.get("world_size")
    multi = len(ranks) > 1 or (type(world) is int and world > 1) or any(r > 0 for r in ranks)
    if not multi:
        return result
    complete = type(world) is not int or (len(ranks) == world and ranks == list(range(world)))
    table = (_ev_provenance_replica.settings(evidence, ranks, observations, source_kind)
             if complete and not evidence.get("unknown_ranks") else [])
    # Startup sidecars and step observations answer different questions.
    # Keep both when available, even when a sidecar could not read a flag.
    local = replica = None
    if by_rank:
        if _bounded(by_rank, _HISTORY_BYTES) is _ABSENT:
            local = _fact("local.rank_settings", scope="rank", missing=_CUT)
        elif by_rank.get("compared_with_rank_0"):
            local = _fact("local.rank_settings", by_rank, scope="rank")
        else:
            local = _fact("local.rank_settings", scope="rank", **by_rank,
                          missing="read_error" if by_rank.get("not_comparable") else missing)
    streamed = source_kind == "store"
    if table:
        replica = _fact("replica.settings", table, scope="step", at=f"step:{table[0]['step']}")
    elif streamed or observations.omitted:
        replica = _fact("replica.settings", scope="rank",
                        missing="streamed_rank_settings_unavailable" if streamed else _CUT)
    if replica and observations.omitted:
        replica["history_incomplete"] = True
        if table:
            replica["reason_code"] = _CUT

    coverage = "rank_0_only" if block["recorded"] else "unavailable"
    if local and "value" in local:
        fact = local
        coverage = "local" if complete and by_rank["compared_with_rank_0"] == [r for r in ranks if r > 0] else "partial"
        if replica:
            result["replica_settings"] = replica
    elif replica:
        fact = replica
        if "value" in replica:
            coverage = "replica"
        if local:
            result["local_rank_settings"] = local
    else:
        fact = local or _fact("local.rank_settings", scope="rank", missing=missing)
    result.update(rank_settings_coverage=coverage, rank_divergence=fact)
    return result


def _checkpoint(note, event, where):
    """The save's position belongs to the save. Its carrier is a separate observation."""
    components = ("model", "optimizer", "scheduler", "scaler", "rng", "data")
    item = {**where, "event": event, "source": "step.checkpoint." + event, "scope": "step",
            "observed_at": f"step:{where['step']}", "state": "observed",
            "folder_recorded": isinstance(note.get("folder"), str),
            "components": [name for name in components if name in _object(note.get("components"))]}
    positions = ("after_step",) if event == "save" else ("saved_after_step", "after_step")
    for key in positions:
        if key in note and (note[key] is None or type(note[key]) is int):
            item["saved_after_step" if event == "save" else key] = note[key]
    if event == "save" and type(note.get("after_load")) is bool:
        item["after_load"] = note["after_load"]
    if _valid_layout(note.get("layout")):
        item["layout"] = note["layout"]
    for key, fields in (("counters", (*_data.EXACT_COUNTERS, *_data.NEAR_COUNTERS, "epoch")),
                        ("shares_live", components)):
        if isinstance(note.get(key), dict):
            item[key] = {k: v for k, v in note[key].items() if k in fields and type(v) is int}
    tensors = _object(note.get("tensors"))
    if tensors:
        counts = ("model", "trainable", "matched", "checkpoint")
        item["tensors"] = {k: v for k, v in tensors.items() if k in counts and type(v) is int}
        if tensors.get("refused") in ("unreadable", "short_file", "header_too_large", "header_past_end", "not_utf8",
                                      "not_json", "not_an_object", "bad_entry", "bad_index", "shard_absent",
                                      "duplicate_tensor", "too_many_files", "too_many_header_bytes", "no_tensors"):
            item["tensors"]["refused"] = tensors["refused"]
    for key in ("contents", "tensors"):
        coverage = _object(note.get(key))
        if coverage.get("state") in ("compared", "unavailable"):
            item.setdefault(key, {})["state"] = coverage["state"]
            why = coverage.get("why")
            if why in ("remote", "missing", "unreadable", "layout", "folder", "error", "model_not_readable",
                       "ambiguous", "weak_match", "not_identified", "names_differ"):
                item[key]["why"] = why
            elif why is not None:
                item[key]["why"] = "read_error"
    for key, digest in (("adapter_config_hash", _object(tensors.get("adapter_config")).get("hash")),
                        ("state_id", note.get("state_id"))):
        if isinstance(digest, str) and re.fullmatch("[0-9a-f]{16}", digest):
            item[key] = digest
    config = _object(note.get("resume_config"))
    saved = config if event == "save" else _object(config.get("checkpoint"))
    ident = saved.get("id")
    # State IDs are local to an attempt. Only the explicit sidecar can identify the saved configuration.
    item["identity"] = _fact("checkpoint.resume_config.id",
                             ident if isinstance(ident, str) and re.fullmatch("[a-f0-9]{16}", ident) else _ABSENT,
                             scope="step", at=item["observed_at"], missing="not_declared", **where)
    if config:
        snapshot = {k: config[k] for k in ("v", "fields", "sidecar", "state", "why", "digest", "refused",
                                          "dropped", "overridden", "defaults", "allowed") if k in config}
        if event == "load" and saved:
            snapshot["checkpoint"] = {k: v for k, v in saved.items()
                                      if k in ("after_step", "attempt", "rank", "world_size") and type(v) is int}
        item["resume_config"] = _manifest._plain(snapshot)
        for name in ("saved", "current"):
            fields = _resume.checked_fields(config.get(name))
            if fields is None:
                continue
            sources = _object(config.get(name + "_sources"))
            selected = item["resume_config"][name] = {}
            for key, value in fields.items():
                source = sources.get(key)
                source = source if source in _resume.SOURCES else "unknown"
                selected[key] = _fact(f"resume_config.{name}.{key}[{source}]", value, scope="step",
                                      state="declared" if source == "given" else "observed",
                                      at=item["observed_at"], **where)
    return item
