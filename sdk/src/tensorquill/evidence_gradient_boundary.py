"""A first non-finite update, matched to a declared physical stack at report time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from . import capture_context, manifest as _manifest
from . import evidence_clipping as _clipping
from . import evidence_common as _common
from . import evidence_health as _health
from . import evidence_experts as _experts
from . import evidence_passes as _passes
from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead


_LAYOUT = "tensorquill_gradient_layout"
_BLOCKS = 256
_PARAMETERS = 1024


@dataclass(frozen=True)
class Observation:
    run_id: str
    rank: int
    attempt: int
    step: int
    timing: str
    forward: set[str]
    norms: dict[str, bool]
    repeated_block: str | None
    reason: str | None


def _name(name):
    return capture_context._name(name) and len(name) <= 128


def _recorded_name(name):
    """Use the same underlying string as a stored Arrow map key."""
    return str.__str__(name) if issubclass(type(name), str) else None


def _coverage(record, forward, norms):
    if (record.get("capture_stopped") or record.get("grads_not_read")
            or isinstance(record.get(COLUMNS_NOT_READ), ColumnsNotRead)):
        return "incomplete_coverage"
    if record.get("layers_selected") == 0 or record.get("layers_not_read"):
        return "forward_unavailable"
    if "numerical_context" in record:
        context, _ = _health._context(record)
        if not context or context.get("post_complete") is False:
            return "incomplete_coverage"
    if "expert_parameters" in record:
        experts = _experts.expert_parameters(record)
        if experts.get("reason") == "invalid" or any(
                "expert_ids" in item and len(item["expert_ids"]) != item["n_experts"]
                for item in experts["parameters"].values()):
            return "incomplete_coverage"
    layers, repeated = _health._observations(record, "layers")
    if repeated or len(layers) > _BLOCKS:
        return "forward_unavailable"
    for name, stats in layers.items():
        name = _recorded_name(name)
        if name in forward or not _name(name) or not isinstance(stats, Mapping):
            return "forward_unavailable"
        values = [_common._wire_float(stats.get(k)) for k in ("mean", "std", "abs_max", "zero_frac")]
        if any(_common._is_non_finite(x) for x in values):
            return "non_finite_forward"
        if not all(type(x) is float for x in values) or min(values[1:]) < 0 or values[3] > 1:
            return "forward_unavailable"
        forward.add(name)
    gradients, repeated = _health._observations(record, "grad_norms")
    if repeated or len(gradients) > _PARAMETERS:
        return "incomplete_coverage"
    for name, norm in gradients.items():
        name = _recorded_name(name)
        value = _common._wire_float(norm)
        if (name in norms or not _name(name) or type(value) is not float
                or value < 0 and not _common._is_non_finite(value)):
            return "incomplete_coverage"
        norms[name] = _common._is_non_finite(value)
    return None


def observe(record, bad_loss, bad_layers):
    """Keep coverage and finite/non-finite membership only, never the original record."""
    context = capture_context.checked(record.get("diagnostic_context"))
    timing = (context and context["timing"]) or "unknown"
    forward, norms = set(), {}
    if bad_loss:
        reason = "non_finite_loss"
    elif bad_layers:
        reason = "non_finite_forward"
    else:
        outcome = _clipping._application(record)[0]
        if context and context["outcome"] is not None and context["outcome"] != outcome:
            reason = "incomplete_coverage"
        elif outcome != "applied":
            reason = "skipped_update" if outcome == "skipped" else "incomplete_coverage"
        else:
            reason = _coverage(record, forward, norms)
    repeated_block = None
    if not reason and "passes" in record:
        visits = _passes.pass_diagnostics(record)
        if (not visits or not _name(visits.get("block")) or not all(visits["forwards"])
                or set(visits["not_checked"]) - {"population_unverified", "unknown_expectation", "zero_baseline"}):
            reason = "forward_unavailable"
        elif any(count > 1 for count in visits["forwards"]):
            repeated_block = visits["block"]
    return Observation(record.get("run_id"), record.get("rank", 0), record.get("attempt", 0),
                       record["step"], timing, forward, norms, repeated_block, reason)


def _missing(reason):
    return {"status": "unavailable", "reason": reason}


def _blocks(layout):
    _fields(layout, "v kind scope attempt blocks")
    _require(type(layout["v"]) is int and layout["v"] == 1 and layout["kind"] == "sequential"
             and layout["scope"] == "full" and (layout["attempt"] == "all" or _number(layout["attempt"])))
    blocks = layout["blocks"]
    _require(type(blocks) is list and 2 <= len(blocks) <= _BLOCKS)
    layers, owners = set(), {}
    for index, block in enumerate(blocks):
        _require(type(block) is dict)
        _fields(block, "index layer trainable frozen" + (" shared" if "shared" in block else ""))
        layer = block["layer"]
        _require(_name(layer) and layer not in layers and _number(block["index"]) and block["index"] == index
                 and type(block.get("shared", False)) is bool)
        layers.add(layer)
        for field in ("trainable", "frozen"):
            names = block[field]
            _require(type(names) is list and len(owners) + len(names) <= _PARAMETERS)
            for name in names:
                _require(_name(name) and name not in owners)
                owners[name] = layer
        _require(block["trainable"])
    for name in (*layers, *owners):
        # The declaration establishes ownership. A conflicting nested path makes it ambiguous.
        for i, char in enumerate(name):
            if char == "." and name[:i] in layers:
                _require(owners.get(name) == name[:i])
    _require(sum(map(len, _manifest._config_chunks({_LAYOUT: layout}))) <= _manifest._CONFIG_BYTES)
    return blocks


def _compatible(blocks, names):
    layers = tuple(block["layer"] + "." for block in blocks)
    declared = {name for block in blocks for name in block["trainable"]}
    return (not any(name not in declared and name.startswith(layers) for name in names)
            and not any(name in names for block in blocks for name in block["frozen"]))


def _locate(sample, blocks):
    if not _compatible(blocks, sample.norms):
        return _missing("incomplete_coverage")
    prefix = expected = observed = frozen = failures = 0
    examples = []
    for index, block in enumerate(blocks):
        if block["layer"] not in sample.forward:
            return _missing("forward_unavailable")
        names = block["trainable"]
        bad = [name for name in names if sample.norms.get(name)]
        count = sum(name in sample.norms for name in names)
        if bad:
            if index != prefix:
                return _missing("no_boundary")
            prefix += 1
            examples.extend(bad[:3 - len(examples)])
        elif count != len(names):
            return _missing("incomplete_coverage")
        expected += len(names)
        observed += count
        failures += len(bad)
        frozen += len(block["frozen"])
    if not 0 < prefix < len(blocks):
        return _missing("no_boundary")
    return dict(status="observed", affected=[0, prefix - 1], finite=[prefix, len(blocks) - 1],
                boundary=[prefix - 1, prefix], timing=sample.timing, examples=examples,
                shared=any(block.get("shared", False) or block["layer"] == sample.repeated_block for block in blocks),
                coverage=dict(blocks=len(blocks), expected=expected, observed=observed, frozen=frozen,
                              non_finite=failures))


def project(sample, manifest, occurrences, sliced_attempt):
    config = _common._object(manifest or {}, "config")
    if (_LAYOUT not in config or not _name(sample.run_id)
            or not all(map(_number, (sample.rank, sample.attempt, sample.step)))):
        return {}
    layout = config[_LAYOUT]
    try:
        blocks = _blocks(layout)
    except ValueError:
        blocks = None
    if sample.reason:
        value = _missing(sample.reason)
    elif occurrences.get((sample.rank, sample.attempt, sample.step)) != 1:
        value = _missing("ambiguous_step")
    elif not blocks:
        value = _missing("layout_unavailable")
    elif manifest.get("run_id") != sample.run_id or layout["attempt"] not in ("all", sample.attempt):
        value = _missing("identity_mismatch")
    elif sliced_attempt == sample.attempt:
        value = _missing("incomplete_coverage")
    else:
        value = _locate(sample, blocks)
    return {"gradient_boundary": dict(run_id=sample.run_id, rank=sample.rank, attempt=sample.attempt,
                                      step=sample.step, value=value)}


_REASONS = {"evidence_missing", "ambiguous_step", "layout_unavailable", "incomplete_coverage",
            "forward_unavailable", "non_finite_forward", "non_finite_loss", "skipped_update",
            "no_boundary", "identity_mismatch"}


def _require(condition):
    if not condition:
        raise ValueError("unverified gradient boundary")


def _fields(value, names):
    _require(type(value) is dict and value.keys() == set(names.split()))


def _number(value):
    return type(value) is int and 0 <= value < 2**53


def _gradient_names(incident, counts):
    """Count the in-span finite readings and all non-finite parameters against the same map limit."""
    gradients = incident.get("gradients")
    _require(type(gradients) is list and len(gradients) <= _PARAMETERS + 1)
    names = set(map(_recorded_name, gradients))
    _require(len(names) == len(gradients))
    names.discard("<total before clipping>")
    failures = counts["non_finite"]
    _require(failures <= len(names) and len(names) + counts["observed"] - failures <= _PARAMETERS)
    _require(all(map(_name, names)))
    return names


def _check_value(value, incident, batch):
    _require(type(value) is dict)
    if value.get("status") == "unavailable":
        _fields(value, "status reason")
        _require(value["reason"] in _REASONS)
        return
    _fields(value, "status affected finite boundary coverage examples timing shared")
    _require(value["status"] == "observed" and type(value["shared"]) is bool
             and value["timing"] in ("optimizer_pre", "unknown"))
    _require(incident.get("layers") == [] and "training_loss" not in incident
             and incident.get("step_skipped", False) is False and batch["step_skipped"] is not True)
    counts = value["coverage"]
    _fields(counts, "blocks expected observed frozen non_finite")
    _require(all(map(_number, counts.values())))
    for key in ("affected", "finite", "boundary"):
        pair = value[key]
        _require(type(pair) is list and len(pair) == 2 and all(map(_number, pair)))
    blocks, prefix = counts["blocks"], value["finite"][0]
    _require(0 < prefix < blocks <= _BLOCKS and value["affected"] == [0, prefix - 1]
             and value["finite"] == [prefix, blocks - 1] and value["boundary"] == [prefix - 1, prefix])
    failures = counts["non_finite"]
    _require(prefix <= failures and failures + blocks - prefix <= counts["observed"] <= counts["expected"]
             and counts["expected"] + counts["frozen"] <= _PARAMETERS)
    examples = value["examples"]
    names = _gradient_names(incident, counts)
    _require(type(examples) is list and len(examples) == min(failures, 3) and all(map(_name, examples))
             and len(set(examples)) == len(examples) and all(name in names for name in examples))


def authorized(block, manifest, incident):
    """Check a validated saved proof against the layout without inferring any unrecorded readings."""
    value = block["value"]
    if value["status"] == "unavailable":
        return True
    try:
        layout = manifest["config"][_LAYOUT]
        blocks = _blocks(layout)
        _require(manifest["run_id"] == block["run_id"] and layout["attempt"] in ("all", block["attempt"]))
        counts = value["coverage"]
        _require(counts["blocks"] == len(blocks))
        _require(counts["expected"] == sum(len(b["trainable"]) for b in blocks))
        _require(counts["frozen"] == sum(len(b["frozen"]) for b in blocks))
        _require(value["shared"] or not any(b.get("shared") for b in blocks))
        names = _gradient_names(incident, counts)
        _require(_compatible(blocks, names))
        prefix = value["finite"][0]
        failed = []
        for i, declared in enumerate(blocks):
            bad = [name for name in declared["trainable"] if name in names]
            _require(bool(bad) == (i < prefix))
            failed.extend(bad)
        suffix = sum(len(b["trainable"]) for b in blocks[prefix:])
        return (len(failed) == counts["non_finite"] and value["examples"] == failed[:3]
                and len(failed) + suffix <= counts["observed"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def _rank_incident(evidence):
    incidents = evidence.get("incidents")
    if isinstance(incidents, list):
        hits = [item for item in incidents if isinstance(item, Mapping) and item.get("kind") == "non_finite"]
        if len(hits) == 1:
            return hits[0]
    return None


def matching(evidence, incident, rank, attempt):
    """Select only one verified saved projection at the owning incident's coordinates."""
    try:
        step = incident["step"]
        _require(incident["kind"] == "non_finite" and all(map(_number, (rank, attempt, step))))
        batch = _common._saved_batch(incident.get("batch"), rank, step)
        _require(batch is not None and batch["attempt"] == attempt)
        run = evidence["run_id"]
        _require(_name(run))
        if "run" in evidence:
            _require(evidence["run"]["run_id"] == run)
        if "rank" in evidence:
            _require(evidence["rank"] == rank and _number(evidence["rank"]))
        if "gradient_boundary_by_rank" in evidence:
            _require("gradient_boundary" not in evidence and "incidents" not in evidence)
            groups = evidence["incident_groups"]
            _require(type(groups) is list)
            group, = (item for item in groups if item["incident"]["kind"] == "non_finite"
                      and (item["incident_rank"] == rank or rank in item["ranks"]))
            ranks = group["ranks"]
            _require(type(ranks) is list and all(map(_number, ranks)) and ranks.count(rank) == 1)
            _require(_number(group["incident_rank"]) and group["incident_rank"] == rank
                     and group["incident"] == incident)
            entries = evidence["gradient_boundary_by_rank"]
            _require(type(entries) is list)
            block = None
            for entry in entries:
                _fields(entry, "rank gradient_boundary")
                _require(_number(entry["rank"]))
                if entry["rank"] == rank:
                    _require(block is None)
                    block = entry["gradient_boundary"]
                    _require(type(block) is dict)
        else:
            _require("rank" in evidence and "incident_groups" not in evidence and _rank_incident(evidence) == incident)
            block = evidence["gradient_boundary"]
        _fields(block, "run_id rank attempt step value")
        _require(block["run_id"] == run and incident.get("run_id", run) == run)
        for key, coordinate in (("rank", rank), ("attempt", attempt), ("step", step)):
            _require(_number(block[key]) and block[key] == coordinate)
            _require(_number(incident.get(key, coordinate)) and incident.get(key, coordinate) == coordinate)
        _check_value(block["value"], incident, batch)
        return block
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def rank_block(evidence):
    """Revalidate a single rank's saved block before passing it to a reader."""
    incident = _rank_incident(evidence)
    if "gradient_boundary" not in evidence or incident is None:
        return None
    attempt = _common._object(incident, "batch").get("attempt")
    return matching(evidence, incident, evidence.get("rank"), attempt)


def read(evidence: dict[str, Any], incident, rank, attempt):
    """Return the measured boundary or a bounded, explicit reason for withholding it."""
    if "gradient_boundary" not in evidence and "gradient_boundary_by_rank" not in evidence:
        return _missing("evidence_missing")
    block = matching(evidence, incident, rank, attempt)
    return block["value"] if block else _missing("identity_mismatch")
