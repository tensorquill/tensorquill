"""Rank-local parameter slices. Whole-parameter readings cannot establish these values."""

from dataclasses import dataclass
import re
import sys
from typing import Any, Mapping, NotRequired, TypedDict


@dataclass(frozen=True)
class ExpertParameter:
    """Declare ownership of one named parameter for init(expert_parameters=...).

    A stacked tensor has shape [experts, out, in]. For a packed low-rank
    adapter use lora_a for [experts * rank, in] or lora_b for [out, rank * experts]
    with expert varying fastest on B. Use lora_b_grouped only for verified
    consecutive groups of rank columns per expert. Supply expert_ids in local order when
    only some of the n_experts are present. Never declare a shared factor.
    """

    n_experts: int
    layout: str = "stacked"
    expert_ids: tuple[int, ...] | None = None


MAX_SLICES = 1024
MAX_PARAMETERS = 32
MAX_NAME_BYTES = 256
MAX_ELEMENTS = 1 << 24


def valid_ids(total, ids):
    return (type(total) is int and 1 <= total <= 2**31 - 1
            and 0 < len(ids) <= min(total, MAX_SLICES)
            and all(type(i) is int and 0 <= i < total for i in ids) and len(set(ids)) == len(ids))


class ExpertReading(TypedDict):
    source: str
    layout: str
    n_experts: int
    expert_ids: list[int]
    elements: int
    grad_l2: list[float | None]
    weight_l2: list[float | None]
    update_rms: list[float | None]
    missing: dict[str, str]


class Refusal(TypedDict):
    reason: str


class ExpertEvidence(TypedDict):
    v: int
    scope: str
    status: str
    reason: NotRequired[str]
    parameters: dict[str, ExpertReading | Refusal]
    omitted: int
    timing: dict[str, str]
    units: dict[str, str]


_UNITS = {"grad_l2": "gradient_l2", "weight_l2": "parameter_l2", "update_rms": "parameter_rms"}
_TIMING = {"grad_l2": "optimizer_pre", "weight_l2": "step_commit", "update_rms": "optimizer_pre_to_post"}
_REASONS = {
    "grad_l2": ("frozen", "missing_gradient", "optimizer_not_observed", "unsupported", "nonfinite"),
    "weight_l2": ("nonfinite",),
    "update_rms": ("frozen", "optimizer_not_observed", "skipped", "nonfinite"),
}


def update_gap(record):
    if "step_skipped_part" in record or "step_skipped_not_read" in record:
        return "optimizer_not_observed"
    return "skipped" if record.get("step_skipped") else None


def _valid(sample, gap):
    from .readers import inkling

    if type(sample) is not dict or sample.keys() != ExpertReading.__annotations__.keys():
        return False
    ids, total, elements = sample["expert_ids"], sample["n_experts"], sample["elements"]
    layout, source, missing = sample["layout"], sample["source"], sample["missing"]
    if (type(ids) is not list or not valid_ids(total, ids) or type(elements) is not int
            or not 1 <= elements <= MAX_ELEMENTS or layout not in ("stacked", "lora_a", "lora_b", "lora_b_grouped")
            or type(missing) is not dict or not missing.keys() <= _UNITS.keys()
            or (source != "explicit" and (not inkling._valid_source(source, layout)
                                          or len(ids) != total or ids != list(range(total))))):
        return False
    for metric in _UNITS:
        values = sample[metric]
        if type(values) is not list or len(values) != len(ids):
            return False
        absent = values.count(None)
        if absent:
            reason = missing.get(metric)
            if reason not in _REASONS[metric] or absent < len(ids) and reason != "nonfinite":
                return False
        elif metric in missing:
            return False
        for value in values:
            if value is not None and (type(value) not in (float, int) or not 0 <= value <= sys.float_info.max):
                return False
    if gap:
        return missing.get("update_rms") == gap
    return (missing.get("update_rms") != "skipped"
            and (missing.get("grad_l2") == "frozen") == (missing.get("update_rms") == "frozen"))


def expert_parameters(record: Mapping[str, Any]) -> ExpertEvidence:
    """Read one training row. Keep its rank, step and attempt when presenting or comparing the result."""
    return _project(record, update_gap(record))


def _project(record: Mapping[str, Any], gap: str | None) -> ExpertEvidence:
    from .capture_names import settled

    result: ExpertEvidence = {"v": 1, "scope": "rank", "status": "not_checked", "parameters": {},
                              "omitted": 0, "timing": dict(_TIMING), "units": dict(_UNITS)}
    if "expert_parameters" not in record:
        result["reason"] = "absent"
        return result
    result["reason"] = "invalid"
    block = record["expert_parameters"]
    skipped = record.get("step_skipped", False)
    if (type(block) is not dict or record.get("seq") is not None or type(skipped) is not bool
            or type(block.get("v")) is not int or block["v"] != 1 or block.get("scope") != "rank"
            or type(block.get("omitted")) is not int or not 0 <= block["omitted"] <= 2**31 - 1
            or type(block.get("parameters")) is not dict or len(block["parameters"]) > MAX_PARAMETERS):
        return result
    params = block["parameters"]
    required = {"v", "scope", "parameters", "omitted"}
    if not params and not block["omitted"]:
        if block.keys() == required | {"reason"} and block["reason"] == "unsupported":
            result["reason"] = "unsupported"
        return result
    if block.keys() != required:
        return result
    partial = shard = False
    slices = elements = 0
    for name, sample in params.items():
        if (type(name) is not str or not name or len(name.encode("utf-8", "surrogatepass")) > MAX_NAME_BYTES
                or settled(name) != name):
            return result
        if sample in ({"reason": "unsupported"}, {"reason": "unreadable"}):
            partial = True
            continue
        if not _valid(sample, gap):
            return result
        count = len(sample["expert_ids"])
        slices += count
        elements += count * sample["elements"]
        if slices > MAX_SLICES or elements > MAX_ELEMENTS:
            return result
        shard |= count != sample["n_experts"]
        partial |= bool(sample["missing"])
    result.update(parameters=params, omitted=block["omitted"])
    if record.get("capture_stopped"):
        result["reason"] = "stopped"
    elif block["omitted"]:
        result["reason"] = "omitted"
    elif shard:
        result["reason"] = "incomplete_shard"
    elif partial:
        result["reason"] = "partial"
    else:
        result.pop("reason")
        result["status"] = "measured"
    return result


def checked_experts(value: Any) -> ExpertEvidence | None:
    """Revalidate a stored projection and its public label alphabet before forwarding."""
    if (type(value) is not dict or not value.keys() <= ExpertEvidence.__annotations__.keys()
            or type(value.get("parameters")) is not dict or len(value["parameters"]) > MAX_PARAMETERS):
        return None
    params = value["parameters"]
    gap = None
    for name, sample in params.items():
        if (type(name) is not str or len(name) > 160 or not re.fullmatch(r"[\w./-]+", name)
                or any(part in ("", ".", "..") for part in name.split("/"))
                or type(sample) is not dict or type(sample.get("missing", {})) is not dict):
            return None
        missing = sample.get("missing", {})
        update = missing.get("update_rms")
        # A frozen gradient only loses its frozen update reason on a step-wide gap.
        if update == "skipped" or (update == "optimizer_not_observed" and missing.get("grad_l2") == "frozen"):
            gap = update
    raw = {key: value.get(key) for key in ("v", "scope", "omitted", "parameters")}
    reason = value.get("reason")
    if reason == "unsupported":
        raw["reason"] = reason
    projected = _project({"expert_parameters": raw, "capture_stopped": reason == "stopped"}, gap)
    if not params and reason in ("absent", "invalid"):
        projected = expert_parameters({} if reason == "absent" else {"expert_parameters": None})
    return projected if projected == value else None
