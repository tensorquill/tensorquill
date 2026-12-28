"""Numerical settings observed together on a complete replica group at a step."""

from __future__ import annotations

import math
from itertools import islice

from . import evidence_replica as _ev_replica
from . import manifest as _manifest

_LISTED = 8
_OLDER = "not_recorded_older_sdk"
_CUT = "field_truncated_size_limit"


def _safe_name(name):
    return (isinstance(name, str) and 0 < len(name) <= 192 and name not in _manifest._REDACTIONS
            and not _manifest._secret_key(name) and _manifest.sanitize_text(name) == name)


def _reading(entry):
    if not isinstance(entry, dict) or "not_read" in entry or "value" not in entry:
        return "read_error" if entry is not None else _OLDER
    if "cut_from_length" in entry:
        return _CUT
    value = entry["value"]
    if isinstance(value, str):
        if len(value) > 256 or value.startswith("<cut:") or value == "<truncated>":
            return _CUT
        clean = _manifest.sanitize_text(value)
        if clean in _manifest._REDACTIONS or clean != value:
            return _manifest._REDACTIONS.get(clean, "redacted_signed_url")
    elif value is not None and type(value) not in (int, bool) and not (isinstance(value, float) and math.isfinite(value)):
        return "read_error"
    return {"value": value}


def _readings(table, rank=None):
    """One observation's settings, or one rank's column from a judged difference."""
    if not isinstance(table, dict):
        return {}, 0
    readings = {}
    for name, entry in islice(table.items(), 32):
        if _safe_name(name):
            if rank is not None:
                entry = entry.get(str(rank)) if isinstance(entry, dict) else None
            readings[name] = _reading(entry)
    return readings, len(table) - len(readings)


def _compared(ranks, readings):
    """Compare only flags with measured values on every rank. A failed read is never a value."""
    tables = {n: {} for n in ranks}
    gaps = {}
    for name in sorted({key for table, _ in readings.values() for key in table}):
        entries = {n: readings[n][0].get(name, _OLDER) for n in ranks}
        missing = {str(n): item for n, item in entries.items() if isinstance(item, str)}
        if missing:
            gaps[name] = missing
        else:
            for n in ranks:
                tables[n][name] = entries[n]
    if not tables[ranks[0]]:
        return None
    said = _ev_replica._settings_said(ranks, tables)
    del said["bitwise_expected"]
    if gaps:
        said["not_comparable"] = gaps
    if omitted := sum(count for _, count in readings.values()):
        said["omitted_readings"] = omitted
    return said


class Observations:
    """Keep a bounded sample of settings, never the measured parameters or training records."""

    def __init__(self, ranks):
        self.ranks = ranks
        self.omitted = False
        self.attempts = {}
        self.by_rank = {n: {} for n in ranks}

    def keep(self, samples, key, value):
        """Retain the first sample and the most recent ones. The first may be all a shorter rank shares."""
        samples[key] = value
        if len(samples) > _LISTED:
            del samples[list(samples)[1]]
            self.omitted = True

    def add(self, record):
        raw = _ev_replica._observation(record)
        if raw is None or _ev_replica._extra_json_not_read(record):
            return
        rank, step = record.get("rank"), record.get("step")
        observation = _ev_replica._observation_read({k: raw.get(k) for k in ("v", "launch", "group")})
        launch, group = observation["launch"], observation["group"]
        if type(rank) is not int or rank not in self.by_rank or type(step) is not int or not _safe_name(launch):
            return
        # The first attempt owns the launch even after its settings leave the sample.
        attempt = record.get("attempt", 0)
        if type(attempt) is not int or self.attempts.setdefault((rank, launch), attempt) != attempt:
            return
        held = self.by_rank[rank]
        if (group != self.ranks or not _manifest._valid_world_size(len(group))
                or any(type(n) is not int for n in group)):
            held.pop((step, launch), None)
            return
        self.keep(held, (step, launch), _readings(raw.get("settings")))

    def comparisons(self):
        for key in self.by_rank[self.ranks[0]]:
            members = {n: held[key] for n, held in self.by_rank.items() if key in held}
            if len(members) == len(self.ranks) and (said := _compared(self.ranks, members)):
                yield key, said


def _current(replica, evidence, ranks):
    """A stored settings table belongs to the reports at precisely its covered marks."""
    marks = {}
    counts = {}
    for entry in evidence.get("ranks", ()):
        detection = entry.get("detection") or {}
        attempt, step = detection.get("report_attempt"), detection.get("report_last_step")
        if detection.get("state") != "current" or type(attempt) is not int or type(step) is not int:
            return False
        marks[str(entry["rank"])] = [attempt, step]
        counts[str(entry["rank"])] = detection.get("report_training_parts")
    covers = replica.get("covers")
    return (set(marks) == set(map(str, ranks)) and covers == marks and _ev_replica._covers_parts(replica, counts)
            and all(type(n) is int for pair in covers.values() for n in pair))


def _judged(replica, ranks):
    """Validate each table entry against the complete step that first referred to it."""
    for entry in replica.get("steps", ()):
        if not isinstance(entry, dict) or entry.get("coverage") != "complete" or entry.get("group") != ranks:
            continue
        saved = _ev_replica._settings_of(replica, entry)
        if not saved or saved.get("not_recorded") or type(saved.get("same")) is not bool:
            continue
        item = replica["settings"][entry["settings"]]
        if any(item.get(k) != entry.get(k) for k in ("launch", "group", "step")):
            continue
        step, launch = entry.get("step"), entry.get("launch")
        if type(step) is not int or not _safe_name(launch) or any(type(n) is not int for n in item["group"]):
            continue
        if saved["same"]:
            readings = dict.fromkeys(ranks, _readings(saved.get("values")))
        else:
            readings = {n: _readings(saved.get("differ"), n) for n in ranks}
        said = _compared(ranks, readings)
        if said and said["same"] is saved["same"]:
            omitted = saved.get("differ_omitted")
            if type(omitted) is int and omitted > 0:
                said["differ_omitted"] = omitted
            yield (step, launch), said


def settings(evidence, ranks, observations, source_kind):
    """Supplement a current judged table with complete steps the judge need not list."""
    if len(ranks) < 2 or evidence.get("unknown_ranks"):
        return []
    replica = evidence.get("replica") or {}
    # Keep the complete readings in record order. A later launch can resume at
    # a smaller step. The judged table supplies additional entries in its own order.
    entries = dict(observations.comparisons())
    if (type(replica.get("v")) is int and replica["v"] == 1
            and not any(replica.get(k) for k in ("waiting", "not_made", "remake_pending"))
            and (source_kind != "store" or _current(replica, evidence, ranks))):
        additional = {}
        for key, said in _judged(replica, ranks):
            if key not in entries:
                observations.keep(additional, key, said)
        entries.update(additional)
    steps = [{"step": step, "launch": launch, "group": ranks, "settings": said}
             for (step, launch), said in entries.items()]
    _, table = _ev_replica._settings_table(steps)
    if len(table) > _LISTED:
        observations.omitted = True
    return table[:_LISTED]
