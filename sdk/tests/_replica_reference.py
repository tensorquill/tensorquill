"""Reference attribution for the replica driver tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

from test_replica_contract import _number, reference

CASES = Path(__file__).parent / "fixtures" / "replica" / "attribution_cases.json"
DOCUMENT = json.loads(CASES.read_text())


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    half = len(ordered) // 2
    return ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2


def _by_fingerprints(rows: dict[int, dict], columns: int, tolerance: float) -> dict:
    """Section 4a for one parameter that drifted: `rows` are the compared ranks' entries."""
    ranks = sorted(rows)
    if len(ranks) == 2:
        return {"verdict": "inconclusive", "why": "two_ranks"}
    values = {r: [_number(v) for v in rows[r]["fp"][:columns]] for r in ranks}
    finite = [r for r in ranks if all(math.isfinite(v) for v in values[r])]
    off = {r for r in ranks if r not in finite}
    if finite:
        scale = max(sum(values[r][0] for r in finite) / len(finite), 1e-12)
        for column in range(columns):
            middle = _median([values[r][column] for r in finite])
            off |= {r for r in finite if abs(values[r][column] - middle) / scale > tolerance}
    if not off:
        return {"verdict": "inconclusive", "why": "no_outlier"}
    if 2 * (len(ranks) - len(off)) <= len(ranks):
        return {"verdict": "inconclusive", "why": "no_majority"}
    return {"verdict": "attributed", "outliers": sorted(off)}


def _by_signatures(rows: dict[int, dict]) -> dict:
    ranks = sorted(rows)
    if len(ranks) == 2:
        return {"verdict": "inconclusive", "why": "two_ranks"}
    held: dict[str, list[int]] = {}
    for r in ranks:
        held.setdefault(rows[r]["sig"], []).append(r)
    most = max(held.values(), key=len)
    if 2 * len(most) <= len(ranks):
        return {"verdict": "inconclusive", "why": "no_majority"}
    return {"verdict": "attributed", "outliers": sorted(r for r in ranks if r not in most)}


def attribution(records: list[dict], tolerance: float) -> list[dict]:
    """Section 4a read in code: the attribution entries of one run's records. It starts from what
    sections 2 to 5 already say of each step (`reference`), and reads the rows that were compared."""
    said = reference(records, tolerance)
    keeps: dict[tuple, int] = {}  # (launch, rank) -> the attempt that keeps the launch (contract 2)
    kept: dict[tuple, dict] = {}  # (launch, step, rank) -> the observation that was compared
    for record in records:
        observation = record.get("replica")
        if observation is None or observation.get("launch") is None:
            continue
        launch, rank = observation["launch"], record["rank"]
        if keeps.setdefault((launch, rank), record["attempt"]) == record["attempt"]:
            kept[(launch, record["step"], rank)] = observation
    out = []
    for entry in said["steps"]:
        if entry["coverage"] != "complete":
            continue
        cells = {r: kept[(entry["launch"], entry["step"], r)] for r in entry["group"]}
        columns = 2 if entry.get("projection_compared") is False else 3
        if any(len(cell["params"][name]["fp"]) < 3 for cell in cells.values() for name in entry.get("drift_parameters", ())):
            columns = 2
        where = {"step": entry["step"], "launch": entry["launch"], "group": entry["group"]}
        for name in sorted(entry.get("drift_parameters", ())):
            rows = {r: cells[r]["params"][name] for r in cells}
            out.append({**where, "parameter": name, "by": "fingerprints", **_by_fingerprints(rows, columns, tolerance)})
        for name in sorted(entry.get("signature_parameters", ())):
            rows = {r: cells[r]["params"][name] for r in cells}
            out.append({**where, "parameter": name, "by": "signatures", **_by_signatures(rows)})
    return sorted(out, key=lambda e: (e["step"], e["launch"], e["group"], e["parameter"], e["by"]))
