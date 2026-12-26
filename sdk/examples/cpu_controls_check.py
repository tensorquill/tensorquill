"""Three kinds that are judged from inputs outside a rank's own step records, each tried on CPU against an input
written by hand in its producer's format. Every case has two arms from one plan: the planted arm must give exactly one
incident, of the kind, at the planned place; the control, the same input without the plant, must read the kind as
checked and report nothing.

- `collective_desync`: one Flight Recorder dump per rank for four ranks, the pickle that PyTorch's
  `FlightRecorder::dump` writes (dump version "2.10", written by PyTorch 2.10 to 2.15, or "2.4", written by PyTorch
  2.6), read with `build_evidence(records, flight_recorder=DIR)`. Planted: at the default group's sixth collective
  rank 2 issues `all_gather` where ranks 0, 1 and 3 issue `all_reduce`, and none of the four completes. Needs
  PyTorch 2.10 or later, whose analyzer reads the dumps.
- `memory_imbalance`: one records file per rank for four ranks, with the `system.cuda` object a session writes at a
  flush (`tensorquill.system.CudaMemory.read`; the `nvml` part is left out), and the run's manifest
  (`cpu-controls.run.json`, `world_size` 4) that names the ranks to expect, read with `all_ranks_evidence(FOLDER)`.
  Planted: rank 2 peaks at 30 GiB where ranks 0, 1 and 3 peak at 20, 21 and 23 GiB; in the control it peaks at 22.
- `traincheck_violation`: the `violations_summary.json` that `traincheck-check` writes for a trace into its results
  directory (`build_violations_summary`, TrainCheck at `775bbc3`), read with `build_evidence(records, traincheck=DIR)`.
  Planted: one violated invariant, at TrainCheck's steps 3 to 7; the control is the summary of a trace with none.

No NCCL collective, CUDA allocator or TrainCheck run happens here. A PASS says the rule catches the planted input on
CPU; it says nothing about a GPU, about what the producer writes on a real job, or about the rule's thresholds.

    python examples/cpu_controls_check.py [--case KIND] [--out DIR]

Exit status: 0 when every case asked for passed; 1 when one failed; 3 when one could not be judged and none failed
(NOT PROVEN: the reader did not check the kind, or not from every rank's input, so an arm that reports nothing proves
nothing; `collective_desync` reads so on a PyTorch older than 2.10); 2 for bad arguments. A case that raises ends the
script with a traceback and exit status 1, and the cases after it are not run. `--out` is not checked for files left
from an earlier run: they are read with the ones written here, so give it a new or empty folder.

Run on December 24, 2026 on an Apple M1 Pro (macOS, Python 3.12.3, PyTorch 2.15.0): the three cases passed, exit 0, in
about one second.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import tensorquill as tq
from tensorquill.evidence import all_ranks_evidence

PASS, FAIL, NOT_PROVEN = "PASS", "FAIL", "NOT PROVEN"
RUN = "cpu-controls"
RANKS = (0, 1, 2, 3)
PLANTED_RANK = 2
GIB = 1 << 30

DESYNC_GROUP = ("0", "default_pg")
DESYNC_SEQ = 6
DESYNC_STEPS = 12
DUMP_PREFIX = "nccl_trace_rank_"

MEMORY_PEAKS_GIB = {0: 20, 1: 21, 2: 22, 3: 23}
MEMORY_PLANTED_GIB = 30
MEMORY_STEPS, MEMORY_EVERY = 40, 10

TRAINCHECK_STEPS = 12
TRAINCHECK_TRACE = "traincheck_run_train"
TRAINCHECK_VIOLATION = {
    "display_name": "Optimizer.zero_grad() changes Parameter.grad: non-zero --> None",
    "relation_type": "APIContainRelation", "first_step": 3, "last_step": 7, "occurrences": 5,
}

EXPECTED: dict[str, dict[str, Any]] = {
    # Dated at the last recorded step, since a dump carries no training step. The group is named as PyTorch's analyzer
    # prints it, "<name>:<description>", and the collective is the one the other three ranks issued.
    "collective_desync": {
        "kind": "collective_desync", "step": DESYNC_STEPS - 1, "type": "desync", "problems": 1,
        "group": {"id": "0", "desc": "0:default_pg", "size": 4}, "collective": "all_reduce", "collective_seq_id": 6,
        "expected_ranks": [0, 1, 2, 3], "missing_ranks": [], "dumped_ranks": [0, 1, 2, 3], "incomplete_dumps": False,
    },
    # The median of 20, 21, 30 and 23 GiB is 22 GiB: rank 2 is over 1.25 times it and over 1 GiB above it. Rank 3 is
    # 1 GiB above it, which meets the rule's margin, and is kept out by the factor alone: it is under 1.25 times it.
    # Dated at the ranks' last reading, step 39.
    "memory_imbalance": {
        "kind": "memory_imbalance", "step": 39, "ranks": [2], "median_peak_allocated": float(22 * GIB),
        "peak_allocated": {"0": 20 * GIB, "1": 21 * GIB, "2": 30 * GIB, "3": 23 * GIB},
    },
    # Dated at TrainCheck's own first violation step.
    "traincheck_violation": {
        "kind": "traincheck_violation", "step": 3, "distinct_invariants_violated": 1,
        "violations": [TRAINCHECK_VIOLATION],
    },
}
DESYNC_NAMES = ("Culprit rank 2", "COLLECTIVE_TYPE_MISMATCH", "all_reduce", "all_gather")


def step_records(rank: int, steps: int, system: Callable[[int], dict[str, Any] | None] = lambda step: None) -> list[dict[str, Any]]:
    """`steps` step records of one rank with a steady gradient norm, which no detector reports."""
    out = []
    for step in range(steps):
        record: dict[str, Any] = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": 1, "step": step,
                                  "ts": 1_700_000_000.0 + step, "grad_norm": 1.0}
        reading = system(step)
        if reading is not None:
            record["system"] = reading
        out.append(record)
    return out


def write_records(folder: Path, rank: int, rows: list[dict[str, Any]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{RUN}.rank{rank}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def dump_entry(record_id: int, name: str, *, state: str, version: str, output_sizes: list[list[int]]) -> dict[str, Any]:
    """One collective as `FlightRecorder::getCollectiveTrace` writes it with stack traces, as ProcessGroupNCCL's dump
    on a timeout asks: the keys and value types of PyTorch 2.15.0 (dump version "2.10"). PyTorch 2.6.0 (dump version
    "2.4") writes no thread keys. `duration_ms` is absent, as it is unless NCCL timing is enabled."""
    created = 51_329_000_000_000 + record_id * 1_000_000
    entry: dict[str, Any] = {
        "frames": [{"name": name, "filename": "torch/distributed/distributed_c10d.py", "line": 3166},
                   {"name": "train", "filename": "train.py", "line": 88}],
        "record_id": record_id, "pg_id": 0, "process_group": DESYNC_GROUP,
        "collective_seq_id": record_id + 1, "p2p_seq_id": 0, "op_id": record_id + 1, "profiling_name": f"nccl:{name}",
        "time_created_ns": created,
        "input_sizes": [[1024]], "input_dtypes": ["Float"], "output_sizes": output_sizes, "output_dtypes": ["Float"],
        "state": state, "time_discovered_started_ns": created + 10_000,
        "time_discovered_completed_ns": created + 400_000 if state == "completed" else None,
        "retired": state == "completed", "timeout_ms": 600_000, "is_p2p": False,
    }
    if version == "2.10":
        entry["thread_name"], entry["thread_id"] = "pt_main_thread", "0x7f3a5c1fe740"
    return entry


def dump(rank: int, *, planted: bool, version: str) -> dict[str, Any]:
    """Rank `rank`'s dump: `DESYNC_SEQ` collectives of the default group, each an `all_reduce` that completed.
    Planted: at the last one rank `PLANTED_RANK` issues an `all_gather`, and on no rank does that one complete."""
    entries = [dump_entry(i, "all_reduce", state="completed", version=version, output_sizes=[[1024]])
               for i in range(DESYNC_SEQ - 1)]
    if planted and rank == PLANTED_RANK:
        entries.append(dump_entry(DESYNC_SEQ - 1, "all_gather", state="started", version=version,
                                  output_sizes=[[1024 * len(RANKS)]]))
    else:
        entries.append(dump_entry(DESYNC_SEQ - 1, "all_reduce", state="started" if planted else "completed",
                                  version=version, output_sizes=[[1024]]))
    document: dict[str, Any] = {
        "version": version,
        "pg_config": {DESYNC_GROUP[0]: {"name": DESYNC_GROUP[0], "desc": DESYNC_GROUP[1],
                                        "ranks": "[" + ", ".join(map(str, RANKS)) + "]"}},
        "pg_status": {"0": {"last_enqueued_collective": DESYNC_SEQ, "last_started_collective": DESYNC_SEQ,
                            "last_completed_collective": DESYNC_SEQ - 1 if planted else DESYNC_SEQ}},
        "entries": entries,
    }
    if version == "2.10":
        document["comm_lib_version"] = "2.27.5"
    return document


def cuda_reading(peak_gib: int) -> dict[str, Any]:
    """The `system.cuda` object of a 48 GiB device whose allocator holds 2 GiB less than its peak and has reserved
    2 GiB more, with no retry and no out-of-memory error since the session began."""
    return {"device": 0, "allocated": (peak_gib - 2) * GIB, "reserved": (peak_gib + 2) * GIB,
            "peak_allocated": peak_gib * GIB, "total": 48 * GIB, "alloc_retries": 0, "ooms": 0}


def plant(kind: str, folder: Path, *, planted: bool, dump_version: str = "2.10") -> Path:
    """Write one arm's input for `kind` under `folder`, with the plant or without it, and return `folder`."""
    if kind == "memory_imbalance":
        for rank, peak in MEMORY_PEAKS_GIB.items():
            reading = cuda_reading(MEMORY_PLANTED_GIB if planted and rank == PLANTED_RANK else peak)
            write_records(folder, rank, step_records(
                rank, MEMORY_STEPS, lambda step: {"cuda": dict(reading)} if step % MEMORY_EVERY == MEMORY_EVERY - 1 else None))
        (folder / f"{RUN}.run.json").write_text(json.dumps(
            {"schema_version": 1, "project": "uncategorized", "name": RUN, "run_id": RUN, "world_size": len(RANKS)}), encoding="utf-8")
    elif kind == "collective_desync":
        write_records(folder, 0, step_records(0, DESYNC_STEPS))
        (folder / "dumps").mkdir(parents=True, exist_ok=True)
        for rank in RANKS:
            (folder / "dumps" / f"{DUMP_PREFIX}{rank}").write_bytes(pickle.dumps(dump(rank, planted=planted, version=dump_version)))
    elif kind == "traincheck_violation":
        write_records(folder, 0, step_records(0, TRAINCHECK_STEPS))
        violations = [TRAINCHECK_VIOLATION] if planted else []
        summary = {"first_violation_step": TRAINCHECK_VIOLATION["first_step"] if planted else None,
                   "distinct_invariants_violated": len(violations), "violations": violations}
        (folder / "traincheck" / TRAINCHECK_TRACE).mkdir(parents=True, exist_ok=True)
        summary_path(folder).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        raise ValueError(f"no case for {kind}")
    return folder


def summary_path(folder: Path) -> Path:
    return folder / "traincheck" / TRAINCHECK_TRACE / "violations_summary.json"


def read(kind: str, folder: Path) -> dict[str, Any]:
    """The evidence for the arm in `folder`, through the call a user makes for that kind of input."""
    if kind == "memory_imbalance":
        return all_ranks_evidence(folder)
    records = tq.load_records(folder / f"{RUN}.rank0.jsonl")
    if kind == "collective_desync":
        return tq.build_evidence(records, flight_recorder=folder / "dumps")
    return tq.build_evidence(records, traincheck=folder / "traincheck")


def incidents(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    """Every incident the evidence lists, one rank's or the run's and its ranks'."""
    groups = [group["incident"] for group in evidence.get("incident_groups") or ()]
    return [*(evidence.get("incidents") or ()), *groups, *(evidence.get("run_incidents") or ())]


def not_judged(kind: str, evidence: dict[str, Any]) -> str | None:
    """Why the evidence cannot judge an arm of `kind`, or None when the kind reads checked, with enough history, from
    every rank's input."""
    check = (evidence.get("kind_checks") or {}).get(kind) or {}
    if check.get("value") != "checked" or check.get("enough_history") is not True:
        return f"{kind} was not checked: {json.dumps(check, sort_keys=True)}"
    if kind == "collective_desync":
        read_ = evidence.get("flight_recorder") or {}
        if read_.get("dumped_ranks") != list(RANKS) or read_.get("incomplete_dumps") is not False:
            return f"not every rank's dump was read: {json.dumps(read_, sort_keys=True)}"
    if kind == "memory_imbalance" and (evidence.get("judged_ranks") != list(RANKS) or evidence.get("unknown_ranks")):
        return f"not every rank was judged: judged {evidence.get('judged_ranks')}, unknown {evidence.get('unknown_ranks')}"
    return None


def verdict(kind: str, evidence: dict[str, Any], folder: Path, *, planted: bool) -> tuple[str, list[str]]:
    """One arm's verdict and why. An arm the evidence cannot judge is NOT PROVEN, the control too: nothing found by a
    rule that did not run is no clean control."""
    why = not_judged(kind, evidence)
    if why:
        return NOT_PROVEN, [why]
    found = incidents(evidence)
    if not planted:
        return (PASS, []) if not found else (FAIL, [f"the control, with nothing planted, reports {i['kind']}" for i in found])
    if [i.get("kind") for i in found] != [kind]:
        return FAIL, [f"the planted arm reports {[i.get('kind') for i in found]}, expected one {kind}"]
    expected = dict(EXPECTED[kind])
    if kind == "traincheck_violation":
        expected["source"] = [str(summary_path(folder))]
    wrong = [f"{key}: expected {value!r}, found {found[0].get(key)!r}" for key, value in expected.items() if found[0].get(key) != value]
    if kind == "collective_desync":
        wrong += [f"the incident does not name {name!r}: {found[0].get('mismatch')!r}" for name in DESYNC_NAMES
                  if name not in str(found[0].get("mismatch"))]
    return (FAIL, wrong) if wrong else (PASS, [])


def check(kind: str, out: Path) -> tuple[str, list[str]]:
    """Both arms of `kind` under `out`: PASS only when the control and the planted arm both pass, FAIL when either
    fails, NOT PROVEN otherwise."""
    verdicts, why = [], []
    for arm in ("control", "planted"):
        folder = plant(kind, out / arm, planted=arm == "planted")
        said, lines = verdict(kind, read(kind, folder), folder, planted=arm == "planted")
        verdicts.append(said)
        why += [f"{arm}: {line}" for line in lines]
    return (FAIL if FAIL in verdicts else NOT_PROVEN if NOT_PROVEN in verdicts else PASS), why


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Planted inputs and matched controls for three kinds, on CPU.")
    parser.add_argument("--case", choices=[*EXPECTED, "all"], default="all")
    parser.add_argument("--out", type=Path, help="folder for the inputs (default: a temporary folder, removed)")
    args = parser.parse_args(argv)
    verdicts = []
    with tempfile.TemporaryDirectory() as scratch:
        root = args.out if args.out is not None else Path(scratch)
        for kind in (list(EXPECTED) if args.case == "all" else [args.case]):
            said, why = check(kind, root / kind)
            verdicts.append(said)
            print(f"{said} {kind}: " + ("; ".join(why) if why else
                                        "the control reads checked and reports nothing, and the planted arm gives the one incident at the planned place"))
    return 1 if FAIL in verdicts else 3 if NOT_PROVEN in verdicts else 0


if __name__ == "__main__":
    sys.exit(main())
