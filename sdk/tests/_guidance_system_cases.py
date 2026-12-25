"""Inputs for the distributed, system, liveness and external forms of the guidance catalog, judged by the detectors
and read by the readers: step records as a plain loop writes them, a server's status in the shape `run_status` writes,
a TrainCheck summary as its `build_violations_summary` writes one, and Flight Recorder dumps in the format PyTorch's
`FlightRecorder::dump` writes. The planted numbers are the module's constants, so a test works its expected values
out from them.

PyTorch's analyzer of the dumps exists from PyTorch 2.10 on. The collective cases therefore hand the real
`flight_recorder_incident` and `build_evidence` an analysis written here (`ANALYSES`) in the shape
`analyze_flight_recorder` returns, and `DUMPS` holds the dumps each analysis is of: a test that runs where the analyzer
exists requires the analyzer to give that analysis for those dumps."""

import contextlib
import json
import pickle
import tempfile
import time
from pathlib import Path

import _guidance_cases as base
from tensorquill import build_evidence, collectives
from tensorquill.evidence_all_ranks import combine_rank_evidence

GIB = 1 << 30
STEPS = 10
LAST = STEPS - 1

GROWTH_FIRST, GROWTH_STEP, GROWTH_TOTAL = 0, 5, 64 * GIB
PRESSURE_STEP, PRESSURE_RESERVED, PRESSURE_TOTAL, PRESSURE_ALLOCATED = 3, 23 * GIB, 24 * GIB, 10 * GIB
RETRY_STEP, RETRIES = 4, 2
PEAKS_GIB = {0: 20, 1: 21, 2: 30, 3: 23}
ECC_STEP, XID_STEP, XID = 4, 6, 79
THROTTLE_STEP = 7
THROTTLE = {"temperature_c": 91.0, "sm_clock_mhz": 900.0, "power_w": 250.0, "power_limit_w": 300.0}
STARVE_FROM, WAIT_BEFORE, WAIT_SLOW, WAIT_RISE = 20, 0.05, 0.4, 0.27
DRIFT_STEP = 6
DRIFT_SPREAD = [1e-3, 2e-3, 5e-4]
OBSERVED_DRIFT_STEP, OBSERVED_GAP_STEP = 4, 6
FLOOR, CRITICAL = 120.0, 600.0
QUIET = {0: 700.0, 1: 650.0}
STALL_STEPS = {0: 9, 1: 8}
ACTIVE_STEP = 30
OLD_STATUS_MS = 1_700_000_000_000
TRAINCHECK_FIRST, TRAINCHECK_LAST, TRAINCHECK_TIMES = 3, 7, 5
INVARIANT = "zero_grad is called before each optimizer step"
DUMP_TIME = 2_000_000_000.0


def quiet(step, *, rank=0, **fields):
    return base.row(step, rank=rank, batch=False, grad_norm=1.0, **fields)


def quiet_records(rank=0, steps=STEPS):
    return [quiet(s, rank=rank) for s in range(steps)]


def cuda(allocated, **more):
    return {"allocated": allocated, "reserved": allocated, "peak_allocated": allocated, "total": GROWTH_TOTAL,
            "alloc_retries": 0, "ooms": 0, **more}


def without(reading, *keys):
    return {key: value for key, value in reading.items() if key not in keys}


def system_records(reading, *, steps=STEPS, unavailable_from=None, rank=0):
    """One record a step whose `system.cuda` is `reading(step)`; from `unavailable_from` on the reading could not be
    taken."""
    rows = []
    for s in range(steps):
        held = {"unavailable": "no CUDA device"} if unavailable_from is not None and s >= unavailable_from else reading(s)
        rows.append(quiet(s, rank=rank, system={"cuda": held}))
    return rows


def growth_records(total=True):
    """Allocated memory rises one GiB a step from four GiB. Without `total`, the device's total was not read and the
    last two records hold no reading."""
    def reading(step):
        held = cuda((4 + step) * GIB)
        return held if total else without(held, "total")
    return system_records(reading, steps=8, unavailable_from=None if total else 6)


def pressure_records(allocated=True):
    """From `PRESSURE_STEP` on, `PRESSURE_RESERVED` of `PRESSURE_TOTAL` bytes are reserved."""
    def reading(step):
        held = cuda(PRESSURE_ALLOCATED, total=PRESSURE_TOTAL,
                    reserved=PRESSURE_RESERVED if step >= PRESSURE_STEP else PRESSURE_ALLOCATED)
        return held if allocated else without(held, "allocated")
    return system_records(reading)


def retry_records(ooms=True):
    """The allocator's count of retries reads `RETRIES` from `RETRY_STEP` on."""
    def reading(step):
        held = cuda(GIB, alloc_retries=RETRIES if step >= RETRY_STEP else 0)
        return held if ooms else without(held, "ooms")
    return system_records(reading)


def peak_records(rank, peak_gib):
    held = cuda(GIB, peak_allocated=peak_gib * GIB) if peak_gib is not None else {"unavailable": "no CUDA device"}
    return [quiet(s, rank=rank, system={"cuda": held}) for s in range(4)]


def imbalance_evidence(peaks=None, unknown=None):
    """Four ranks whose peaks are `PEAKS_GIB`; a rank whose peak is None has no reading."""
    peaks = PEAKS_GIB if peaks is None else peaks
    return combine_rank_evidence({rank: build_evidence(peak_records(rank, peak)) for rank, peak in peaks.items()},
                                 unknown_ranks=unknown)


def nvml_records(reading):
    return [quiet(s, system={"nvml": reading(s)}) for s in range(STEPS)]


def ecc_records(xid_read=True):
    """The count of uncorrected ECC errors is 0 to step 3 and 1 from `ECC_STEP` on. Without `xid_read`, NVML could
    not give the Xid events."""
    def reading(step):
        count = {"ecc_uncorrected": 1 if step >= ECC_STEP else 0}
        return {**count, "xid": []} if xid_read else {**count, "unavailable": {"xid": "not supported"}}
    return nvml_records(reading)


def xid_records():
    """An Xid event is listed with the record of `XID_STEP`; the ECC count could not be read."""
    return nvml_records(lambda step: {"xid": [XID] if step == XID_STEP else [],
                                      "unavailable": {"ecc_uncorrected": "not supported"}})


def throttle_records(readings=True):
    """NVML gives a thermal reason, and one the rule does not report, from `THROTTLE_STEP` on."""
    def reading(step):
        return {"throttle": ["hw_thermal", "gpu_idle"] if step >= THROTTLE_STEP else [], "ecc_uncorrected": 0, "xid": [],
                **(THROTTLE if readings else {})}
    return nvml_records(reading)


def wait_records(slow=WAIT_SLOW, rank=0):
    """Steps of one second: `WAIT_BEFORE` of it waiting for input before `STARVE_FROM`, `slow` from there on."""
    return [quiet(s, rank=rank, step_time=1.0, data_wait=slow if s >= STARVE_FROM else WAIT_BEFORE) for s in range(40)]


def wait_evidence_with_a_rank_unread():
    return combine_rank_evidence({0: build_evidence(wait_records())},
                                 unknown_ranks={1: "no records were found for this rank"})


def spread_records(spread=None):
    """One rank's gathered spreads: `w` is over the tolerance from `DRIFT_STEP` on, `b` never."""
    over = DRIFT_SPREAD if spread is None else spread
    return [quiet(s, replica_spread={"w": over if s >= DRIFT_STEP else [0.0, 0.0, 0.0], "b": [0.0, 0.0, 0.0]})
            for s in range(STEPS)]


def observation_records(gap=False):
    """Two ranks of launch L1 observe `w` at every second step; rank 1's fingerprint differs from
    `OBSERVED_DRIFT_STEP` on. With `gap`, rank 1 has no observation at `OBSERVED_GAP_STEP`."""
    rows = []
    for rank in (0, 1):
        for s in range(8):
            record = quiet(s, rank=rank)
            if s % 2 == 0 and not (gap and rank == 1 and s == OBSERVED_GAP_STEP):
                differs = rank == 1 and s >= OBSERVED_DRIFT_STEP
                record["replica"] = {
                    "v": 1, "launch": "L1", "group": [0, 1], "device": "cpu", "projection": "name-v1",
                    "signature": "fold64-v1", "unread": {},
                    "params": {"w": {"shape": [2], "dtype": "float32", "fp": [1.5 if differs else 1.0, 2.0, 0.25],
                                     "sig": "7"}}}
            rows.append(record)
    return rows


def observation_evidence(gap=False):
    rows = observation_records(gap)
    return combine_rank_evidence({rank: build_evidence([x for x in rows if x["rank"] == rank]) for rank in (0, 1)},
                                 replica_records=rows)


FRAMES = {0: [{"function": "all_reduce", "file": "/site-packages/torch/distributed/distributed_c10d.py", "line": 2800},
              {"function": "train", "file": "/job/train.py", "line": 41}],
          1: [{"function": "next_batch", "file": "/job/data.py", "line": 12}]}


def entry(rank, state="active", *, last=ACTIVE_STEP, severity=None, quiet_seconds=2.0, stack=False, **more):
    """One rank's entry of a status, with the keys `run_status` writes for every rank."""
    held = {"rank": rank, "phase": "train", "phase_seconds": quiet_seconds, "heartbeat_age_seconds": 3.0,
            "severity": severity, "attempt": 1, "last_step": last, "work": None,
            "seconds_since_progress": quiet_seconds, "stream": "open", "state": state, **more}
    if stack:
        held["stack"] = {"threads": [{"main": True, "frames": [dict(frame) for frame in FRAMES[rank]]}],
                         "unchanged_seconds": quiet_seconds - 60.0}
    return held


def stopped(rank, state="silent", *, severity="critical", stack=True, **more):
    return entry(rank, state, last=STALL_STEPS[rank], severity=severity, quiet_seconds=QUIET[rank], stack=stack, **more)


def status(ranks, summary, *, old=False, **more):
    """A status as the server writes one, with the silence thresholds `FLOOR` and `CRITICAL`. With `old`, it was
    written long before it is read."""
    return {"schema_version": 1, "run_id": "guide", "written_at_ms": OLD_STATUS_MS if old else int(time.time() * 1000),
            "server_running": True, "refresh_seconds": 30.0, "silent_floor_seconds": FLOOR, "silent_factor": 5.0,
            "critical_seconds": CRITICAL, "start_seconds": 1800.0, "pauses": {}, "recommended_silent_seconds": None,
            "world_size": len(ranks), "missing_ranks": [], "summary": summary, "ranks": ranks, **more}


def stalled_status(**more):
    return status([stopped(0), stopped(1, severity="warning")], "stalled", **more)


def stall_evidence(found):
    """One rank's evidence beside the status `found`."""
    return build_evidence(quiet_records(), watchdog=found)


def run_evidence(found, ranks=(0, 1)):
    """The all-ranks document of `ranks` beside the status `found`."""
    return combine_rank_evidence({rank: build_evidence(quiet_records(rank)) for rank in ranks}, status=found,
                                 status_expected=True)


def silent_status():
    return status([entry(0), stopped(1)], "degraded")


def lost_status():
    """Rank 1's stream dropped after its capture had stopped, and a third rank never connected."""
    lost = stopped(1, "lost", stack=False, stream="dropped",
                   capture_stopped={"reason": "queue full", "seconds": 640.0, "step": STALL_STEPS[1]})
    return status([entry(0), lost], "degraded", missing_ranks=[2], world_size=3)


def unresponsive_status():
    """Rank 0 is silent with a stack, rank 1 answers nothing and sent none, a third rank never connected, and the
    status is old."""
    return status([stopped(0), stopped(1, "unresponsive", severity="warning", stack=False)], "stalled", old=True,
                  missing_ranks=[2], world_size=3)


def traincheck_evidence(violations=None, first=TRAINCHECK_FIRST, folder_name="results", distinct=None):
    """One rank's evidence beside a TrainCheck summary of `violations`."""
    if violations is None:
        violations = [{"display_name": INVARIANT, "relation_type": "APIContainRelation",
                       "first_step": TRAINCHECK_FIRST, "last_step": TRAINCHECK_LAST, "occurrences": TRAINCHECK_TIMES}]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / folder_name / "violations_summary.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"first_violation_step": first, "violations": violations,
                                    "distinct_invariants_violated": len(violations) if distinct is None else distinct}),
                        encoding="utf-8")
        return build_evidence(quiet_records(), traincheck=path.parent)


def stepless_violations(count=11):
    return [{"display_name": f"invariant {n}", "relation_type": "APIContainRelation", "first_step": None,
             "last_step": None, "occurrences": 1} for n in range(count)]


def dump_entry(record_id, name, seq, state="completed"):
    return {"profiling_name": f"nccl:{name}", "state": state, "process_group": ("0", "default_pg"),
            "input_sizes": [[4, 4]], "output_sizes": [[4, 4]], "input_dtypes": "float32", "output_dtypes": "float32",
            "collective_seq_id": str(seq), "p2p_seq_id": "0", "time_created_ns": 0, "frames": [],
            "record_id": record_id, "is_p2p": False}


def dumps(kind, world):
    """Each dumped rank's dump: both ranks completed `all_reduce` 1; at number 2 rank 0 entered `all_reduce` and rank
    1 did not enter it (`hang`) or issued `all_gather` (`desync`). `world` is the ranks of the group; ranks 0 and 1
    alone dumped."""
    first = dump_entry(0, "all_reduce", 1)
    calls = ({0: [first, dump_entry(1, "all_reduce", 2, "started")], 1: [first]} if kind == "hang" else
             {0: [first, dump_entry(1, "all_reduce", 2)], 1: [first, dump_entry(1, "all_gather", 2)]})
    return {rank: {"entries": entries, "version": "2.8",
                   "pg_config": {"0": {"name": "0", "desc": "default_pg", "ranks": str(list(world))}}}
            for rank, entries in calls.items()}


def write_dumps(folder, kind, world):
    for rank, document in dumps(kind, world).items():
        (Path(folder) / f"nccl_trace_rank_{rank}").write_bytes(pickle.dumps(document))


MISMATCH = ("Culprit rank 1; Error type: COLLECTIVE_TYPE_MISMATCH, Expected collective type: 'all_reduce' does not"
            " match found collective type: 'all_gather'")


def analysis(kind, world):
    """What `analyze_flight_recorder` returns for `dumps(kind, world)`, written by hand."""
    partial = len(world) > 2
    entered = None if partial else kind == "desync"
    return {
        "version": "2.8", "dumped_ranks": [0, 1], "groups": 1, "collectives": 2, "newest_dump_time": DUMP_TIME,
        "problem_count": 1, "ignored_before_buffer_start": 0, "incomplete_dumps": partial,
        "problem": {
            "type": kind, "group": {"id": "0", "desc": "0:default_pg", "size": len(world)}, "collective": "all_reduce",
            "collective_seq_id": 2, "state": "started" if kind == "hang" else "completed",
            "expected_ranks": list(world), "missing_ranks": [1] if kind == "hang" and not partial else [],
            "all_ranks_entered": entered, "buffer_start": 1, "mismatch": MISMATCH if kind == "desync" else None}}


@contextlib.contextmanager
def handed(found):
    """While it is open, the reader of the dumps gives `found`, for a PyTorch that has no analyzer."""
    real = collectives.analyze_flight_recorder
    collectives.analyze_flight_recorder = lambda trace_dir, *, prefix=None: json.loads(json.dumps(found))
    try:
        yield
    finally:
        collectives.analyze_flight_recorder = real


def collective_evidence(kind, world=(0, 1), watchdog=None, rank=0):
    """One rank's evidence beside the dumps of `dumps(kind, world)`, read as `analysis(kind, world)`."""
    with tempfile.TemporaryDirectory() as folder, handed(analysis(kind, world)):
        return build_evidence(quiet_records(rank), flight_recorder=folder, watchdog=watchdog)


COMPLETE = {
    "replica_drift": lambda: build_evidence(spread_records()),
    "collective_hang": lambda: collective_evidence("hang"),
    "collective_desync": lambda: collective_evidence("desync"),
    "memory_growth": lambda: build_evidence(growth_records()),
    "memory_pressure": lambda: build_evidence(pressure_records()),
    "allocator_retries": lambda: build_evidence(retry_records()),
    "memory_imbalance": imbalance_evidence,
    "hardware_errors": lambda: build_evidence(ecc_records()),
    "gpu_throttled": lambda: build_evidence(throttle_records()),
    "input_starvation": lambda: build_evidence(wait_records()),
    "job_stalled": lambda: stall_evidence(stalled_status()),
    "rank_silent": lambda: run_evidence(silent_status()),
    "traincheck_violation": traincheck_evidence,
}
INCOMPLETE = {
    "replica_drift": lambda: observation_evidence(gap=True),
    "collective_hang": lambda: collective_evidence("hang", (0, 1, 2)),
    "collective_desync": lambda: collective_evidence("desync", (0, 1, 2)),
    "memory_growth": lambda: build_evidence(growth_records(total=False)),
    "memory_pressure": lambda: build_evidence(pressure_records(allocated=False)),
    "allocator_retries": lambda: build_evidence(retry_records(ooms=False)),
    "memory_imbalance": lambda: imbalance_evidence({**PEAKS_GIB, 3: None}),
    "hardware_errors": lambda: build_evidence(ecc_records(xid_read=False)),
    "gpu_throttled": lambda: build_evidence(throttle_records(readings=False)),
    "input_starvation": wait_evidence_with_a_rank_unread,
    "job_stalled": lambda: stall_evidence(unresponsive_status()),
    "rank_silent": lambda: run_evidence(lost_status()),
    "traincheck_violation": lambda: traincheck_evidence(stepless_violations(), first=None),
}
VARIANTS = {
    "replica_drift from the ranks' observations": observation_evidence,
    "memory_imbalance with a rank that has no evidence": lambda: imbalance_evidence(
        {rank: PEAKS_GIB[rank] for rank in (0, 1, 2)}, unknown={3: "no records were found for this rank"}),
    "hardware_errors of an Xid event": lambda: build_evidence(xid_records()),
    "input_starvation by a rise": lambda: build_evidence(wait_records(WAIT_RISE)),
    "rank_silent with ranks that never connected": lambda: run_evidence(
        status([entry(0)], "degraded", missing_ranks=[1], world_size=2), ranks=(0,)),
    "job_stalled of a job whose streams dropped": lambda: stall_evidence(status(
        [stopped(0, "lost", stack=False, stream="dropped"), stopped(1, severity="warning")], "stalled")),
    "job_stalled beside a stuck collective": lambda: collective_evidence("hang", watchdog=stalled_status()),
    "job_stalled with missing ranks that are counted and not listed": lambda: stall_evidence(
        stalled_status(missing_ranks=[2, 3], missing_ranks_omitted=5, world_size=9)),
}
