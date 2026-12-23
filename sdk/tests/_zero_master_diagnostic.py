"""Compare a real ZeRO engine, whose AdamW steps a copied master, with the plain loop that steps the same copies.

It needs DeepSpeed, so its name keeps pytest from collecting it. Run it by hand from sdk/, in the CPU environment that
examples/FRAMEWORK_CHECKS.md sets up, for stages 1 and 2 with a new DIR each:

    torchrun --nproc-per-node=2 tests/_zero_master_diagnostic.py STAGE DIR

One launch trains two engines in turn, one with weight checks and one with update sizes. A master is no parameter of
the model, so the ownership of a weight must stay unknown and no update size may be recorded.

Neither loop declares a batch plan. In a process group the SDK records a random launch ID beside one, and here all but
the clock readings must be the same in both files, to the last bit.
"""

import os
from pathlib import Path
import sys

import torch

import tensorquill as tq
from test_integration_twins import assert_same_records
from test_zero_observation_parity import (EXTRA, SDK, UNHELD, UNKNOWN, assert_gradients_unjudged, engine_loop,
                                          plain_loop)

sys.path.insert(0, str(SDK / "examples"))
import zero_manual_check as check


def diagnose(folder, stage, rank, case):
    """Train an engine and the plain loop with the one field `case` turns on, then check both files."""
    native, plain = (folder / case / side / f"zero.rank{rank}.jsonl" for side in ("engine", "plain"))
    engine = check.initialize(stage, "cpu")
    try:
        actual = engine.zero_optimization_stage()
        assert actual == stage, f"stage is {actual}, not {stage}"
        engine_loop(native, engine, rank, case, plan=None)
    finally:
        check._release(engine, False)  # The plain loop and the next engine still use the process group.
    plain_loop(plain, folder / case / f"plain-{rank}.pt", rank, case, "whole", plan=None)

    for path in (native, plain):
        assert '"launch"' not in path.read_text(), f"{path} names a launch"
    rows = assert_same_records(native, plain)
    assert len(rows) == 6, f"{len(rows)} records, not 6"
    if case == "weights":
        owners = [row.get("optimizer_ownership") for row in rows]
        assert owners == [UNKNOWN] * 6, f"optimizer_ownership is {owners}"
        assert_gradients_unjudged((native, plain))
    else:
        assert not any("update_rms" in row for row in rows), "update_rms was recorded for a copied master"
        said = rows[0].get("update_not_read", {})
        assert said.get("no optimizer", "").startswith(UNHELD), f"update_not_read is {said}"
        for path in (native, plain):
            evidence = tq.build_evidence(path)
            gap, = evidence["not_checked"]
            assert gap["check"] == "update_size" and gap["reason"].startswith(f"no optimizer: {UNHELD}"), gap
            spike = evidence["kind_checks"]["update_spike"]
            assert spike["value"] == "unavailable", f"update_spike is {spike}"
    print(f"ZeRO-{stage} rank {rank} {case} passed")


def main(args):
    if not __debug__:
        raise SystemExit("verification needs Python assertions enabled")
    stage, folder = args
    owns_group = not torch.distributed.is_initialized()
    try:
        for case in EXTRA:
            diagnose(Path(folder), int(stage), int(os.environ["RANK"]), case)
    finally:
        check._release(None, owns_group)


if __name__ == "__main__":
    main(sys.argv[1:])
