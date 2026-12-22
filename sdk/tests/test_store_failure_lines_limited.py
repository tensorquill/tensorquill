"""While the store cannot be written, the server says so of each rank once in 10 s, with how many failures it held back since, as it
does with a rank's stream errors. The flush on a timer tries every rank again at each tick, a tenth of `--flush-seconds`, and until
Dec 22, 2026 wrote a line at each, two for scalar-only rows: 111 lines in 11 s for one rank at `--flush-seconds 1`, and 800 in 12 s for
16 ranks at 2."""
import os
import time

import pyarrow as pa
import pytest

from _row_stream import Server, needs_server, until
from _store_server import put

pytestmark = [needs_server, pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root writes into a read-only folder")]


def scalar_only(batch):
    for name, value in (("seq", pa.array([0], pa.int64())), ("record_version", pa.array([2], pa.int32()))):
        batch = batch.set_column(batch.schema.get_field_index(name), name, value)
    return batch


@pytest.mark.parametrize("change, stored", [(None, "part-00000001-*"), (scalar_only, "scalars-*")], ids=["a step", "scalars"])
def test_a_store_that_cannot_be_written_is_not_said_at_every_tick(tmp_path, change, stored):
    with Server(tmp_path, "--flush-seconds", 0.2, "--watchdog-seconds", 0) as server:
        put(server.endpoint, "r", 0, [0])
        folder = server.store / "runs/r/rank=0/attempt=1"

        def said():
            return [line for line in server.said().splitlines() if "cannot write" in line and "the stream of" not in line]

        folder.chmod(0o555)
        started = time.monotonic()
        try:
            with pytest.raises(pa.ArrowException, match="cannot write"):
                put(server.endpoint, "r", 0, [1], change=change)
            assert until(lambda: any(" more failures " in line for line in said()), 60), f"what was held back is not said: {said()[:2]}"
            failing = time.monotonic() - started
        finally:
            folder.chmod(0o755)
        assert until(lambda: list(folder.glob(stored))), "the row waited and is stored once the store takes it"
        lines = said()
        assert len(lines) <= 2 + failing / 10, f"one rank, a store not writable for {failing:.0f} s: {len(lines)} lines"
        assert all("r rank 0: cannot write" in line for line in lines), lines
