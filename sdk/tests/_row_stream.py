"""The real server with no catalog on a scratch store, and one Flight stream that sends rank 0 a hand-made row a call, for tests
that set the pace of a stream. A test file that uses it sets `pytestmark = needs_server`."""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.flight as fl
import pyarrow.parquet as pq

from _store_server import BINARY, needs_server  # noqa: F401
from conftest import ProofSource


class Server:
    """The server on `folder/store`, its log in `said()`. SIGTERM at the end."""

    def __init__(self, folder, *options, records=None):
        self.store = Path(folder) / "store"
        self.log = Path(folder) / "server.log"
        env = {k: v for k, v in os.environ.items() if k not in ("TENSORQUILL_TOKEN", "TENSORQUILL_JUDGE_TOKEN")}
        argv = [BINARY, "--store", str(self.store), "--catalog", "off", *map(str, options)]
        if records is not None:
            argv += ["--records", str(records), "--http-listen", "127.0.0.1:0"]
        else:
            argv += ["--listen", "127.0.0.1:0"]
        with open(self.log, "wb") as out:
            self.process = subprocess.Popen(argv, stdout=out, stderr=out, env={**env, "XDG_STATE_HOME": str(folder)})
        self.endpoint = None
        until(lambda: "listening on" in self.said() or "http://127.0.0.1" in self.said(), 20)
        for line in self.said().splitlines():
            if "listening on" in line and records is None:
                self.endpoint = "grpc://127.0.0.1:" + line.rsplit(":", 1)[1].split()[0]
        assert self.process.poll() is None and (self.endpoint or records is not None), self.said()

    def said(self):
        return self.log.read_text(errors="replace")

    def status(self, run):
        try:
            return json.loads((self.store / "runs" / run / "watchdog.json").read_text())
        except (OSError, ValueError):
            return None

    def stored(self, run, rank=0):
        parts = (self.store / "runs" / run / f"rank={rank}").glob("attempt=*/part-*.parquet")
        return sorted(step for part in parts for step in pq.read_table(part, partitioning=None).column("step").to_pylist())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.send_signal(signal.SIGCONT)
        self.process.send_signal(signal.SIGTERM)
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(20)


class Sender:
    """One DoPut stream of rank 0 of `run`: a row a call."""

    def __init__(self, server, run):
        self.run, self.source, self.client = run, ProofSource(run), fl.FlightClient(server.endpoint)
        self.writer = None

    def send(self, step):
        row = {"schema_version": 2, "run_id": self.run, "rank": 0, "attempt": 1, "step": step, "ts": time.time(), "grad_norm": 1.0,
               "record_version": 1}
        types = {"schema_version": pa.int32(), "rank": pa.int32(), "record_version": pa.int32()}
        plain = pa.RecordBatch.from_pylist([row], schema=pa.schema([
            pa.field(k, types.get(k, pa.string() if isinstance(v, str) else pa.float64() if isinstance(v, float) else pa.int64()))
            for k, v in row.items()]))
        batch, keys = self.source.prove(plain, self.source.end + 100)
        metadata = {"schema_version": 3, "run_id": self.run, "rank": 0, "min_step": step, "max_step": step, "sender_attempt": 1,
                    "end_byte_offset": self.source.end, **keys}
        if self.writer is None:
            self.writer, self.reader = self.client.do_put(fl.FlightDescriptor.for_path("runs", self.run, "rank=0"), batch.schema)
        self.writer.write_with_metadata(batch, json.dumps(metadata).encode())

    def close(self):
        try:
            self.writer.close()
        except pa.ArrowException:
            pass
        self.client.close()


def until(check, seconds=20, every=0.05):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(every)
    return None
