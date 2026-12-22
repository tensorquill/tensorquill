"""The real server with the page on a store of its own, one proved DoPut, a heartbeat, and a stream held open by a process of its
own (this file run as a program), for tests that kill a sender. Every file is under the test's `tmp_path`, the catalog too.
A test file that uses it sets `pytestmark = needs_server`."""
import contextlib
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.flight as fl

from _store_server import BINARY, needs_server  # noqa: F401
from conftest import ProofSource
from tensorquill import flight

END = {"state": "closed", "outcome": "closed"}


def until(check, seconds=20.0, every=0.05):
    """The first true value of `check()`, or its last value when `seconds` pass. A failed look counts as not yet."""
    end, value = time.monotonic() + seconds, None
    while time.monotonic() < end:
        with contextlib.suppress(OSError, ValueError, KeyError, IndexError, http.client.HTTPException):
            value = check()
            if value:
                return value
        time.sleep(every)
    return value


class Server:
    def __init__(self, tmp_path, *flags, store=None, flight=True, cwd=None, env=None):
        self.store, self.home = Path(store or tmp_path / "store"), Path(tmp_path)
        self.err_path = self.home / f"server-{time.time_ns()}.err"
        argv = [BINARY, "--store", str(store or self.store), "--http-listen", "127.0.0.1:0", "--ui", *map(str, flags)]
        if flight:
            argv += ["--listen", "127.0.0.1:0"]
        kept = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
        with open(self.err_path, "wb") as err:
            self.process = subprocess.Popen(argv, stdout=err, stderr=err, cwd=cwd, env={**kept, "XDG_STATE_HOME": str(self.home / "state"), **(env or {})})
        until(lambda: self.process.poll() is not None or (self._after("http://127.0.0.1:") and (not flight or self._port())), 20)
        port, flight_port = self._after("http://127.0.0.1:"), self._port()
        self.http = port and "127.0.0.1:" + port
        self.endpoint = flight_port and "grpc://127.0.0.1:" + flight_port

    def _after(self, text):
        said = self.said()
        return said.split(text, 1)[1].split("/")[0].split()[0].rstrip(".,;)") if text in said else None

    def _port(self):
        for line in self.said().splitlines():
            if "listening on" in line and "http" not in line:
                return line.rsplit(":", 1)[1].split()[0]
        return None

    def said(self):
        return self.err_path.read_text(errors="replace")

    def stop(self, sig=signal.SIGTERM, wait=30):
        if self.process.poll() is None:
            self.process.send_signal(sig)
        try:
            return self.process.wait(wait)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(20)
            return None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()

    def request(self, method, path, body=None, headers=None, timeout=30):
        host, port = self.http.rsplit(":", 1)
        connection = http.client.HTTPConnection(host, int(port), timeout=timeout)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            answer = connection.getresponse()
            data = answer.read()
            return answer.status, json.loads(data) if data[:1] in (b"{", b"[") else data
        finally:
            connection.close()

    def get(self, path, timeout=30):
        return self.request("GET", path, timeout=timeout)

    def status(self, run):
        return json.loads((self.store / "runs" / run / "watchdog.json").read_text())


def rows(run, rank, steps, attempt, change=None, **fields):
    built = []
    for step in steps:
        row = flight.record_to_row({"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step, "grad_norm": 1.0, **fields})
        built.append(row)
    batch = pa.RecordBatch.from_pylist(built, schema=flight.flight_schema())
    return change(batch) if change else batch


def put(endpoint, run, rank, steps, attempt=1, source=None, change=None, meta=None, **fields):
    """One batch over a stream of its own, closed cleanly. The acknowledgements, or the refusal's text."""
    steps, source = list(steps), source or ProofSource(run, rank)
    batch, proof = source.prove(rows(run, rank, steps, attempt, change, **fields), source.end + 100)
    said = {"schema_version": flight.SCHEMA_VERSION, "run_id": run, "rank": rank, "min_step": min(steps), "max_step": max(steps),
            "end_byte_offset": source.end, **proof, **(meta or {})}
    client, answers = fl.FlightClient(endpoint), []
    try:
        writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", run, f"rank={rank}"), batch.schema, fl.FlightCallOptions(timeout=30))
        writer.write_with_metadata(batch, pa.py_buffer(json.dumps(said).encode()))
        writer.done_writing()
        while (answer := reader.read()) is not None:
            answers.append(json.loads(answer.to_pybytes()))
        writer.close()
        return answers
    except (pa.ArrowException, fl.FlightError) as error:
        return f"{type(error).__name__}: {error}"
    finally:
        client.close()


def heartbeat(endpoint, run, rank=0, phase="train", interval_seconds=0.5, **fields):
    client = fl.FlightClient(endpoint)
    try:
        body = json.dumps({"run_id": run, "rank": rank, "phase": phase, "interval_seconds": interval_seconds, **fields}).encode()
        list(client.do_action(fl.Action("heartbeat", body), fl.FlightCallOptions(timeout=10)))
    finally:
        client.close()


class Sender:
    """A DoPut stream held open by a process of its own, so that ending the process drops it as a killed job does."""

    def __init__(self, endpoint, run, rank=0, attempt=1, start=0):
        self.process = subprocess.Popen([sys.executable, __file__, endpoint, run, str(rank), str(attempt), str(start)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.process.stdout.readline().strip() == "open"

    def _do(self, **say):
        self.process.stdin.write(json.dumps(say) + "\n")
        self.process.stdin.flush()
        assert self.process.stdout.readline().strip() == "done"

    def batch(self, steps, **meta):
        self._do(steps=list(steps), meta=meta)

    def end(self, end=END):
        self._do(end=end)
        self.process.wait(20)

    def kill(self):
        self.process.kill()
        self.process.wait(20)
        self.process.stdin.close()
        self.process.stdout.close()


def _hold(endpoint, run, rank, attempt, start):
    rank, attempt, source = int(rank), int(attempt), ProofSource(run, int(rank))
    source.end = int(start)
    client = fl.FlightClient(endpoint)
    writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", run, f"rank={rank}"), flight.sent_schema())
    print("open", flush=True)

    def meta(**more):
        return pa.py_buffer(json.dumps({"schema_version": flight.SCHEMA_VERSION, "run_id": run, "rank": rank, "start_byte_offset": source.end,
                                        "end_byte_offset": source.end, "sender_attempt": attempt, "end_version": 1, "source_id": source.source_id,
                                        "skipped": [], **more}).encode())

    for line in sys.stdin:
        say = json.loads(line)
        if "steps" in say:
            batch, proof = source.prove(rows(run, rank, say["steps"], attempt), source.end + 100)
            writer.write_with_metadata(batch, meta(**{**proof, "min_step": min(say["steps"]), "max_step": max(say["steps"]), **say["meta"]}))
            print("done", flush=True)
        else:
            writer.write_with_metadata(pa.RecordBatch.from_pylist([], schema=flight.sent_schema()), meta(rank_end=say["end"]))
            writer.done_writing()
            while reader.read() is not None:
                pass
            writer.close()
            print("done", flush=True)
            break


if __name__ == "__main__":
    _hold(*sys.argv[1:])
