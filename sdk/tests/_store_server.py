"""The real server on a scratch store, for tests of what it stores and answers: its read API, one Flight batch as the SDK sends
it, the judge's PUT, and rank files as the SDK writes them. A test file that uses it sets `pytestmark = needs_server`: the
binary is the one `conftest.py` names (`TENSORQUILL_SERVER_BIN`, else the newest under `server/target`)."""
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import SERVER_BIN_ENV, ProofSource

BINARY = os.environ.get(SERVER_BIN_ENV)
needs_server = pytest.mark.skipif(not BINARY, reason="tensorquill-server is not built")
TOKEN = "judge-token-0123456789abcdef0123456789"


class Server:
    """The server on `store`, its state folder (the catalog's place) `state`; `records` for the folder route. SIGTERM at the end."""

    def __init__(self, store, state, *extra, records=None, viewer=False, judge=False):
        store, state = Path(store), Path(state)
        state.mkdir(parents=True, exist_ok=True)
        argv = [BINARY, "--store", str(store), "--http-listen", "127.0.0.1:0"]
        if records is not None:
            argv += ["--records", str(records)]
        elif not viewer:
            argv += ["--listen", "127.0.0.1:0"]
        if not viewer:
            argv += ["--flush-seconds", "0.2", "--watchdog-seconds", "0.2"]
        env = {k: v for k, v in os.environ.items() if k not in ("TENSORQUILL_TOKEN", "TENSORQUILL_JUDGE_TOKEN")}
        env["XDG_STATE_HOME"] = str(state)
        if judge:
            env["TENSORQUILL_JUDGE_TOKEN"] = TOKEN
        self.log = state / ("server.%d.log" % time.time_ns())
        with open(self.log, "wb") as out:
            self.process = subprocess.Popen([*argv, *map(str, extra)], stdout=out, stderr=out, env=env)
        self.endpoint = self.http = None
        needs_flight = records is None and not viewer
        until(lambda: self._ports() and self.http and (self.endpoint or not needs_flight), 20)
        assert self.http, self.said()

    def _ports(self):
        for text in self.said().splitlines():
            if "listening on" in text and self.endpoint is None and "http" not in text:
                self.endpoint = "grpc://127.0.0.1:" + text.rsplit(":", 1)[1].split()[0]
            if text.startswith("http://127.0.0.1:"):
                self.http = text.split("http://", 1)[1].split("/")[0].strip()
        return True

    def said(self):
        return self.log.read_text(errors="replace")

    def rss_kib(self):
        return int(subprocess.run(["ps", "-o", "rss=", "-p", str(self.process.pid)], capture_output=True, text=True).stdout or 0)

    def kill(self):
        self.process.kill()
        self.process.wait(20)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                self.kill()


def request(address, method, path, headers=None, body=None, timeout=60):
    host, port = address.rsplit(":", 1)
    connection = http.client.HTTPConnection(host, int(port), timeout=timeout)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        answer = connection.getresponse()
        data = answer.read()
        kind = answer.getheader("content-type", "")
        return answer.status, json.loads(data) if "json" in kind and data else data
    finally:
        connection.close()


def get(server, path):
    return request(server.http, "GET", path)


def judge_put(server, run, rank, report):
    body = report if isinstance(report, bytes) else json.dumps(report).encode()
    return request(server.http, "PUT", f"/v1/judge/runs/{run}/ranks/{rank}/report",
                   {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}, body)[0]


def report(run, rank, attempt, last_step, incidents=()):
    return {"schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": rank, "attempt": attempt, "last_step": last_step,
            "steps": last_step + 1, "incidents": list(incidents), "not_checked": [], "engine": "python",
            "kind_checks": {"non_finite": {"value": "checked", "records": 1, "records_needed": 1, "enough_history": True}}}


def until(check, seconds=20, every=0.1):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            value = check()
            if value:
                return value
        except (OSError, KeyError, IndexError, ValueError, TypeError, http.client.HTTPException):
            pass
        time.sleep(every)
    return None


def catalog_ready(server):
    return until(lambda: (lambda c: c["state"] == "ready" and c["stale"] == 0)(get(server, "/v1/status")[1]["catalog"]), 60, 0.05)


def listed(server):
    return {run["run_id"]: run for run in get(server, "/v1/runs?limit=1000")[1]["runs"]}


_sources = {}


def put(endpoint, run, rank, steps, attempt=1, change=None, metadata=None):
    """`steps` in one batch at the next 100 bytes of the rank's source; returns the server's answers, or raises Arrow's error."""
    import pyarrow as pa
    import pyarrow.flight as fl

    from tensorquill import flight

    source = _sources.setdefault((endpoint, run, rank), ProofSource(run, rank))
    rows = []
    for step in steps:
        row = flight.record_to_row({"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": 0, "grad_norm": 1.0})
        row["step"] = step
        rows.append(row)
    batch = pa.RecordBatch.from_pylist(rows, schema=flight.flight_schema())
    if change:
        batch = change(batch)
    start = source.end
    batch, proof = source.prove(batch, start + 100, start)
    client = fl.FlightClient(endpoint)
    answers = []
    try:
        writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", run, f"rank={rank}"), batch.schema)
        writer.write_with_metadata(batch, pa.py_buffer(json.dumps({
            "schema_version": flight.SCHEMA_VERSION, "run_id": run, "rank": rank, "min_step": min(steps), "max_step": max(steps),
            "end_byte_offset": source.end, **proof, **(metadata or {})}).encode()))
        writer.done_writing()
        while (answer := reader.read()) is not None:
            answers.append(json.loads(answer.to_pybytes()))
        writer.close()
    finally:
        client.close()
    return answers


def stored(store, run, rank=0):
    import pyarrow.parquet as pq

    parts = sorted((Path(store) / "runs" / run / f"rank={rank}").glob("attempt=*/part-*.parquet"))
    return sorted(step for part in parts for step in pq.read_table(part, partitioning=None).column("step").to_pylist())


def status(store, run):
    return json.loads((Path(store) / "runs" / run / "watchdog.json").read_text())


def rank_of(store, run, rank=0):
    return next(entry for entry in status(store, run)["ranks"] if entry["rank"] == rank)


def line(run, step, rank=0, attempt=1, **fields):
    return json.dumps({"schema_version": 1, "run_id": run, "rank": rank, "attempt": attempt, "step": step, "ts": float(step),
                       "grad_norm": 1.0, "loss": 1.0, **fields}) + "\n"


def lines(run, steps, **fields):
    return "".join(line(run, step, **fields) for step in steps)


def end_marker(folder, run, size, attempt=1, rank=0, outcome="closed", **more):
    """The end marker as `sink.write_end_marker` leaves it (written aside, then renamed)."""
    path = Path(folder) / f"{run}.rank{rank}.end.json"
    aside = Path(str(path) + ".tmp")
    aside.write_text(json.dumps({"marker": "tensorquill_run_end", "version": 1, "run_id": run, "rank": rank, "attempt": attempt,
                                 "closed_at": 1.0, "records_bytes": size, "outcome": outcome, **more}))
    os.replace(aside, path)


def beat(folder, run, attempt=1, n=1, rank=0, interval=15):
    path = Path(folder) / f"{run}.rank{rank}.beat.json"
    aside = Path(str(path) + ".tmp")
    aside.write_text(json.dumps({"marker": "tensorquill_beat", "version": 1, "run_id": run, "rank": rank, "attempt": attempt,
                                 "phase": "train", "work": n, "beat": n, "interval_seconds": interval}))
    os.replace(aside, path)


def cli(store, run, out, *extra):
    """`python -m tensorquill <store>/runs/<run>`: (exit code, standard output, standard error)."""
    done = subprocess.run([sys.executable, "-m", "tensorquill", str(Path(store) / "runs" / run), "-o", str(out), *extra],
                          capture_output=True, text=True, timeout=120)
    return done.returncode, done.stdout, done.stderr
