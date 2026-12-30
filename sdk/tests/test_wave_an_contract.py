"""The cases of `WAVE_AN_CONTRACT.md` (the read API and the catalog of step 2 of the local-first 0.1.0,
with the parts moved to 0.2.0 kept as written: detector checkpoints and compaction):
`fixtures/wave_an/cases.json`.

The server targets require the binary. The reader tests exercise scalar series and compacted stores,
with pyarrow for Parquet. Deferred targets retain their strict expected failures.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import selectors
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest


DOCUMENT = json.loads((Path(__file__).parent / "fixtures" / "wave_an" / "cases.json").read_text())
CASES = DOCUMENT["cases"]
BY_NAME = {case["name"]: case for case in CASES}

LANE_RETIRED = "0.2.0, lanes AN-4 and AN-2 (manifest.rs, http.rs): the retired listing of contract section 9"
LANE_SNAPSHOT = "0.2.0, lanes AN-3 and AN-5 (snapshot.rs, ingest.rs): the restart of contract section 7.4"
LANE_FILES = "0.2.0, lanes AN-4 and AN-2 (storage.rs, manifest.rs, http.rs): the manifest-first listing of contract sections 2.2 and 8.4"
LANE_READER = "0.2.0, lane AN-6 (evidence.py): load_records manifest-first, contract section 8.8"
RUN = "an-run"
ATTEMPT = 1732400000000
NOW_MS = 1_800_000_000_000  # the rules' clock for ages given in hours; the server's own clock in a target
HOUR_MS = 3_600_000


def _points(spec: dict) -> list[list]:
    """A series given as a constant with some steps set (`{"steps", "value", "set"}`), or as points."""
    if "points" in spec:
        return [list(p) for p in spec["points"]]
    values = {int(step): value for step, value in spec.get("set", {}).items()}
    return [[step, values.get(step, spec["value"])] for step in range(spec["steps"])]


def _rows(spec: list[dict]) -> list[dict]:
    """Rows given per attempt as `{"attempt", "steps": [first, last], "columns": {name: rule}}`; a
    column's rule is `"step/10"` or a constant."""
    rows = []
    for block in spec:
        first, last = block["steps"]
        for step in range(first, last + 1):
            row = {"run_id": RUN, "rank": 0, "attempt": block["attempt"], "step": step}
            for name, rule in block.get("columns", {}).items():
                row[name] = step / 10 if rule == "step/10" else rule
            rows.append(row)
    return rows


def compact_key(attempt: int, first: int, last: int, gen: int) -> str:
    return f"attempt={attempt}/compact-{first:08}-{last:08}-{gen:010}.parquet"


def manifest_key(number: int) -> str:
    return f"manifests/{number:010}.json"


def part_key(attempt: int, first: int, last: int) -> str:
    return f"attempt={attempt}/part-{first:08}-{last:08}.parquet"


def _parts(spec: dict) -> list[dict]:
    """Parts given as runs: `[{"first", "last", "every", "layout"}]`, each `every` steps a part."""
    parts = []
    for block in spec["runs"]:
        for first in range(block["first"], block["last"] + 1, block["every"]):
            last = min(first + block["every"] - 1, block["last"])
            parts.append({"key": part_key(spec["attempt"], first, last), "first_step": first, "last_step": last,
                          "rows": last - first + 1, "bytes": spec.get("part_bytes", 1000), "layout": block["layout"]})
    return parts


def compaction(given: dict) -> dict:
    """Sections 8.1 and 8.3: groups of consecutive parts of one layout from above the coverage, closed
    at `rows_per_file` rows or a layout change; the new manifest, whole."""
    attempt = given["attempt"]
    parts = [p for p in _parts(given) if given.get("through") is None or p["first_step"] > given["through"]]
    groups, group = [], []
    for part in parts:
        if group and part["layout"] != group[0]["layout"]:
            groups.append(group)
            group = []
        group.append(part)
        if sum(p["rows"] for p in group) >= given["rows_per_file"]:
            groups.append(group)
            group = []
    number = given["number"]
    files = []
    for index, chosen in enumerate(groups):
        first, last = chosen[0]["first_step"], chosen[-1]["last_step"]
        files.append({"key": compact_key(attempt, first, last, number), "first_step": first, "last_step": last,
                      "rows": sum(p["rows"] for p in chosen), "bytes": given["compact_bytes"][index],
                      "layout": chosen[0]["layout"], "listed_since": number, "listed_since_ms": given["written_at_ms"],
                      "inputs": [p["key"] for p in chosen]})
    manifest = {"format": "tensorquill-manifest", "v": 1, "run_id": given["run_id"], "rank": given["rank"],
                "number": number, "previous": number - 1 if number > 1 else None,
                "written_at_ms": given["written_at_ms"],
                "attempts": [{"attempt": attempt,
                              "steps": {"through": files[-1]["last_step"] if files else given.get("through"),
                                        "files": files},
                              "scalars": {"through_seq": None, "files": []}}]}
    return {"key": manifest_key(number), "manifest": manifest, "tail": [p["key"] for p in group]}


def _manifests_at(spec: dict) -> dict[int, dict]:
    """Manifests given with ages in hours (`written_age_hours`, `listed_since_age_hours`), made whole."""
    out = {}
    for number, doc in spec.items():
        made = json.loads(json.dumps(doc))
        made["written_at_ms"] = NOW_MS - made.pop("written_age_hours") * HOUR_MS
        for entry in made["attempts"]:
            for family in ("steps", "scalars"):
                for item in entry[family]["files"]:
                    item["listed_since_ms"] = NOW_MS - item.pop("listed_since_age_hours") * HOUR_MS
        out[int(number)] = made
    return out


DEFAULT_UI = "127.0.0.1:50052"  # D16, D17
FREE_PORT_HINT = "--http-listen 127.0.0.1:0"  # D20
FRAME_HEADERS = {"X-Frame-Options": "DENY", "Content-Security-Policy": "frame-ancestors 'none'"}  # D22, Q25


def _address(args: list[str]) -> str | None:
    if "--http-listen" in args:
        return args[args.index("--http-listen") + 1]
    return DEFAULT_UI if "--ui" in args else None


def http_listen(rows: list[dict]) -> list[dict]:
    """Section 2.1: which address the read API takes from `--http-listen` and `--ui` (D17), loopback only in
    0.1.0 (Q26), and the stop when the address is in use (D20)."""
    out = []
    for row in rows:
        address = _address(row["args"])
        if row.get("taken"):
            out.append({"stops": True, "exit": 1, "names": [address, FREE_PORT_HINT]})
        elif address is None:
            out.append({"http": None, "page": False})
        elif not ipaddress.ip_address(address.rsplit(":", 1)[0].strip("[]")).is_loopback:
            out.append({"refused": "loopback_only"})
        else:
            out.append({"http": address, "page": "--ui" in row["args"]})
    return out


def start_lines(rows: list[dict]) -> list[list[str]]:
    """Section 2.1 (D18, D19, Q33): the lines after Flight's on standard output."""
    out = []
    for row in rows:
        host, port = row["bound"].rsplit(":", 1)
        lines = [f"tensorquill-server http on {row['bound']}", f"http://{row['bound']}"]
        if any(row["env"].get(key) for key in ("SSH_CONNECTION", "SSH_TTY")):
            lines.append(f"on your own machine: ssh -N -L {port}:{host}:{port} <user>@<server>")
        out.append(lines)
    return out


# --- targets: the product paths ------------------------------------------------------------------


def _binary() -> str:
    path = os.environ.get("TENSORQUILL_SERVER_BIN")
    if not path or not Path(path).is_file():
        pytest.skip("needs the server binary (TENSORQUILL_SERVER_BIN)")
    return path


def _pyarrow():
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    return pa, pq


def _records(steps: range, attempt: int = ATTEMPT, grad=lambda s: 1.0, run_id: str = RUN) -> list[dict]:
    return [{"schema_version": 1, "run_id": run_id, "rank": 0, "attempt": attempt, "step": s, "ts": 1.0 + s,
             "grad_norm": grad(s), "weight_norm": 10.0 + s / 1000, "lr": [1e-3], "scalars": {"loss": 2.0 - s / 1000}}
            for s in steps]


def _write_parts(rank_folder: Path, records: list[dict], every: int) -> list[Path]:
    """Protocol 5 parts as the server names them, from the SDK's own rows."""
    pa, pq = _pyarrow()
    from tensorquill import flight

    written = []
    for at in range(0, len(records), every):
        chunk = records[at:at + every]
        folder = rank_folder / f"attempt={chunk[0]['attempt']}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"part-{chunk[0]['step']:08}-{chunk[-1]['step']:08}.parquet"
        pq.write_table(pa.Table.from_batches([flight.records_to_batch(chunk)]), path, compression="zstd")
        written.append(path)
    return written


class _Server:
    """`tensorquill-server` on a store with the read API asked for. A server that does not print its
    HTTP line, which is every server before lane AN-2, fails the test on an assertion."""

    def __init__(self, store: Path, *extra: str, token: str | None = None, http: bool = True,
                 env: dict[str, str] | None = None, lines: int | None = None) -> None:
        environment = {k: v for k, v in os.environ.items()
                       if k not in ("TENSORQUILL_TOKEN", "SSH_CONNECTION", "SSH_TTY")}
        if token:
            environment["TENSORQUILL_TOKEN"] = token
        environment.update(env or {})
        args = [_binary(), "--listen", "127.0.0.1:0", "--store", str(store), "--watchdog-seconds", "0", *extra]
        if http:
            args[3:3] = ["--http-listen", "127.0.0.1:0"]
        self.process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        env=environment)
        self.flight = self.http = None
        self.lines = lines = self._lines(lines or (2 if http else 1))
        for line in lines:
            if line.startswith("tensorquill-server listening on "):
                self.flight = "grpc://127.0.0.1:" + line.rsplit(":", 1)[1].strip()
            if line.startswith("tensorquill-server http on "):
                self.http = "http://127.0.0.1:" + line.rsplit(":", 1)[1].strip()
                self.http_address = line.removeprefix("tensorquill-server http on ").strip()
        if self.flight is None or (http and self.http is None):
            err = self.close()
            raise AssertionError(f"the server did not start as asked ({' '.join(args[1:])}): "
                                 f"exit {self.process.returncode}, stderr: {err[-600:]}")

    def _lines(self, wanted: int, deadline: float = 20.0) -> list[str]:
        """Up to `wanted` lines of the server's standard output, waiting at most `deadline` seconds. The pipe's
        descriptor is read with `os.read`, never through the buffered `stdout`: a buffered `readline` takes
        every line already in the pipe into its own buffer, where `select` cannot see them, so a line printed
        in the same write as the one before it was lost. Bytes read past the lines returned are kept on the
        object and the next call starts from them."""
        fd = self.process.stdout.fileno()
        pending = getattr(self, "_pending", b"")
        ended = False
        end = time.monotonic() + deadline
        with selectors.DefaultSelector() as chosen:
            chosen.register(fd, selectors.EVENT_READ)
            while pending.count(b"\n") < wanted and time.monotonic() < end:
                if not chosen.select(timeout=max(0.0, end - time.monotonic())):
                    break
                chunk = os.read(fd, 65536)
                if not chunk:
                    ended = True
                    break
                pending += chunk
        lines: list[str] = []
        while len(lines) < wanted and b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            lines.append(line.decode(errors="replace").strip())
        if ended and pending and len(lines) < wanted:
            lines.append(pending.decode(errors="replace").strip())
            pending = b""
        self._pending = pending
        return lines

    def get(self, path: str, token: str | None = None) -> tuple[int, object]:
        request = urllib.request.Request(self.http + path)
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body, status = response.read().decode(), response.status
        except urllib.error.HTTPError as error:
            body, status = error.read().decode(), error.code
        try:
            return status, json.loads(body)
        except ValueError:
            return status, body

    def raw(self, path: str, host: str | None, origin: str | None = None) -> tuple[int, dict, object]:
        """One GET with the `Host` and `Origin` given (no `Host` at all for None), as a browser or a
        rebinding page would send them: the status, the headers (names in lower case, as HTTP/1.1 compares
        them without regard to case) and the body."""
        port = int(self.http.rsplit(":", 1)[1])
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            connection.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
            if host is not None:
                connection.putheader("Host", host)
            if origin is not None:
                connection.putheader("Origin", origin)
            connection.endheaders()
            response = connection.getresponse()
            status, text = response.status, response.read().decode()
            headers = {name.lower(): value for name, value in response.getheaders()}
        finally:
            connection.close()
        try:
            return status, headers, json.loads(text)
        except ValueError:
            return status, headers, text

    def close(self) -> str:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(10)
        err = self.process.stderr.read()
        self.process.stdout.close()
        self.process.stderr.close()
        return err


@pytest.fixture
def server_factory():
    started: list[_Server] = []

    def start(*args, **kwargs) -> _Server:
        server = _Server(*args, **kwargs)
        started.append(server)
        return server

    yield start
    for server in started:
        if server.process.poll() is None or not server.process.stdout.closed:
            server.close()


def _rank_folder(store: Path, run_id: str = RUN) -> Path:
    return store / "runs" / run_id / "rank=0"


def test_target_api_runs_page(tmp_path, server_factory):
    case = BY_NAME["api_runs_page"]
    _pyarrow()
    store = tmp_path / "store"
    for run in case["input"]["runs"]:
        folder = store / "runs" / run["run_id"]
        _write_parts(folder / "rank=0", _records(range(10), run_id=run["run_id"]), 10)
        (folder / "run.json").write_text(json.dumps({"run_id": run["run_id"], "project": run["project"]}))
        (folder / "watchdog.json").write_text(json.dumps(
            {"run_id": run["run_id"], "written_at_ms": run["status_written_ms"], "state": "finished"}))
    server = server_factory(store)
    pages, token = [], None
    for _ in range(len(case["expect"]) + 1):
        status, body = server.get(f"/v1/runs?limit={case['input']['limit']}" + (f"&page_token={token}" if token else ""))
        assert status == 200, body
        pages.append([run["run_id"] for run in body["runs"]])
        token = body.get("next_page_token")
        if not token:
            break
    assert pages == case["expect"]


def test_target_api_errors(tmp_path, server_factory):
    case = BY_NAME["api_errors"]
    given = case["input"]
    store = tmp_path / "store"
    _write_parts(_rank_folder(store, given["run_id"]), _records(range(10), run_id=given["run_id"]), 10)
    server = server_factory(store)
    got = []
    for request in given["requests"]:
        status, body = server.get(request["path"])
        got.append({"status": status, "code": body["error"]["code"] if isinstance(body, dict) and "error" in body else None})
    assert got == case["expect"]


@pytest.mark.parametrize("name", ["series_keeps_spikes", "series_short_is_whole"])
def test_target_series(tmp_path, server_factory, name):
    case = BY_NAME[name]
    points = _points(case["input"]["series"])
    values = {step: value for step, value in points}
    store = tmp_path / "store"
    _write_parts(_rank_folder(store), _records(range(len(points)), grad=lambda s: float(values[s])), 50)
    server = server_factory(store)
    status, body = server.get(f"/v1/runs/{RUN}/ranks/0/series?kind=grad_norm&points={case['input']['points']}")
    assert status == 200, body
    got = {key: body.get(key) for key in ("points", "downsampled", "of", "buckets")}
    assert got == case["expect"]


def test_target_scan_pages_by_step_range(tmp_path, server_factory):
    case = BY_NAME["scan_pages_by_step_range"]
    given = case["input"]
    store = tmp_path / "store"
    rows = _rows(given["rows"])
    records = _records(range(len(rows)), grad=lambda s: s / 10)
    _write_parts(_rank_folder(store), records, 10)
    server = server_factory(store)
    query = (f"/v1/runs/{RUN}/ranks/0/rows?columns={','.join(given['columns'])}&from_step={given['from_step']}"
             f"&to_step={given['to_step']}&page_size={given['page_size']}")
    pages, token = [], None
    for _ in range(len(case["expect"]["pages"]) + 1):
        status, body = server.get(query + (f"&page_token={token}" if token else ""))
        assert status == 200, body
        token = body.get("next_page_token")
        pages.append({"rows": body["rows"], "next": bool(token)})
        if not token:
            break
    assert pages == case["expect"]["pages"]


def test_target_host_allowlist(tmp_path, server_factory):
    """Section 6.2.1: each request of case `host_allowlist` sent with its own `Host` and `Origin`, to a server
    told `--allow-host` for the case's extra name."""
    case = BY_NAME["host_allowlist"]
    extra = [arg for name in case["input"]["allow_host"] for arg in ("--allow-host", name)]
    server = server_factory(tmp_path / "store", *extra)
    got = []
    for request in case["input"]["requests"]:
        status, _, body = server.raw(request["path"], request.get("host"), request.get("origin"))
        got.append({"status": status, "code": body["error"]["code"] if isinstance(body, dict) and "error" in body else None})
    assert got == case["expect"]


def test_target_framing_refused(tmp_path, server_factory):
    """Section 6.2.1 (D22): the two headers on every answer, a refusal and an error included."""
    case = BY_NAME["framing_refused"]
    server = server_factory(tmp_path / "store")
    got = []
    for request in case["input"]["requests"]:
        _, headers, _ = server.raw(request["path"], request.get("host", server.http_address))
        got.append({name: headers.get(name.lower()) for name in FRAME_HEADERS})
    assert got == case["expect"]


def test_target_start_lines(tmp_path, server_factory):
    """Section 2.1 (D18, D19): after Flight's line, the address, the URL, and the tunnel hint when the server
    is started from an SSH session."""
    ssh = {"SSH_CONNECTION": "10.0.0.2 52000 10.0.0.9 22"}
    server = server_factory(tmp_path / "store", env=ssh, lines=4)
    assert server.lines[0].startswith("tensorquill-server listening on "), server.lines
    assert server.lines[1:] == start_lines([{"bound": server.http_address, "env": ssh}])[0]


def test_target_port_taken(tmp_path):
    """Section 2.1 (D20): an address in use stops the server, exit 1, with a line naming the address and
    `--http-listen 127.0.0.1:0`. On the base the server refuses `--http-listen` itself (exit 2), and its message
    names neither."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        address = f"127.0.0.1:{taken.getsockname()[1]}"
        args = [_binary(), "--listen", "127.0.0.1:0", "--store", str(tmp_path / "store"), "--watchdog-seconds", "0",
                "--http-listen", address]
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env={k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"})
        try:
            out, err = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGTERM)
            out, err = process.communicate(timeout=30)
            raise AssertionError(f"the server went on with {address} in use: {out[-300:]}")  # noqa: B904 the timeout is kept as its context
    expect = http_listen([{"args": ["--http-listen", address], "taken": True}])[0]
    assert process.returncode == expect["exit"], (process.returncode, err[-300:])
    line = next((line for line in err.splitlines() if all(name in line for name in expect["names"])), None)
    assert line is not None, err[-600:]


def _scalar_store(root: Path, given: dict) -> Path:
    """A store holding a scenario of a scalar series case: the training records as `part-*` objects and the
    scalar-only records as `scalars-*` objects (`WAVE_AL_CONTRACT.md` section 4.5), each attempt in its folder,
    with the rank's attempt order; rows made by the SDK's own `flight.record_to_row`."""
    pa, pq = _pyarrow()
    from tensorquill import flight

    schema = flight.flight_schema()
    rank = _rank_folder(root)
    training: dict[int, list[dict]] = {}
    for item in given["training"]:
        training.setdefault(item["attempt"], []).append(
            {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": item["attempt"], "step": item["step"],
             "ts": 1.0 + item["step"], "grad_norm": 1.0, "scalars": item["scalars"]})
    scalar_only: dict[int, list[dict]] = {}
    for item in given["scalar_only"]:
        scalar_only.setdefault(item["attempt"], []).append(
            {"schema_version": 2, "record": "scalars", "run_id": RUN, "rank": 0, "attempt": item["attempt"],
             "step": item["step"], "seq": item["seq"], "ts": 100.0 + item["seq"], "scalars": item["scalars"]})
    for attempt, records in training.items():
        folder = rank / f"attempt={attempt}"
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist([flight.record_to_row(r) for r in records], schema=schema),
                       folder / f"part-{records[0]['step']:08}-{records[-1]['step']:08}.parquet", compression="zstd")
    for attempt, records in scalar_only.items():
        records.sort(key=lambda record: record["seq"])
        folder = rank / f"attempt={attempt}"
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist([flight.record_to_row(r) for r in records], schema=schema),
                       folder / f"scalars-{records[0]['seq']:08}-{records[-1]['seq']:08}.parquet", compression="zstd")
    (rank / "attempts.json").write_text(json.dumps({"schema_version": 1, "run_id": RUN, "rank": 0, "attempts": [
        {"attempt": attempt, "by": "claim"} for attempt in given["order"]]}))
    return root / "runs" / RUN


def _resolved_scenario(name: str) -> tuple[dict, list]:
    """The scenario of a scalar series case read with the default `attempts=resolved`, and its points."""
    case = BY_NAME[name]
    if isinstance(case["input"], list):
        index = next(i for i, given in enumerate(case["input"]) if given.get("attempts", "resolved") == "resolved")
        return case["input"][index], case["expect"][index]["points"]
    return case["input"], case["expect"]["points"]


@pytest.mark.parametrize("name", ["scalar_series_merge", "scalar_series_rolled_back"])
def test_pin_scalar_series_python_reader(tmp_path, name):
    """D13 on the base: today's `evidence.scalar_series` on a store of `part-*` and `scalars-*` objects gives the
    case's resolved points, the series the read API must give too."""
    from tensorquill import evidence

    given, points = _resolved_scenario(name)
    run = _scalar_store(tmp_path, given)
    assert evidence.scalar_series(run)[given["name"]] == points


@pytest.mark.parametrize("name", ["scalar_series_merge", "scalar_series_rolled_back"])
def test_target_scalar_series_over_http(tmp_path, server_factory, name):
    given, points = _resolved_scenario(name)
    _scalar_store(tmp_path / "store", given)
    server = server_factory(tmp_path / "store")
    status, body = server.get(f"/v1/runs/{RUN}/ranks/0/series?kind=scalar&name={given['name']}")
    assert status == 200, body
    assert (body["points"], body["downsampled"]) == (points, False)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=LANE_RETIRED)
def test_target_retired_listing(tmp_path, server_factory):
    case = BY_NAME["retired_listing"]
    given = case["input"]
    rank = _rank_folder(tmp_path / "store")
    now = time.time() * 1000
    for key, hours in given["listing"].items():
        path = rank / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        stamp = (now - hours * HOUR_MS) / 1000
        os.utime(path, (stamp, stamp))
    for number, doc in _manifests_at(given["manifests"]).items():
        shift = now - NOW_MS
        doc["written_at_ms"] += shift
        for entry in doc["attempts"]:
            for family in ("steps", "scalars"):
                for item in entry[family]["files"]:
                    item["listed_since_ms"] += shift
        (rank / manifest_key(number)).write_text(json.dumps(doc))
    server = server_factory(tmp_path / "store")
    status, body = server.get(f"/v1/retired?run_id={RUN}&grace_hours={given['grace_hours']}")
    assert status == 200, body
    prefix = f"runs/{RUN}/rank=0/"
    got = sorted([item["key"].removeprefix(prefix), item["reason"]] for item in body["retired"])
    assert got == case["expect"]["retired"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=LANE_FILES)
def test_target_files_in_replay_order(tmp_path, server_factory):
    """Section 2.2's `/v1/runs/{id}/files`: the objects a reader reads, each once, in the order the
    manifest-first replay reads them (section 8.4), so the names and the order are seen from outside.
    The objects are empty: neither the listing nor the manifest is read for rows."""
    case = BY_NAME["replay_manifest_first_order"]
    given = case["input"]
    rank = _rank_folder(tmp_path / "store")
    for key in given["listing"]:
        path = rank / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    for number, doc in given["manifests"].items():
        (rank / manifest_key(int(number))).write_text(json.dumps(doc) if int(number) not in given["unreadable"] else "{")
    (rank / "attempts.json").write_text(json.dumps({"schema_version": 1, "run_id": RUN, "rank": 0, "attempts": [
        {"attempt": attempt, "by": "claim"} for attempt in given["order"]]}))
    server = server_factory(tmp_path / "store")
    status, body = server.get(f"/v1/runs/{RUN}/files?rank=0")
    assert status == 200, body
    prefix = f"runs/{RUN}/rank=0/"
    assert [item["key"].removeprefix(prefix) for item in body["files"]] == case["expect"]["read"]


def _put(endpoint: str, batches: list, start: int) -> int:
    """One DoPut stream, an acknowledgement awaited per batch, as the SDK's sender does: each batch the next 1,000
    bytes of the file from `start` (metadata version 3, `ProofSource`)."""
    flight = pytest.importorskip("pyarrow.flight")
    import pyarrow as pa
    from conftest import ProofSource

    source = ProofSource(RUN)
    source.end = start
    client = flight.FlightClient(endpoint)
    descriptor = flight.FlightDescriptor.for_path("runs", RUN, "rank=0")
    writer, reader = None, None
    for plain in batches:
        steps = plain.column("step").to_pylist()
        batch, proof = source.prove(plain, source.end + 1000)
        if writer is None:
            writer, reader = client.do_put(descriptor, batch.schema)
        metadata = {"schema_version": 3, "run_id": RUN, "rank": 0, "min_step": min(steps), "max_step": max(steps),
                    "end_byte_offset": source.end, **proof}
        writer.write_with_metadata(batch, pa.py_buffer(json.dumps(metadata).encode()))
        assert reader.read() is not None, "no acknowledgement"
    writer.done_writing()
    writer.close()
    client.close()
    return source.end


def _report_reaches(rank: Path, last_step: int, deadline: float = 60.0) -> bytes:
    path = rank / "incidents.json"
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        if path.is_file():
            data = path.read_bytes()
            try:
                reached = json.loads(data).get("last_step")
                if isinstance(reached, int) and reached >= last_step:
                    return data
            except ValueError:
                pass
        time.sleep(0.1)
    raise AssertionError(f"the report never reached step {last_step}")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=LANE_SNAPSHOT)
def test_target_snapshot_restart_equals_replay(tmp_path, server_factory):
    """Section 7.4's requirement: a report after a restart from a snapshot equals the report after a full
    replay of the same parts, byte for byte. `--snapshot-every-parts` is the test setting section 13.3
    names; 0 turns snapshots off. The server has no detectors of its own (they were retired): the rank's
    `incidents.json` waited for here is written only by a judge, so when this target lands its servers need
    the judge beside them. Today it fails at the start, on a server that refuses `--snapshot-every-parts`."""
    _pyarrow()
    from tensorquill import flight

    records = _records(range(350), grad=lambda s: 40.0 if s == 330 else 1.0 + (s % 7) / 10)
    batches = [flight.records_to_batch(records[at:at + 50]) for at in range(0, 350, 50)]
    first = tmp_path / "with-snapshots"
    server = server_factory(first, "--flush-steps", "50", "--snapshot-every-parts", "1", http=False)
    offset = _put(server.flight, batches[:6], 0)
    _report_reaches(_rank_folder(first), 299)
    server.close()
    snapshots = sorted((_rank_folder(first) / "checkpoints").glob("state-*.json.zst"))
    assert snapshots, "no snapshot was written"
    second = tmp_path / "replayed"
    shutil.copytree(first, second, ignore=shutil.ignore_patterns("checkpoints"))
    reports = []
    for store, every in ((first, "1"), (second, "0")):
        restarted = server_factory(store, "--flush-steps", "50", "--snapshot-every-parts", every, http=False)
        _put(restarted.flight, batches[6:], offset)
        reports.append(_report_reaches(_rank_folder(store), 349))
        restarted.close()
    assert reports[0] == reports[1]


def _compacted_store(root: Path, delete_inputs: bool) -> tuple[Path, list[int]]:
    """A rank of 250 steps in 50-step parts, steps 0 to 199 compacted into one file listed by manifest 1
    (section 8.3), its inputs kept or deleted as an operator would after the retired listing."""
    pa, pq = _pyarrow()
    from tensorquill import flight

    records = _records(range(250))
    rank = _rank_folder(root)
    parts = _write_parts(rank, records, 50)
    compacted = rank / compact_key(ATTEMPT, 0, 199, 1)
    pq.write_table(pa.Table.from_batches([flight.records_to_batch(records[:200])]), compacted, compression="zstd")
    plan = compaction({"run_id": RUN, "rank": 0, "attempt": ATTEMPT, "runs": [
        {"first": 0, "last": 249, "every": 50, "layout": 5}], "rows_per_file": 200, "number": 1,
        "written_at_ms": NOW_MS, "compact_bytes": [compacted.stat().st_size]})
    assert plan["manifest"]["attempts"][0]["steps"]["files"][0]["key"] == compacted.relative_to(rank).as_posix()
    (rank / "manifests").mkdir()
    (rank / plan["key"]).write_text(json.dumps(plan["manifest"]))
    if delete_inputs:
        for part in parts[:4]:
            part.unlink()
    return root / "runs" / RUN, list(range(250))


def test_pin_load_records_reads_each_step_once(tmp_path):
    """D7: with every input kept, today's `load_records` reads `part-*` only, so each step once."""
    from tensorquill import evidence

    folder, steps = _compacted_store(tmp_path, delete_inputs=False)
    assert [r["step"] for r in evidence.load_records(folder)] == steps


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=LANE_READER)
def test_target_load_records_after_operator_delete(tmp_path):
    from tensorquill import evidence

    folder, steps = _compacted_store(tmp_path, delete_inputs=True)
    assert [r["step"] for r in evidence.load_records(folder)] == steps
