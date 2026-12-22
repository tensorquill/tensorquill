"""What the read API answers for what the real server stored: a rank's end, a document that is cut short, and cells of Arrow types
that no sender of the SDK's writes."""
import datetime
import decimal
import json
import urllib.request

import pytest

from _store_server import (Server, catalog_ready, end_marker, get, judge_put, lines, needs_server, put, rank_of, report, stored, until)

pytestmark = needs_server


@pytest.mark.parametrize("flags", [[], ["--catalog", "off"]], ids=["the catalog", "the store"])
def test_a_ranks_row_gives_its_end_as_the_status_holds_it(tmp_path, flags):
    """Until Dec 22, 2026 `end_state` was read from a key no server writes, so a rank that closed on an exception read `finished` with
    no end."""
    folder, store = tmp_path / "records", tmp_path / "store"
    folder.mkdir()
    for rank in (0, 1):
        (folder / f"r.rank{rank}.jsonl").write_text(lines("r", range(3), rank=rank))
    end_marker(folder, "r", (folder / "r.rank0.jsonl").stat().st_size, outcome="raised", exception="RuntimeError")
    with Server(store, tmp_path / "state", *flags, records=folder) as server:
        if not flags:
            assert catalog_ready(server)
        assert until(lambda: rank_of(store, "r").get("ended") and rank_of(store, "r", 1))
        rows = until(lambda: (lambda ranks: ranks if len(ranks) == 2 and ranks[0]["state"] == "finished" else None)(
            get(server, "/v1/runs/r/ranks")[1]["ranks"]))
    ended = rank_of(store, "r")["ended"]
    assert ended == {"state": "closed", "outcome": "raised", "exception": "RuntimeError"}
    assert rows[0]["end_state"] is not None, f"the status holds {ended}, the row {rows[0]}"
    assert json.loads(rows[0]["end_state"]) == ended
    assert rows[1]["end_state"] is None


@pytest.fixture(scope="module")
def judged(tmp_path_factory):
    """A store of one run with a rank of two attempts, judged with one incident, left by a clean stop."""
    folder = tmp_path_factory.mktemp("judged")
    with Server(folder / "store", folder / "state", judge=True) as server:
        for attempt in (1, 2):
            put(server.endpoint, "r", 0, range(3 * attempt - 3, 3 * attempt), attempt=attempt,
                metadata={"run_manifest": {"run_id": "r", "project": "p", "world_size": 1}})
        assert until(lambda: len(stored(folder / "store", "r")) == 6)
        spike = {"kind": "grad_spike", "class": "anomaly", "step": 4}
        assert judge_put(server, "r", 0, report("r", 0, 2, 5, [spike])) == 204
    assert server.process.returncode == 0
    return folder / "store"


SUMMARIES = ("/v1/runs", "/v1/runs/r", "/v1/runs/r/ranks", "/v1/runs/r/incidents", "/v1/runs/r/ranks/0/series?kind=grad_norm")


@pytest.mark.parametrize("name", ["watchdog.json", "run.json", "rank=0/incidents.json", "rank=0/attempts.json"])
def test_a_document_that_is_cut_short_is_named_in_the_log(judged, tmp_path, name):
    """A summary takes a document that is not JSON as one that is not there, and answers 200. Until Dec 22, 2026 nothing said so: a
    judged run whose report was cut read as one with no incident, and the log was empty."""
    path = judged / "runs" / "r" / name
    whole = path.read_text()
    path.write_text(whole[:-20])
    try:
        with Server(judged, tmp_path / "state", viewer=True) as server:
            codes = [get(server, question)[0] for _ in range(2) for question in SUMMARIES]
            log = server.said()
    finally:
        path.write_text(whole)
    assert codes == [200] * 10, codes
    said = [entry for entry in log.splitlines() if f"runs/r/{name} cannot be read" in entry]
    assert len(said) == 1, f"{name} was cut, every answer is 200, and the log says: {log}"


def test_a_report_that_is_cut_short_is_named_when_the_catalog_is_built(judged, tmp_path):
    path = judged / "runs" / "r" / "rank=0" / "incidents.json"
    whole = path.read_text()
    path.write_text(whole[:-20])
    try:
        with Server(judged, tmp_path / "state") as server:
            assert catalog_ready(server)
            incidents, log = get(server, "/v1/runs/r/incidents"), server.said()
    finally:
        path.write_text(whole)
    assert incidents == (200, {"run_id": "r", "incidents": []})
    assert [entry for entry in log.splitlines() if "the catalog cannot read" in entry and "runs/r/rank=0/incidents.json" in entry], log


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cells")
    with Server(folder / "store", folder / "state", "--flush-steps", "1") as running:
        yield running


NOON = datetime.datetime(2026, 12, 22, 12, 0, tzinfo=datetime.timezone.utc)


def cells():
    """By name: a column of two or three rows of an Arrow type, and what each row reads as."""
    import pyarrow as pa

    return {
        "a time in UTC": (pa.array([NOON, None], pa.timestamp("us", "UTC")), ["2026-12-22T12:00:00Z", None]),
        "a time in a named zone": (pa.array([NOON, None], pa.timestamp("us", "America/New_York")), ["2026-12-22T12:00:00Z", None]),
        "nanoseconds in a named zone": (pa.array([1000], pa.timestamp("ns", "Asia/Tokyo")), ["1970-01-01T00:00:00.000001Z"]),
        "milliseconds in a named zone": (pa.array([1], pa.timestamp("ms", "Asia/Tokyo")), ["1970-01-01T00:00:00.001Z"]),
        "seconds in a named zone": (pa.array([1], pa.timestamp("s", "Asia/Tokyo")), ["1970-01-01T00:00:01Z"]),
        "a time at an offset": (pa.array([NOON, None], pa.timestamp("us", "+02:00")), ["2026-12-22T14:00:00+02:00", None]),
        "Arrow's null type": (pa.nulls(2), [None, None]),
        "a list of nulls": (pa.array([[None, None], None], pa.list_(pa.null())), [[None, None], None]),
        "a half float": (pa.array([0.5, None, float("nan")], pa.float16()), [0.5, None, "nan"]),
        "a list view": (pa.array([[1, 2], None, []], pa.list_view(pa.int32())), [[1, 2], None, []]),
    }


NAMES = ["a time in UTC", "a time in a named zone", "nanoseconds in a named zone", "milliseconds in a named zone",
         "seconds in a named zone", "a time at an offset", "Arrow's null type", "a list of nulls", "a half float", "a list view"]


@pytest.mark.parametrize("name", NAMES)
def test_a_cell_reads_as_the_value_that_was_stored(server, name):
    """Until Dec 22, 2026 a time in a named zone read null, a null of Arrow's null type "", a half float and a list view as text."""
    column, right = cells()[name]
    run = f"cell-{NAMES.index(name)}"
    put(server.endpoint, run, 0, range(len(column)), change=lambda batch: batch.append_column("zz", column))
    rows = until(lambda: get(server, f"/v1/runs/{run}/ranks/0/rows?columns=zz")[1]["rows"])
    got = [row["zz"] for row in rows]
    assert got == right, f"{name}: stored {column.to_pylist()}, read {got}"


def test_a_map_that_names_a_key_twice_reads_as_the_sdk_reads_it(server):
    """Once, with its last value at its first place, as Python's `dict` takes the pairs, in the rows and in its series. Until Dec 22,
    2026 the rows named the key twice and the series gave its first value."""
    import pyarrow as pa

    twice = pa.array([[("w.b", 1.0), ("w.a", 7.0), ("w.b", 2.0)]], pa.map_(pa.string(), pa.float64()))

    def change(batch):
        return batch.set_column(batch.schema.get_field_index("grad_norms"), "grad_norms", twice)

    put(server.endpoint, "twice", 0, [0], change=change)
    assert until(lambda: get(server, "/v1/runs/twice/ranks/0/rows?columns=grad_norms")[1]["rows"])
    with urllib.request.urlopen(f"http://{server.http}/v1/runs/twice/ranks/0/rows?columns=grad_norms") as answer:
        row = dict(dict(json.load(answer, object_pairs_hook=list))["rows"][0])
    assert row["grad_norms"] == [("w.b", 2.0), ("w.a", 7.0)]
    series = get(server, "/v1/runs/twice/ranks/0/series?kind=param_grad&name=w.b")[1]
    assert series["points"] == [[0, 2.0]]


KINDS = ["float64", "float32", "float16", "int64", "int32", "int16", "int8", "uint8", "uint16", "uint32", "uint64", "decimal128"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_gradient_norm_of_any_number_type_is_a_point_of_its_series(server, kind):
    """Until Dec 22, 2026 a series gave no point for a half float, a decimal or an integer of fewer than 32 bits or without a sign."""
    import pyarrow as pa

    of = pa.decimal128(25, 2) if kind == "decimal128" else getattr(pa, kind)()
    column = pa.array([decimal.Decimal(n) for n in (1, 2, 3)], of) if kind == "decimal128" else pa.array([1, 2, 3]).cast(of)
    put(server.endpoint, kind, 0, range(3),
        change=lambda batch: batch.set_column(batch.schema.get_field_index("grad_norm"), "grad_norm", column))
    rows = until(lambda: get(server, f"/v1/runs/{kind}/ranks/0/rows?columns=grad_norm")[1]["rows"])
    series = get(server, f"/v1/runs/{kind}/ranks/0/series?kind=grad_norm")[1]
    assert (series["of"], series["points"]) == (3, [[0, 1.0], [1, 2.0], [2, 3.0]]), \
        f"the rows read {[row['grad_norm'] for row in rows]}, the series has {series['of']} points"


@pytest.mark.parametrize("layout", ["list_", "large_list", "fixed_size_list", "list_view", "large_list_view"])
def test_a_list_of_any_layout_is_read_by_its_series_and_its_router(server, layout):
    """Until Dec 22, 2026 a learning rate or a router's counts sent as a list view or as lists of one fixed length were in the rows
    and gave no point and no column."""
    import pyarrow as pa

    def lists(of, length):
        return pa.list_(of, length) if layout == "fixed_size_list" else getattr(pa, layout)(of)

    lr = pa.array([[0.5], None, [0.25]], lists(pa.float64(), 1))
    counts = pa.array([[("m", [1, 3])], [("m", None)], [("m", [2, 2])]], pa.map_(pa.string(), lists(pa.int64(), 2)))

    def change(batch):
        for name, column in (("lr", lr), ("moe_counts", counts)):
            batch = batch.set_column(batch.schema.get_field_index(name), name, column)
        return batch

    rank = f"/v1/runs/{layout}/ranks/0"
    put(server.endpoint, layout, 0, range(3), change=change)
    rows = until(lambda: get(server, f"{rank}/rows?columns=lr,moe_counts")[1]["rows"])
    assert [(row["lr"], row["moe_counts"]) for row in rows] == [([0.5], {"m": [1, 3]}), (None, {"m": None}), ([0.25], {"m": [2, 2]})]
    points, router = get(server, f"{rank}/series?kind=lr")[1]["points"], get(server, f"{rank}/router?name=m")[1]
    assert (points, router["left_out"], [column and column["tokens"] for column in router["columns"]]) == \
        ([[0, 0.5], [2, 0.25]], 1, [[1, 3], None, [2, 2]])


def test_a_routers_counts_of_another_integer_type_are_drawn(server):
    """Until Dec 22, 2026 a step whose counts were 32-bit integers without a sign was left out of the router's answer."""
    import pyarrow as pa

    counts = pa.array([[("m", [1, 3])], [("m", [2, 2])]], pa.map_(pa.string(), pa.list_(pa.uint32())))
    put(server.endpoint, "router", 0, range(2),
        change=lambda batch: batch.set_column(batch.schema.get_field_index("moe_counts"), "moe_counts", counts))
    assert until(lambda: len(get(server, "/v1/runs/router/ranks/0/rows?columns=moe_counts")[1]["rows"]) == 2)
    router = get(server, "/v1/runs/router/ranks/0/router?name=m")[1]
    assert (router["left_out"], [column["tokens"] for column in router["columns"]]) == (0, [[1, 3], [2, 2]]), router
