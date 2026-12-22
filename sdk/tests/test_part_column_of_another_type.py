"""A stored part with a column of another type than the SDK writes, which only a sender other than the SDK's can send: `layers` as
text, a struct, a number or a map of numbers, `moe_stats` as text, or a column of its own whose time zone is not known here. The
readers refuse the part in one sentence that names it and the column, as they refuse a record whose identity is not valid; until
Dec 22, 2026 the command line ended in a traceback ("not enough values to unpack") that named neither."""
import pytest

from _store_server import Server, cli, needs_server, put, stored, until
from tensorquill import evidence
from tensorquill.identity import MalformedRecordError

pa = pytest.importorskip("pyarrow")

COLUMNS = {
    "layers as text": ("layers", lambda count: pa.array(["x"] * count)),
    "layers as a struct": ("layers", lambda count: pa.array([{"a": 1}] * count)),
    "layers as a number": ("layers", lambda count: pa.array([7] * count)),
    "layers as a map of numbers": ("layers", lambda count: pa.array([[("a", 1)]] * count, pa.map_(pa.string(), pa.int64()))),
    "moe_stats as text": ("moe_stats", lambda count: pa.array(["x"] * count)),
    "scalars as text": ("scalars", lambda count: pa.array(["x"] * count)),
    "probe_maps as text": ("probe_maps", lambda count: pa.array(["x"] * count)),
    "a time zone not known": ("when", lambda count: pa.array([0] * count, pa.timestamp("us", tz="Mars/Olympus"))),
}


def retyped(batch, name, make):
    at = batch.schema.get_field_index(name)
    return batch.set_column(at, name, make(batch.num_rows)) if at >= 0 else batch.append_column(name, make(batch.num_rows))


@pytest.mark.parametrize("case", COLUMNS)
def test_a_part_with_a_column_of_another_type_is_refused_by_its_name_and_the_column(tmp_path, case):
    import pyarrow.parquet as pq

    from tensorquill import flight

    name, make = COLUMNS[case]
    rows = [flight.record_to_row({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "grad_norm": 1.0,
                                  "probe": {"module": "m"}}) for step in range(3)]
    part = tmp_path / "part-00000000-00000002.parquet"
    pq.write_table(retyped(pa.Table.from_pylist(rows, schema=flight.flight_schema()), name, make), part)
    with pytest.raises(MalformedRecordError) as refused:
        evidence._read_part(part)
    said = str(refused.value)
    assert said.startswith(f"{name} is ") and str(part) in said, said


@needs_server
@pytest.mark.parametrize("case", ["layers as text", "layers as a struct"])
def test_the_command_line_names_the_part_and_the_column(tmp_path, case):
    name, make = COLUMNS[case]
    store = tmp_path / "store"
    with Server(store, tmp_path / "state") as server:
        put(server.endpoint, "r", 0, [1, 2, 3])
        put(server.endpoint, "r", 0, [4, 5], change=lambda batch: retyped(batch, name, make))
        assert until(lambda: len(stored(store, "r")) == 5), stored(store, "r")
    code, _, said = cli(store, "r", tmp_path / "out.json")
    assert "Traceback" not in said, f"the command line ends with exit {code}: {said.strip().splitlines()[-1]}"
    assert code == 2 and f"error: {name} is " in said and "part-00000004-00000005.parquet" in said, said
