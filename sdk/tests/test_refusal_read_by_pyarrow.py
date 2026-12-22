"""A refusal reaches a Flight client as INVALID_ARGUMENT with its sentence, whatever the size of the batch refused. The status and its
sentence are told in the call's trailing headers, of which gRPC's C core (pyarrow's client) takes 8 KiB: past that it reads
RESOURCE_EXHAUSTED, which a sender takes for "try again". Until Dec 22, 2026 a sentence held every line of a refused gzip member, and the
whole type of a key column of the wrong type."""
import json

import pytest

pytest.importorskip("pyarrow.flight")

import pyarrow as pa  # noqa: E402
import pyarrow.flight as fl  # noqa: E402

from _held_stream import Server, heartbeat, needs_server, rows  # noqa: E402
from conftest import ProofSource  # noqa: E402
from tensorquill import flight  # noqa: E402

pytestmark = needs_server


def refusal(endpoint, batch, meta):
    """What the client is told of `batch`, sent on a stream of its own."""
    client = fl.FlightClient(endpoint)
    try:
        writer, reader = client.do_put(fl.FlightDescriptor.for_path("runs", "r", "rank=0"), batch.schema, fl.FlightCallOptions(timeout=30))
        with pytest.raises((pa.ArrowException, fl.FlightError)) as refused:
            writer.write_with_metadata(batch, pa.py_buffer(json.dumps(meta).encode()))
            writer.done_writing()
            while reader.read() is not None:
                pass
            writer.close()
        return str(refused.value)
    finally:
        client.close()


def sent(count, end):
    """`count` rows as the lines of one gzip member `[0, end)`, and the metadata of their batch."""
    batch, proof = ProofSource("r").prove(rows("r", 0, range(count), 1), end)
    return batch, {"schema_version": flight.SCHEMA_VERSION, "run_id": "r", "rank": 0, "min_step": 0, "max_step": count - 1,
                   "end_byte_offset": end, "sender_attempt": 1, **proof}


def replaced(batch, name, column):
    return batch.set_column(batch.schema.get_field_index(name), name, column)


@pytest.mark.parametrize("lines", [100, 5000])
def test_a_member_with_a_line_missing_is_refused_as_invalid_whatever_its_length(tmp_path, lines):
    batch, meta = sent(lines - 1, 1000)
    batch = replaced(batch, "source_lines", pa.array([lines] * (lines - 1), pa.int32()))
    with Server(tmp_path) as server:
        told = refusal(server.endpoint, batch, meta)
    assert "invalid argument" in told and "do not tile" in told, f"{lines} lines, one missing: told {told[:200]!r}"
    assert f"line {lines - 1} is missing" in told


@pytest.mark.parametrize("fields", [2, 300])
def test_a_key_column_of_a_wide_type_is_refused_as_invalid_naming_it(tmp_path, fields):
    batch, meta = sent(20, 1000)
    names = [f"f{n:04}_" + "n" * 54 for n in range(fields)]
    batch = replaced(batch, "step", pa.StructArray.from_arrays([pa.array([0] * 20, pa.int8())] * fields, names=names))
    with Server(tmp_path) as server:
        told = refusal(server.endpoint, batch, meta)
    assert "invalid argument" in told and "column `step` is Struct(" in told, f"a struct of {fields} fields: told {told[:200]!r}"


def test_metadata_and_a_heartbeat_that_hold_a_long_text_for_a_number_are_refused_as_invalid(tmp_path):
    batch, meta = sent(3, 1000)
    with Server(tmp_path) as server:
        told = refusal(server.endpoint, batch, {**meta, "rank": "x" * 20_000})
        with pytest.raises((pa.ArrowException, fl.FlightError)) as beat:
            heartbeat(server.endpoint, "r", rank="x" * 20_000)
    assert "invalid argument" in told and "bad app_metadata" in told, told[:200]
    assert "invalid argument" in str(beat.value) and "bad heartbeat" in str(beat.value), str(beat.value)[:200]
