"""Capture validation and source-bound transport through guarded measurement calls."""

import gzip
import json
import os

import pytest

from tensorquill import mcp_reader
from tensorquill.mcp_source import Source, ToolError
from test_mcp_access_dispatch import ask
from test_mcp_measurements import DESCRIPTOR, GEN, SAMPLE, TOKEN, catalog, point
from test_mcp_reader import helper


def write(path, rows, tail=b""):
    data = b"".join(json.dumps(row).encode() + b"\n" for row in rows) + tail
    path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
    return path


def serve(monkeypatch, *pages):
    started = helper(monkeypatch, "echo")
    sent = []
    pending = iter(pages)

    def request(reader, op, selectors):
        sent.append((op, selectors))
        if op in ("capture_begin", "capture_rows", "capture_end"):
            return {}
        return next(pending)

    monkeypatch.setattr(mcp_reader.Reader, "request", request)
    return started, sent


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_the_reader_accepts_only_validated_observations_in_capture_order(tmp_path, monkeypatch, suffix):
    rows = [
        {"step": 10, "scalars": {"loss": 2, "wide": 2**60 + 1}, "seq": 999, "unrelated": "/private/test"},
        {"step": 10, "scalars": {"loss": 2.5, "nonfinite": float("-inf")}},
        {"step": 10, "schema_version": 2, "record": "scalars", "seq": 0, "scalars": {"loss": 1.5}},
    ]
    path = write(tmp_path / ("raw" + suffix), rows, b"bad line\n")
    before = path.read_bytes()
    source = Source(path)
    desc = DESCRIPTOR | {"attempt": "0"}
    started, sent = serve(monkeypatch, catalog(desc), point(SAMPLE | {"attempt": "0"}, descriptor=desc))
    with mcp_reader.session(source):
        listed = ask(source, "list_measurements", {})
        (argv, _), = started
        assert argv[1:] == ["mcp-reader", "--capture"] and str(path) not in str(argv)
        assert [op for op, _ in sent] == ["capture_begin", "capture_rows", "capture_end", "list_measurements"]
        assert sent[0][1] == {"run_id": ""} and sent[2][1] == {"count": 3, "incomplete_history": True}
        batch = sent[1][1]["rows"]
        assert batch[0] == {"step": 10, "run_id": "", "rank": 0, "attempt": 0,
                            "scalars": {"loss": 2, "wide": 2**60 + 1}}
        assert batch[1]["scalars"] == {"loss": 2.5, "nonfinite": "-inf"}
        assert batch[2] == rows[2] | {"run_id": "", "rank": 0, "attempt": 0}
        read = ask(source, "get_measurement", {"id": desc["id"], "generation": listed["generation"],
                                               "rank": 0, "mode": "point", "step": 10})
        assert len(sent) == 5
        for answer in (listed, read):
            assert answer["provenance"]["reader"] == "capture"
            assert answer["provenance"]["lines_left_out"] == 1
            assert answer["coverage"]["status"] == "partial"
            assert "lines_left_out" in answer["coverage"]["reasons"]
            assert answer["coverage"]["omissions"] == [{"reason": "lines_left_out", "count": 1}]
            assert str(tmp_path) not in json.dumps(answer)
    assert path.read_bytes() == before


@pytest.mark.parametrize("explicit", [False, True])
def test_evidence_selects_only_its_own_rank_and_rechecks_the_run_before_replay(tmp_path, monkeypatch, explicit):
    path = tmp_path / "run.evidence.compact.json"
    path.write_text(json.dumps({"run_id": "r", "rank": 0, "incidents": []}))
    records = write(tmp_path / ("other.jsonl.gz" if explicit else "run.jsonl"),
                    [{"run_id": "r", "step": 1, "rank": i, "grad_norm": i} for i in [1, 0]])
    source = Source(path, records=records if explicit else None)
    _, sent = serve(monkeypatch, catalog(DESCRIPTOR, next_page_token=TOKEN), catalog(DESCRIPTOR))
    with mcp_reader.session(source):
        first = ask(source, "list_measurements", {})
        assert sent[1][1]["rows"] == [{"step": 1, "rank": 0, "run_id": "r", "attempt": 0, "grad_norm": 0}]
        assert ask(source, "list_measurements", {"rank": 1}, error=True).startswith("invalid_selection:")
        resume = first["pagination"]["next_call"]
        answer = ask(source, "list_measurements", resume["arguments"])
        assert answer["items"][0]["id"] == DESCRIPTOR["id"]
        before = len(sent)
        path.write_text(json.dumps({"run_id": "s", "rank": 0, "incidents": []}))
        assert ask(source, "list_measurements", resume["arguments"], error=True).startswith("stale_continuation:")
        assert ask(source, "list_measurements", {}, error=True).startswith("unavailable:")
        assert len(sent) == before


@pytest.mark.parametrize("bad", [{"run_id": "another", "rank": 1, "step": 10},
                                 {"run_id": "r", "step": -1},
                                 {"run_id": "r", "schema_version": 2, "record": "scalars", "step": 10}])
def test_invalid_or_cross_run_capture_is_refused_before_upload(tmp_path, monkeypatch, bad):
    path = write(tmp_path / "raw.jsonl", [{"run_id": "r", "step": 10}, bad])
    source = Source(path)
    _, sent = serve(monkeypatch)
    with mcp_reader.session(source):
        assert ask(source, "list_measurements", {}, error=True).startswith("unavailable:")
        assert not sent


def test_same_size_capture_replacement_invalidates_unread_and_cached_cursors(tmp_path, monkeypatch):
    path = write(tmp_path / "raw.jsonl", [{"run_id": "r", "step": 5}])
    source = Source(path)
    _, sent = serve(monkeypatch, catalog(next_page_token=TOKEN), catalog(next_page_token="3" * 72),
                    catalog(generation="4" * 32))
    with mcp_reader.session(source):
        first = ask(source, "list_measurements", {})
        cached = first["pagination"]["next_call"]["arguments"]
        unread = ask(source, "list_measurements", cached)["pagination"]["next_call"]["arguments"]
        before = path.stat()
        write(path, [{"run_id": "r", "step": 6}])
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        for arguments in (cached, unread):
            assert ask(source, "list_measurements", arguments, error=True).startswith("stale_continuation:")
        assert len(sent) == 5
        assert ask(source, "list_measurements", {})["generation"] != first["generation"]
        assert sent[6][1]["rows"][0]["step"] == 6


def test_private_labels_stay_distinct_without_crossing_the_control_pipe(tmp_path, monkeypatch):
    hidden = ["/private/a", "/private/b"]
    path = write(tmp_path / "raw.jsonl", [{"step": 1, "scalars": dict(zip(hidden, [4, 5])),
                                          "checkpoint": {"path": "/private/ckpt", "token": "hidden-value"}}])
    source = Source(path)
    _, sent = serve(monkeypatch, catalog())
    with mcp_reader.session(source):
        ask(source, "list_measurements", {})
        row, = sent[1][1]["rows"]
        assert "/private/" not in json.dumps(row) and "hidden-value" not in json.dumps(row)
        assert sorted(row["scalars"].values()) == [4, 5]


def test_interrupted_upload_cannot_be_used_as_a_snapshot(tmp_path, monkeypatch):
    source = Source(write(tmp_path / "raw.jsonl", [{"step": i} for i in range(1025)]))
    helper(monkeypatch, "echo")
    calls = []

    def request(reader, op, selectors):
        calls.append(op)
        if len(calls) == 3:
            raise ToolError("unavailable: interrupted")
        if op == "list_measurements":
            return catalog()
        return {}

    monkeypatch.setattr(mcp_reader.Reader, "request", request)
    with mcp_reader.session(source):
        assert ask(source, "list_measurements", {}, error=True).startswith("unavailable:")
        assert calls == ["capture_begin", "capture_rows", "capture_rows"]
        assert ask(source, "list_measurements", {})["generation"].endswith("." + GEN)
        assert calls[3:] == ["capture_begin", "capture_rows", "capture_rows", "capture_end", "list_measurements"]


def test_a_missing_association_does_not_disable_the_other_offline_tools(tmp_path, monkeypatch):
    report = tmp_path / "run.evidence.json"
    report.write_text(json.dumps({"run_id": "r", "rank": 0, "incidents": []}))
    source = Source(report, records=tmp_path / "not-written.jsonl")
    started, _ = serve(monkeypatch)
    with mcp_reader.session(source):
        assert ask(source, "list_measurements", {}, error=True).startswith("unavailable:")
        assert ask(source, "get_guide", {"topic": "core"})
    assert not started


def test_a_rewrite_while_discovery_runs_cannot_publish_a_stale_page(tmp_path, monkeypatch):
    from tensorquill import mcp_measurements

    path = write(tmp_path / "raw.jsonl", [{"step": 9}])
    source = Source(path)
    _, sent = serve(monkeypatch, catalog(), catalog(generation="e" * 32))

    def change(value):
        write(path, [{"step": 10}])
        return value

    with mcp_reader.session(source):
        with pytest.raises(ToolError, match="^stale_selection:"):
            mcp_measurements.list_measurements(source, {}, lambda _: True, change)
        assert ask(source, "list_measurements", {})["generation"].endswith("." + "e" * 32)
        assert [payload["rows"][0]["step"] for op, payload in sent if op == "capture_rows"] == [9, 10]


@pytest.mark.parametrize("failure", ["closed", "unavailable", "bad_count", "bad_sample"])
def test_an_unusable_helper_does_not_change_a_fresh_series_answer(tmp_path, monkeypatch, failure):
    path = write(tmp_path / "raw.jsonl", [{"step": 10, "attempt": 9, "scalars": {"loss": 2.0}}])
    args = {"name": "loss", "start": 10, "end": 10}
    before = ask(Source(path), "get_series", args)
    source = Source(path)
    helper(monkeypatch, "echo")
    desc = DESCRIPTOR | dict(family="scalar", kind="scalar", name="loss", first={"step": "10"},
                             last={"step": "10"}, count="invalid" if failure == "bad_count" else 1)
    seen = []

    def request(op, selectors):
        seen.append(op)
        if op == "list_measurements":
            if failure == "unavailable":
                raise ToolError("unavailable: interrupted")
            return catalog(desc)
        if op == "get_measurement":
            return point(None, mode="rows", descriptor=desc)
        return {}

    with mcp_reader.session(source):
        if failure == "closed":
            source.reader.close()
        else:
            monkeypatch.setattr(source.reader, "request", request)
        assert ask(source, "get_series", args) == before
        if failure != "closed":
            assert seen[-1] == ("get_measurement" if failure == "bad_sample" else "list_measurements")


@pytest.mark.parametrize("kind", ["plain", "gzip", "members"])
def test_measurements_bound_decoded_bytes_including_ignored_fields_without_caching(tmp_path, monkeypatch, kind):
    from tensorquill import mcp_capture

    row = b'{"step":10,"scalars":{"loss":2.0},"ignored":"' + b"x" * 1024 + b'"}\n'
    path = tmp_path / ("raw.jsonl" if kind == "plain" else "raw.jsonl.gz")

    def save(extra):
        text = row + row[:-1] + extra + b"\n"
        if kind == "gzip":
            text = gzip.compress(text)
        elif kind == "members":
            text = gzip.compress(row) + gzip.compress(text[len(row):])
        path.write_bytes(text)

    monkeypatch.setattr(mcp_capture, "CAPTURE_BYTES", len(row) * 2)
    save(b" ")
    source = Source(path)
    _, sent = serve(monkeypatch, catalog())
    with mcp_reader.session(source):
        assert ask(source, "list_measurements", {}, error=True).startswith("reply_too_large:")
        assert not sent and ("capture", path) not in source._kept
        assert ask(source, "get_series", {"name": "loss"})["values"]["value"] == [2.0, 2.0]
        assert not sent
        save(b"")
        assert ask(source, "list_measurements", {})["coverage"]["status"] == "complete"
        assert sent[2] == ("capture_end", {"count": 2})


def test_private_scalar_values_survive_but_secret_metadata_and_strings_do_not(tmp_path, monkeypatch):
    scalars = {"accessKey": 2.5, "api_key": 2.0, "token": "private-value", "password": "-inf", "loss": 1.0}
    activity = dict(version=1, source="nvml", scope="shared", clock="unix_seconds", sample_id=3)
    source = Source(write(tmp_path / "raw.jsonl", [{"step": 10, "scalars": scalars,
                                                    "system": {"nvml": {"activity": activity}},
                                                    "checkpoint": {"api_key": 98765, "sample_id": 1234567}}]))
    _, sent = serve(monkeypatch, catalog())
    with mcp_reader.session(source):
        ask(source, "list_measurements", {})
        row, = sent[1][1]["rows"]
        assert not any(s in json.dumps(row) for s in ("accessKey", "api_key", "private-value", "98765", "1234567"))
        assert set(row["scalars"].values()) == {1.0, 2.0, 2.5, "-inf", None}
        assert row["system"]["nvml"]["activity"]["sample_id"] == 3
        from tensorquill.mcp_observations import observations
        for change in ({"version": True}, {"source": "other"}, {"sample_id": True}):
            invalid = {"system": {"nvml": {"activity": activity | change}}}
            assert "sample_id" not in observations(invalid, capture=True)["system"]["nvml"]["activity"]


def test_bounded_gzip_recovery_counts_a_torn_member_and_uses_the_following_record(tmp_path, monkeypatch):
    from tensorquill import mcp_capture, sink

    path = tmp_path / "r.jsonl.gz"
    first = b'{"step":1}\r\n{"step":2}\r{"step":3}\n'
    last = b'{"step":4}'
    torn = sink.gzip_member(b'{"step":51}\n')[:-3]
    path.write_bytes(sink.gzip_member(first) + torn + sink.gzip_member(last))
    size = len(first + sink.CUT_LINE + last + b"\n")
    monkeypatch.setattr(mcp_capture, "CAPTURE_BYTES", size)
    source = Source(path)
    _, sent = serve(monkeypatch, catalog())
    with mcp_reader.session(source):
        result = ask(source, "list_measurements", {})
        assert result["coverage"]["omissions"] == [{"reason": "lines_left_out", "count": 1}]
        assert [row["step"] for row in sent[1][1]["rows"]] == [1, 2, 3, 4]
        assert ("capture", path) not in source._kept


def test_bytes_changed_during_a_second_pass_cannot_publish_a_snapshot(tmp_path, monkeypatch):
    from tensorquill import mcp_capture

    path = write(tmp_path / "r.jsonl", [{"step": 1}])
    source = Source(path)
    _, sent = serve(monkeypatch, catalog())
    read = mcp_capture._pieces
    passes = []

    def observe(path):
        passes.append(path)
        if len(passes) == 2:
            yield b'{"step": 2}\n'
        else:
            yield from read(path)

    monkeypatch.setattr(mcp_capture, "_pieces", observe)
    with mcp_reader.session(source):
        assert ask(source, "list_measurements", {}, error=True).startswith("stale_selection:")
        assert [op for op, _ in sent] == ["capture_begin", "capture_rows"]
        assert not source.reader.capture.current()
        assert ask(source, "list_measurements", {})["generation"].endswith("." + GEN)
        assert sent[3][1]["rows"][0]["step"] == 1


def test_hidden_entities_keep_distinct_references_across_batches_and_hide_metadata():
    from tensorquill.mcp_capture import _batches

    entity = "workerToken"
    row = {
        "step": 10, "grad_norms": {entity: 2.5, "api_key": 4.0, "mask_token_ids": 1.0},
        "moe": {entity: [3, 1]}, "moe_top_k": {entity: 2},
        "layers": {entity: {"mean": "nan", "api_key": "secret-value"}},
        "probe": {"head": {"module": entity, "norm": 2.0}, "attention_not_read": {entity: "secret-value"}},
        "grads_not_read": {entity: "secret-value"}, "checkpoint": {"api_key": 123456, "grad_norms": {"api_key": 123457}},
    }
    batches = _batches([row, *({"step": n} for n in range(1023)), row], "r")
    first, second = batches
    sent = first[0]
    assert sent == second[0]
    assert not any(word in json.dumps(sent) for word in (entity, "api_key", "secret-value"))
    assert 123456 not in sent["checkpoint"].values()
    assert 123457 not in sent["checkpoint"]["grad_norms"].values()
    hidden = sent["probe"]["head"]["module"]
    assert sent["grad_norms"][hidden] == 2.5
    assert sorted(sent["grad_norms"].values()) == [1.0, 2.5, 4.0]
    assert sent["grad_norms"]["mask_token_ids"] == 1.0
    assert sent["layers"][hidden]["mean"] == "nan"
    assert sent["moe"][hidden] == [3, 1] and sent["moe_top_k"][hidden] == 2
    assert hidden in sent["grads_not_read"] and hidden in sent["probe"]["attention_not_read"]
