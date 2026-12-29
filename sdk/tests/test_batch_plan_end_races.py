"""A run that writes its last records and closes, or is started again, between a reader's two reads: how the run ended, and
its records. The end is read first, so what is read meanwhile is still open, and the next read settles it."""
import json
import sys

import pytest

import tensorquill as tq
from tensorquill import compare, evidence, evidence_records, mcp_source
from tensorquill.compare import open_run
from tensorquill.evidence_watch import watch
from test_batch_plan_rank import CLEAN, closed, mark, note, rows, total, write

PLAN = {"microbatches": 1, "updates": 5}


def attempt(updates, **more):
    return rows(PLAN, *[[note(n=1)]] * updates, **more)


def after(monkeypatch, owner, name, act):
    """`act` runs once, just after the first call of `owner.name` has read what was there."""
    real, left = getattr(owner, name), [act]

    def read(*args, **kwargs):
        found = real(*args, **kwargs)
        if left:
            left.pop()()
        return found

    monkeypatch.setattr(owner, name, read)


def said(evidence):
    return total(evidence), evidence["run_state"]["state"]


def watched(path, polls=1, **options):
    seen = []
    watch(path, polls=polls, interval=0.01, output=path.with_name("w.json"),
          on_update=lambda evidence, _: seen.append(total(evidence)), **options)
    return seen


def command(*given):
    """What the command writes for `given`: its evidence."""
    out = given[0].with_name(given[0].name + "-out.json")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["tensorquill", *map(str, given), "-o", str(out)])
        evidence.main()
    return json.loads(out.read_text(encoding="utf-8"))


# --- a records file ----------------------------------------------------------------------------------

FILE_READERS = {
    "command": (evidence_records, "_load_counted", lambda path: said(command(path))),
    "file": (evidence_records, "_load_counted", lambda path: said(tq.build_evidence(path))),
    "compare": (compare, "_read_local", lambda path: said(open_run(path)["evidence"])),
    "mcp": (mcp_source, "_load_counted", lambda path: said(mcp_source.Source(path).capture_evidence(path, 0))),
    "mcp-open": (mcp_source, "_load_counted", lambda path: said(mcp_source.Source(path).open(None)["evidence"])),
}


@pytest.mark.parametrize("reader", FILE_READERS)
def test_a_file_that_closes_after_its_records_were_read_is_still_open(tmp_path, monkeypatch, reader):
    owner, name, read = FILE_READERS[reader]
    records, path = attempt(5), tmp_path / "r.rank0.jsonl"
    write(path, records[:3])
    before = read(path)
    assert before[0] == "pending"
    after(monkeypatch, owner, name, lambda: write(path, records, closed(records)))
    assert read(path) == before
    assert read(path) == ("matched", before[1])


@pytest.mark.parametrize("reader", FILE_READERS)
def test_a_file_a_new_attempt_goes_on_with_is_not_ended_by_the_attempt_before(tmp_path, monkeypatch, reader):
    """The end read is the earlier attempt's, and the records read after it are already the next one's."""
    owner, name, read = FILE_READERS[reader]
    earlier, path = attempt(2), tmp_path / "r.rank0.jsonl"
    write(path, earlier, closed(earlier))
    real = getattr(owner, name)

    def resumed(*args, **kwargs):
        path.with_name(path.name.replace(".jsonl", ".end.json")).unlink(missing_ok=True)
        write(path, [*earlier, *attempt(1, attempt=8, completed=2)])
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, resumed)
    assert read(path)[0] == "pending"


@pytest.mark.parametrize("closing", [0, 1])
@pytest.mark.parametrize("reader", ["compare", "command"])
def test_a_rank_of_several_files_that_closes_after_its_records_were_read_is_still_open(tmp_path, monkeypatch, closing,
                                                                                       reader):
    paths = [tmp_path / f"r.rank{rank}.jsonl" for rank in (0, 1)]
    whole = [attempt(5, rank=rank, attempt=7 + rank, world=2) for rank in (0, 1)]
    for rank, path in enumerate(paths):
        write(path, whole[rank][:3] if rank == closing else whole[rank],
              None if rank == closing else closed(whole[rank]))
    real = compare._read_local

    def read(path, **how):
        found = real(path, **how)
        if path == paths[closing]:
            write(path, whole[closing], closed(whole[closing]))
        return found

    def seen():
        found = open_run("r", tmp_path)["evidence"] if reader == "compare" else command(tmp_path, "--rank", "all")
        return found["kind_checks"]["batch_plan_mismatch"]["categories"]["total_updates"]

    monkeypatch.setattr(compare, "_read_local", read)
    assert seen() == "pending"
    monkeypatch.setattr(compare, "_read_local", real)
    assert seen() == "matched"


def test_a_file_whose_last_record_is_lost_does_not_stay_open(tmp_path):
    """The marker matches the file and names a step that no whole line holds: no later read brings it."""
    records, path = attempt(5), tmp_path / "r.rank0.jsonl"
    write(path, records)
    text = path.read_text(encoding="utf-8")
    path.write_text(text[:-2] + "x\n", encoding="utf-8")
    mark(path, closed(records))
    assert {read(path) for _, _, read in FILE_READERS.values()} == {("unavailable", "degraded")}
    assert watched(path) == ["unavailable"]


# --- a store -----------------------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    """A store of one rank: `put` writes a part of the records, `status` what the server says of the rank."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from tensorquill.flight import _row, flight_schema

    class Store:
        run, records = tmp_path / "r", attempt(5)

        def put(self, first, last, records=None):
            chosen = [r for r in records or self.records if first <= r["step"] <= last]
            folder = self.run / "rank=0" / f"attempt={chosen[0]['attempt']}"
            folder.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist([_row(r) for r in chosen], schema=flight_schema()),
                           folder / f"part-{first:08d}-{last:08d}.parquet")

        def status(self, last_step, attempt=7, **more):
            self.run.mkdir(exist_ok=True)
            (self.run / "watchdog.json").write_text(json.dumps({
                "schema_version": 1, "source": "tensorquill-server", "run_id": "r", "server_running": True, "world_size": 1,
                "summary": "finished" if more else "active", "missing_ranks": [], "incidents": [], "ranks": [
                    {"rank": 0, "state": "finished" if more else "active", "attempt": attempt, "last_step": last_step,
                     "stream": "open", **more}]}), encoding="utf-8")

        def close(self):
            self.put(3, 4)
            self.status(4, ended=CLEAN)

    made = Store()
    made.put(0, 2)
    made.status(2)
    return made


STORE_READERS = {
    "folder": tq.build_evidence,
    "command": command,
    "compare": lambda run: open_run(run)["evidence"],
}


@pytest.mark.parametrize("reader", STORE_READERS)
def test_a_store_whose_run_ends_after_its_records_were_read_is_still_open(store, monkeypatch, reader):
    read = STORE_READERS[reader]
    before = said(read(store.run))
    assert before[0] == "pending"
    after(monkeypatch, evidence_records, "_ordered_records", store.close)
    assert said(read(store.run)) == before
    assert said(read(store.run))[0] == "matched"


@pytest.mark.parametrize("rank", ["the run", "one rank"])
def test_a_watcher_of_a_store_whose_run_ends_after_its_records_were_read_waits_for_them(store, monkeypatch, rank):
    after(monkeypatch, evidence_records._Tail, "poll", store.close)
    source = store.run if rank == "the run" else store.run / "rank=0"
    assert watched(source, polls=4, watchdog=store.run / "watchdog.json") == ["pending", "matched"]


def test_a_store_whose_last_part_is_lost_does_not_stay_open(store):
    store.status(4, ended=CLEAN)
    assert total(tq.build_evidence(store.run)) == "unavailable"
    assert watched(store.run, watchdog=store.run / "watchdog.json") == ["unavailable"]


def test_a_status_is_as_old_as_it_was_when_it_was_read(store, monkeypatch):
    """The status is read before the records: a long read of them does not make a live server look stopped."""
    from tensorquill import evidence_status

    now = [1_800_000_000.0]
    monkeypatch.setattr(evidence_status.time, "time", lambda: now[0])
    status = json.loads((store.run / "watchdog.json").read_text(encoding="utf-8"))
    (store.run / "watchdog.json").write_text(json.dumps({**status, "refresh_seconds": 5.0,
                                                         "written_at_ms": int(now[0] * 1000)}), encoding="utf-8")
    quick = said(tq.build_evidence(store.run))
    first = now[0]
    after(monkeypatch, evidence_records, "_ordered_records", lambda: now.__setitem__(0, now[0] + 600))
    assert said(tq.build_evidence(store.run)) == quick
    assert now[0] == first + 600


@pytest.mark.parametrize("first", [True, False])
def test_the_command_uses_the_observed_status_even_if_it_was_unreadable(store, monkeypatch, first):
    path = store.run / "watchdog.json"
    status = json.loads(path.read_bytes())
    status["ranks"][0].update(lines_skipped=3, capture_stopped={"reason": "sink_error", "step": 2})
    if first:
        path.write_text(json.dumps(status))
    else:
        path.write_text("{")
    after(monkeypatch, evidence_records, "_ordered_records", lambda: path.write_text("{" if first else json.dumps(status)))
    for available in (first, not first):
        evidence = command(store.run, "--rank", "0")
        assert bool(evidence.get("watchdog", {}).get("lines_skipped")) is available
        assert any(r["code"] == "capture_stopped" for r in evidence["run_state"]["reasons"]) is available
