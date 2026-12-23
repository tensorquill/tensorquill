"""What the text of the store's readers says of the lines and rows that the server received and did not store, which its
status counts in each rank's entry: `--rank all` and one rank's `--watch`. The stores are written by hand in the shape the
server writes, with empty parts."""

import sys

import pytest

from tensorquill import evidence as ev

from test_lane_ad1_readers import _part, _report, _run, _status, _write_report, _write_status

# Each count as the server writes it, and how the text begins for it: of the two ranks, and of rank 0 alone.
COUNTS = {
    "lines_skipped": ({"lines_skipped": 50}, "Not stored: 100 lines of ranks 0-1.", "Not stored: 50 lines."),
    "lines_left_out": ({"lines_left_out": 600}, "Not stored: 1,200 lines of ranks 0-1.", "Not stored: 600 lines."),
    "rows_not_newer": ({"rows_not_newer": 25}, "Not stored: 50 rows of ranks 0-1.", "Not stored: 25 rows."),
    "dropped_rows": ({"dropped_rows": 1, "dropped_row_keys": {"step": 1}}, "Not stored: at most 2 rows of ranks 0-1 (step 2).",
                     "Not stored: at most 1 row (step 1)."),
    "refused_batches": ({"refused_batches": 1, "refused_batch_keys": {"step": 1}}, "Not stored: 2 batches of ranks 0-1 (step 2).",
                        "Not stored: 1 batch (step 1)."),
    "scalars_not_newer": ({"scalars_not_newer": 6}, "Not stored: 12 scalar-only records of ranks 0-1.", "Not stored: 6 scalar-only records."),
}


def _store(tmp_path, entry):
    run = _run(tmp_path)
    for rank in (0, 1):
        _part(run, rank, 1, 0, 9)
        _write_report(run, _report(rank, 1, 9))
    _write_status(run, _status([{"rank": rank, "attempt": 1, "last_step": 9, **entry} for rank in (0, 1)]))
    return run


def _not_stored(text):
    return [line for line in text.splitlines() if line.startswith("Not stored")]


def _check_not_stored(text, name, wanted):
    lines = _not_stored(text)
    assert len(lines) == 1, text
    line = lines[0]
    assert line.startswith(wanted) and len(line) > len(wanted) + 40, text
    if name == "lines_skipped":
        assert "not JSON objects" in line
    elif name == "lines_left_out":
        assert "rank, attempt or step cannot be stored" in line


@pytest.mark.parametrize("name", COUNTS)
def test_the_text_of_every_rank_says_each_count_with_its_ranks_and_why(tmp_path, capsys, monkeypatch, name):
    entry, wanted, _ = COUNTS[name]
    run = _store(tmp_path, entry)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(run), "--rank", "all", "-o", str(tmp_path / "all.json")])
    ev.main()
    said = capsys.readouterr().out
    _check_not_stored(said, name, wanted)
    assert "Run state: healthy" in said, "a count changes no verdict"


@pytest.mark.parametrize("name", COUNTS)
def test_the_text_of_one_rank_s_report_says_its_own_counts(tmp_path, name):
    entry, _, wanted = COUNTS[name]
    seen = []
    ev.watch(_store(tmp_path, entry) / "rank=0", tmp_path / "one.json", interval=0.0, polls=1,
             on_update=lambda evidence, _path: seen.append(ev.incident_summary(evidence)))
    _check_not_stored(seen[0], name, wanted)


def test_nothing_is_said_of_a_run_whose_every_row_was_stored(tmp_path, capsys, monkeypatch):
    run = _store(tmp_path, {"lines_skipped": 0, "lines_left_out": None, "rows_not_newer": True})
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(run), "--rank", "all", "-o", str(tmp_path / "all.json")])
    ev.main()
    assert _not_stored(capsys.readouterr().out) == []
