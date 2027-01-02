"""A physical records file may hold rows of a different run than the one selected."""

import json
import os
import sys

import pytest

from tensorquill import compare, evidence, list_runs, sink
from tensorquill.runs import RunLookupError
from test_selected_run_report import FIRST, SECOND, _cli, _row, _write, _written


def _point(run, rank=0):
    return {"schema_version": 2, "record": "scalars", "run_id": run, "rank": rank,
            "attempt": FIRST, "step": 20, "seq": 0, "ts": FIRST / 1000 + 20, "scalars": {"val": 4.0}}


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_requested_rank_cannot_come_from_another_run_in_a_supplement(tmp_path, suffix):
    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    _write(tmp_path / ("extra" + suffix), [_point("trial"), _row("other", 1, 99)])
    with pytest.raises(RunLookupError, match="run other"):
        compare.open_run("trial", tmp_path, rank=1)
    own = compare.open_run("trial", tmp_path, rank=0)
    assert (own["evidence"]["run_id"], own["last_step"]) == ("trial", 3)


@pytest.mark.parametrize("owner", ["trial", "other"])
def test_only_the_selected_runs_ranks_contribute_steps_in_a_shared_file(tmp_path, owner):
    folder = tmp_path / "runs-here"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    _write(folder / "extra.jsonl", [_point("trial"), _row(owner, 1, 99)])
    judged, missing = ([0, 1], []) if owner == "trial" else ([0], [1])
    opened = compare.open_run("trial", folder)
    assert opened["read_from"]["judged_ranks"] == judged
    assert opened["read_from"]["unknown_ranks"] == missing
    assert opened["last_step"] == (99 if owner == "trial" else 3)
    view = evidence.all_ranks_evidence(folder)
    assert (view["judged_ranks"], view["unknown_ranks"]) == (judged, missing)
    assert view["ranks_by_state"].get("other_run_id", []) == missing
    done = _cli(tmp_path, str(folder), "--run", "trial")
    assert done.returncode == 0, done.stderr
    report = _written(tmp_path)
    assert (report["scope"]["ranks_covered"], report["scope"]["ranks_missing"]) == (judged, missing)
    assert [(a["rank"], a["last_step"]) for a in report["attempts"]] == [(0, 3)] + (
        [(1, 99)] if owner == "trial" else [])


@pytest.mark.parametrize("reader", ["compare", "rank", "all", "report"])
def test_a_scalar_in_a_resumed_file_cannot_belong_to_another_run(tmp_path, reader):
    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    _write(tmp_path / "restart.jsonl", [_point("trial"), _point("other")])
    if reader == "report":
        done = _cli(tmp_path, str(tmp_path), "--run", "trial")
        assert done.returncode == 2 and "more than one run" in done.stderr
        return
    with pytest.raises(ValueError, match="more than one run"):
        if reader == "all":
            evidence.all_ranks_evidence(tmp_path)
        else:
            compare.open_run("trial", tmp_path, rank=0 if reader == "rank" else None)


def test_a_known_foreign_scalar_rank_is_not_an_absent_rank_of_a_singleton(tmp_path):
    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3), _point("other", 1)])
    with pytest.raises(RunLookupError):
        compare.open_run("trial", tmp_path, rank=1)
    assert compare.open_run(path, rank=0)["read_from"]["rank"] == 0


def test_a_rank_replaced_after_selection_is_not_reported_as_the_requested_run(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    replacement = _write(tmp_path / "other.jsonl", [_row("other", 0, 99)])
    read_end = sink.read_end_marker

    def replace_before_read(file):
        if file == path and replacement.exists():
            replacement.replace(path)
        return read_end(file)

    monkeypatch.setattr(sink, "read_end_marker", replace_before_read)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["tensorquill", "report", str(tmp_path), "--run", "trial", "--rank", "0"])
    with pytest.raises(SystemExit) as exited:
        evidence.main()
    assert exited.value.code == 2 and "run other" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.report.json"))


def test_a_second_change_does_not_attach_another_runs_scalars_to_the_judged_rows(tmp_path, monkeypatch):
    from tensorquill import evidence_all_ranks
    from test_selected_run_report import _report

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    replacement = _write(tmp_path / "other.jsonl", [_point("other")])
    read = evidence_all_ranks._records_read

    def changing(*args, **kwargs):
        result = read(*args, **kwargs)
        if path.stat().st_size == initial_size:
            _write(path, [_row("trial", 0, 5)])
        else:
            replacement.replace(path)
        return result

    initial_size = path.stat().st_size
    monkeypatch.setattr(evidence_all_ranks, "_records_read", changing)
    report = _report(tmp_path, "trial")
    assert report["snapshot"]["concurrent_modification_detected"]
    assert report["progress"]["stored_place"] == {"attempt": FIRST, "step": 5}
    assert report["checkpoints_and_evaluations"]["evaluations"] == []
    assert [span["last_step"] for span in report["attempts"]] == [5]


@pytest.mark.parametrize("ranks", [[0], [0, 1]])
def test_divergence_does_not_compare_a_replacement_runs_series(tmp_path, ranks):
    for run in ("trial", "reference"):
        for rank in ranks:
            _write(tmp_path / f"{run}.rank{rank}.jsonl", [_row(run, rank, s) for s in range(40)])
    opened = [compare.open_run(run, tmp_path) for run in ("trial", "reference")]
    replacement = _write(tmp_path / "other.jsonl", [_row("other", 0, s) for s in range(40)])
    replacement.replace(tmp_path / "trial.rank0.jsonl")
    found = compare.where_runs_part(opened, ["A", "B"])
    if len(ranks) == 1:
        assert found["state"] == "no_records" and "run other" in found["detail"]
    else:
        assert "run other" in found["ranks_not_read"][0]
        assert found["ranks_compared"] == [1]


def test_a_colliding_ranks_reach_counts_only_the_selected_runs_training(tmp_path):
    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    _write(tmp_path / "trial.rank1.jsonl", [_row("trial", 1, 7)])
    _write(tmp_path / "trial.rank1.42.jsonl", [_row("trial", 1, 10), _row("other", 1, 99)])
    done = _cli(tmp_path, str(tmp_path), "--run", "trial")
    assert done.returncode == 0, done.stderr
    report = _written(tmp_path)
    assert report["scope"]["ranks_missing"] == [1]
    assert "reach step 10." in report["progress"]["ranks"][1]["why"]


@pytest.mark.parametrize("watch", [False, True])
def test_a_folder_cannot_write_another_runs_evidence_for_a_selected_rank(tmp_path, monkeypatch, capsys, watch):
    from tensorquill import evidence_watch

    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    _write(tmp_path / "trial.rank1.jsonl", [_row("other", 1, 99)])
    out = tmp_path / "chosen.json"
    watching = evidence_watch.watch
    monkeypatch.setattr(evidence_watch, "watch", lambda *a, **kw: watching(*a, **kw, polls=1))
    args = ["tensorquill", str(tmp_path), "--rank", "1", "-o", str(out)]
    monkeypatch.setattr(sys, "argv", args + (["--watch"] if watch else []))
    with pytest.raises(SystemExit) as exited:
        evidence.main()
    assert exited.value.code == 2 and "run other" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("replacement", ["training", "scalar", "remove"])
def test_a_watch_never_replaces_the_selected_runs_evidence_with_another_run(tmp_path, monkeypatch, replacement):
    from tensorquill import evidence_watch

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    out = tmp_path / "chosen.json"
    watching = evidence_watch.watch

    def refresh(*args, **kwargs):
        def change_file(*_):
            if replacement == "training":
                _write(tmp_path / "other.jsonl", [_row("other", 0, 99)]).replace(path)
            elif replacement == "remove":
                path.unlink()
            else:
                _write(path, [_point("other")])

        return watching(*args, **{**kwargs, "polls": 2, "on_update": change_file})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--watch", "--interval", "0", "-o", str(out)])
    with pytest.raises(SystemExit) as exited:
        evidence.main()
    assert exited.value.code == 2
    assert json.loads(out.read_text())["run_id"] == "trial"


@pytest.mark.parametrize("source", ["sibling", "shared", "saved"])
def test_a_listing_does_not_take_a_step_or_judgment_from_another_run(tmp_path, source):
    trial = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    path = tmp_path / "trial.rank1.jsonl" if source == "sibling" else trial
    foreign = _row("other", 1 if source != "saved" else 0, 99, loss="nan")
    if source != "saved":
        _write(path, [foreign])
    evidence.write_evidence(evidence.build_evidence([foreign]), path.with_suffix(".evidence.json"))
    row, = list_runs(tmp_path)
    assert (row["run_id"], row["last_step"]) == ("trial", 3)
    assert row["first_incident"] is None and row["run_state"] in (None, "unknown")
    assert "run other" in row["evidence"]["detail"]


def test_an_unreadable_peer_remains_visible_when_the_only_training_is_foreign(tmp_path, monkeypatch):
    from test_selected_run_report import _refuse_reading

    _write(tmp_path / "trial.rank0.jsonl", [_row("other", 0, 99)])
    _write(tmp_path / "trial.rank1.jsonl", [_row("trial", 1, 3)])
    _refuse_reading(monkeypatch, "trial.rank1.jsonl")
    view = evidence.all_ranks_evidence(tmp_path)
    assert view["judged_ranks"] == []
    assert view["ranks_by_state"] == {"other_run_id": [0], "not_read": [1]}


@pytest.mark.parametrize("failed", ["again.jsonl", "trial.rank1.jsonl", "trial.rank0.jsonl"])
def test_a_missing_part_withholds_the_rank_until_all_its_files_can_be_read(tmp_path, monkeypatch, failed):
    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    _write(tmp_path / "trial.rank1.jsonl", [_row("trial", 1, 5)])
    _write(tmp_path / "again.jsonl", [_row("trial", 1, 99, SECOND)])
    read = compare._read_local

    def incomplete(path, **options):
        if path.name == failed:
            raise PermissionError("no permission")
        return read(path, **options)

    affected = 0 if failed == "trial.rank0.jsonl" else 1
    with monkeypatch.context() as patch:
        patch.setattr(compare, "_read_local", incomplete)
        opened = compare.open_run("trial", tmp_path)
        assert opened["read_from"]["judged_ranks"] == [1 - affected]
        assert failed in opened["read_from"]["unknown_why"][affected]
        assert evidence.all_ranks_evidence(tmp_path)["ranks_by_state"]["not_read"] == [affected]
    assert compare.open_run("trial", tmp_path)["last_step"] == 99


@pytest.mark.parametrize("owner", ["trial", "other"])
def test_a_scalar_only_peer_stays_known_without_a_training_step(tmp_path, owner):
    _write(tmp_path / "trial.rank0.jsonl", [_row(owner, 0, 4), _point("trial", 1)])
    view = evidence.all_ranks_evidence(tmp_path)
    assert view["ranks_by_state"]["nothing_stored"] == [1]
    assert view["judged_ranks"] == ([0] if owner == "trial" else [])
    if owner == "trial":
        opened = compare.open_run("trial", tmp_path)
        assert opened["read_from"]["unknown_ranks"] == [1]
        assert opened["last_step"] == 4


@pytest.mark.parametrize("owner,rank", [("trial", 0), ("trial", 1), ("other", 0), ("other", 1), (None, None)])
def test_a_shared_files_stop_names_the_run_and_rank_it_can_stop(tmp_path, owner, rank):
    from tensorquill import mcp_server

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4), _row("other", 1, 99)])
    own = (owner, rank) == ("trial", 0)
    assert sink.write_stop_notice(path, run_id=owner, rank=rank, attempt=FIRST, reason="sink_error",
                                  step=4 if own else 99)
    raw = sink.read_end_marker(path)
    assert raw["state"] == "capture_stopped" and "run_id" not in raw and "rank" not in raw
    read = compare.open_run("trial", tmp_path, rank=0)["read_from"]
    assert bool(read.get("capture_stopped")) is own
    assert evidence.all_ranks_evidence(tmp_path).get("capture_stopped_ranks", []) == ([0] if own else [])
    row, = list_runs(tmp_path)
    assert row["end"].get("capture_stopped_ranks", []) == ([0] if own else [])
    for result in (evidence.build_evidence(path, rank=0), mcp_server.Source(path).capture_evidence(path, 0)):
        assert (result["run_end"]["state"] == "capture_stopped") is own


def test_a_stopped_rank_is_not_a_new_empty_session_of_another_rank(tmp_path):
    path = _write(tmp_path / "trial.rank0.jsonl", [dict(_row("trial", 0, 4, SECOND), ts=SECOND / 1000)])
    _write(tmp_path / "again.jsonl", [_point("trial"), _row("trial", 1, 11)])
    assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=SECOND, reason="sink_error", step=4)
    assert "capture_stopped" not in compare.open_run("trial", tmp_path, rank=1)["read_from"]
    assert compare.open_run("trial", tmp_path, rank=0)["read_from"]["capture_stopped"]["0"]["step"] == 4


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_scalar_before_the_listings_tail_cannot_clear_the_rank(tmp_path, reverse, suffix):
    point = _point("other")
    if reverse:
        point = dict(reversed(list(point.items())))
    path = _write(tmp_path / ("trial.rank0" + suffix), [_row("trial", 0, 0), point])
    rows = [dict(_row("trial", 0, step), padding="." * 20000) for step in range(1, 61)]
    _write(path, rows)
    evidence.write_evidence(evidence.build_evidence(rows), sink.beside_records(path, ".evidence.json"))
    row, = list_runs(tmp_path)
    assert row["evidence"]["state"] == "several_run_ids"
    assert row["run_state"] is None and row["last_step"] is None


@pytest.mark.parametrize("name,scalar_first", [("trial.rank0.jsonl", False), ("capture.jsonl", True)])
def test_a_direct_comparison_keeps_the_training_owner_and_refuses_mixed_series(tmp_path, name, scalar_first):
    from tensorquill import compare_runs
    from test_selected_run_report import _manifest_of

    rows = [_row("trial", 0, 4), _point("other")]
    path = _write(tmp_path / name, rows[::-1] if scalar_first else rows)
    second = _write(tmp_path / "second.rank0.jsonl", [_row("second", 0, 4)])
    for run in ("trial", "second"):
        _manifest_of(tmp_path, run, world=2)
    found = compare_runs(path, second)
    assert found["runs"][0]["run_id"] == "trial"
    assert found["divergence"]["state"] == "no_answer"
    assert found["divergence"]["several_run_ids"] == {"a": ["other", "trial"]}

    from tensorquill.evaluation import envelope, score
    from tensorquill.evidence import build_evidence

    def scored(run, value):
        result = score(source="plain", observation="quiz", domain="math", task="quiz", key="accuracy",
                       value=value, count=1, planned=1, status="complete", unit="percent", direction="higher")
        return dict(_point(run), seq=1, evaluation=envelope(result, step=20))

    own = [_row("trial", 0, 4), scored("trial", 80)]
    mixed = [*own, scored("other", 77)]
    _write(path, mixed[::-1] if scalar_first else mixed)
    expected = build_evidence(own)["retention"]
    for selected in (0, None):
        result = compare_runs(path, second, rank=selected)
        run = result["runs"][0]
        assert run["last_step"] == 4
        observed = run["retention"] if selected == 0 else run["retention_by_rank"][0]["retention"]
        assert observed == expected and len(observed["observations"]) == 1
        assert result["divergence"]["several_run_ids"] == {"a": ["other", "trial"]}
    with pytest.raises(ValueError):
        compare.open_run("other" if scalar_first else "trial", tmp_path)


def test_a_legacy_stream_without_a_run_id_is_not_a_run_named_for_its_file(tmp_path):
    row = _row("old", 0, 4)
    del row["run_id"]
    path = _write(tmp_path / "old.jsonl", [row])
    opened = compare.open_run(path)
    assert opened["evidence"]["run_id"] is None and opened["last_step"] == 4
    assert list_runs(tmp_path)[0]["last_step"] == 4
    _write(path, [_row("old", 0, 5)])
    with pytest.raises(ValueError, match="more than one run"):
        compare.open_run(path)


@pytest.mark.parametrize("name", ["again.jsonl", "zzz.jsonl", "zzz.jsonl.gz"])
def test_a_watched_rank_includes_the_other_files_rows_and_stop(tmp_path, monkeypatch, name):
    from tensorquill import evidence_watch

    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    path = _write(tmp_path / name, [_row("trial", 0, 99, SECOND, loss="nan")])
    assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=SECOND, reason="sink_error", step=99)
    out = tmp_path / "seen.json"
    watch = evidence_watch.watch
    monkeypatch.setattr(evidence_watch, "watch", lambda *a, **kw: watch(*a, **kw, polls=1))
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "0", "--watch", "-o", str(out)])
    evidence.main()
    viewed = json.loads(out.read_text())
    assert viewed["run_end"]["state"] == "capture_stopped"
    assert viewed["training_loss"]["last"]["step"] == 99
    assert viewed["training_loss"]["known"] == 2


@pytest.mark.parametrize("change", ["new", "replace", "remove", "append", "preserve_stamp", "same_tick"])
def test_a_watched_rank_never_uses_a_partial_or_mixed_restart(tmp_path, monkeypatch, change):
    from tensorquill import evidence_watch

    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    extra = tmp_path / "zzz.jsonl"
    if change != "new":
        _write(extra, [_row("trial", 0, 99, SECOND)])
    if change == "same_tick":
        _coarse_clock(monkeypatch, extra)
    out = tmp_path / "seen.json"
    watch = evidence_watch.watch

    def refresh(*args, **kwargs):
        def change_file(*_):
            if change == "replace":
                _write(tmp_path / "fresh.jsonl", [_row("foreign", 0, 100)]).replace(extra)
            elif change == "same_tick":
                extra.write_bytes(extra.read_bytes().replace(b"trial", b"other"))
            elif change == "preserve_stamp":
                stamp = extra.stat()
                fresh = _write(tmp_path / "fresh.jsonl", [_row("other", 0, 99, SECOND)])
                assert fresh.stat().st_size == stamp.st_size
                os.utime(fresh, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                fresh.replace(extra)
            elif change == "remove":
                extra.unlink()
            else:
                _write(extra, [_point("trial"), _point("foreign")])

        return watch(*args, **{**kwargs, "polls": 2, "on_update": change_file})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "0", "--watch", "--interval", "0",
                                     "-o", str(out)])
    with pytest.raises(SystemExit) as exited:
        evidence.main()
    assert exited.value.code == 2
    assert json.loads(out.read_text())["training_loss"]["last"]["step"] == (4 if change == "new" else 99)


def test_every_rank_that_depends_on_an_unreadable_shared_supplement_is_withheld(tmp_path, monkeypatch):
    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    _write(tmp_path / "trial.rank1.jsonl", [_row("trial", 1, 5)])
    _write(tmp_path / "trial.rank2.jsonl", [_row("trial", 2, 6)])
    extra = _write(tmp_path / "zzz.jsonl", [_point("trial"), _row("trial", 1, 99, SECOND)])
    read = compare._read_local

    def incomplete(path, **options):
        if path == extra:
            raise PermissionError("no permission")
        return read(path, **options)

    with monkeypatch.context() as patch:
        patch.setattr(compare, "_read_local", incomplete)
        assert evidence.all_ranks_evidence(tmp_path)["ranks_by_state"] == {"current": [2], "not_read": [0, 1]}
        assert compare.open_run("trial", tmp_path)["read_from"]["judged_ranks"] == [2]
    assert compare.open_run("trial", tmp_path, rank=1)["last_step"] == 99


def test_an_unreadable_stop_step_does_not_use_the_last_step_of_another_writer(tmp_path):
    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4), _row("other", 1, 99)])
    assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason="sink_error", step=4)
    notice = sink.stop_notice_path(path)
    doc = json.loads(notice.read_text())
    del doc["step"]
    notice.write_text(json.dumps(doc))
    stop = compare.open_run("trial", tmp_path, rank=0)["read_from"]["capture_stopped"]["0"]
    assert stop["step_not_read"] and stop["last_stored_step"] == 4


@pytest.mark.parametrize("owner", ["trial", "other"])
def test_even_a_scalar_only_session_has_an_owner_for_its_stop(tmp_path, owner, monkeypatch):
    from tensorquill import evidence_report, mcp_server

    path = _write(tmp_path / "trial.rank0.jsonl", [_point("trial")])
    assert sink.write_stop_notice(path, run_id=owner, rank=0, attempt=FIRST, reason="sink_error", step=None)
    out = tmp_path / "seen.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "0", "-o", str(out)])
    evidence.main()
    for result in (evidence.build_evidence(path, rank=0), mcp_server.Source(path).capture_evidence(path, 0),
                   evidence_report._rank_file_read(path, 0, {})[0], json.loads(out.read_text())):
        assert (result["run_end"]["state"] == "capture_stopped") is (owner == "trial")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_direct_file_selects_the_requested_ranks_training_owner(tmp_path, reverse, suffix):
    from tensorquill import mcp_server

    rows = [_row("trial", 0, 3), _row("other", 1, 9)]
    path = _write(tmp_path / ("trial.rank0" + suffix), rows[::-1] if reverse else rows)
    for rank, owner, step in ((0, "trial", 3), (1, "other", 9)):
        selected = compare.open_run(path, rank=rank)
        assert selected["run_id"] == evidence.build_evidence(path, rank=rank)["run_id"] == owner
        assert selected["evidence"]["run_id"] == mcp_server.Source(path).capture_evidence(path, rank)["run_id"] == owner
        assert selected["last_step"] == step
    with pytest.raises(ValueError, match="more than one run"):
        compare.open_run(path)
    _write(path, [_row("trial", 1, 11)])
    with pytest.raises(ValueError, match="more than one run"):
        compare.open_run(path, rank=1)
    assert compare.open_run(path, rank=0)["last_step"] == 3


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_direct_file_never_gives_legacy_training_another_ranks_name(tmp_path, reverse, suffix):
    from test_selected_run_report import _manifest_of

    _manifest_of(tmp_path, "trial", world=2)
    path = tmp_path / ("trial.rank0" + suffix)
    path.touch()
    with pytest.raises(RunLookupError):
        compare.open_run(path, rank=1)
    rows = [_row("trial", 0, 3), _row("old", 1, 8)]
    del rows[1]["run_id"]
    _write(path, rows[::-1] if reverse else rows)
    opened = compare.open_run(path, rank=1)
    assert opened["run_id"] == "trial.rank0"
    assert opened["evidence"]["run_id"] is None and opened["manifest"] is None
    assert opened["last_step"] == 8
    assert compare.open_run(path, rank=0)["run_id"] == "trial"
    with pytest.raises(ValueError, match="more than one run"):
        compare.open_run(path)


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_legacy_ranks_compare_only_while_the_reread_is_still_unnamed(tmp_path, suffix):
    from tensorquill import compare_runs

    rows = [_row("old", rank, step) for rank in (0, 1) for step in range(24)]
    for row in rows:
        del row["run_id"]
    paths = [_write(tmp_path / (name + suffix), rows) for name in ("old", "older")]
    assert compare_runs(*paths)["divergence"]["ranks_compared"] == [0, 1]
    opened = [compare.open_run(path) for path in paths]
    replacement = _write(tmp_path / ("new" + suffix), [dict(r, run_id="old") for r in rows])
    replacement.replace(paths[0])
    found = compare.where_runs_part(opened, ["A", "B"])
    assert found["state"] == "no_records"
    assert set(found["ranks_not_read"]) == {0, 1}


def test_a_legacy_scalar_before_a_named_step_cannot_pin_a_file_to_its_stem(tmp_path):
    from tensorquill import compare_runs

    point = _point("trial")
    del point["run_id"]
    path = _write(tmp_path / "trial.jsonl", [point, _row("trial", 0, 4)])
    reference = _write(tmp_path / "second.jsonl", [_row("second", 0, 4)])
    opened = compare.open_run(path)
    assert opened["run_id"] == opened["evidence"]["run_id"] == "trial"
    assert compare_runs(path, reference)["divergence"]["state"] == "no_answer"


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_an_unnamed_file_cannot_take_the_name_of_a_real_run(tmp_path, suffix):
    from test_selected_run_report import _manifest_of

    legacy = _row("old", 0, 99)
    del legacy["run_id"]
    path = _write(tmp_path / ("old" + suffix), [legacy])
    assert list_runs(tmp_path)[0]["last_step"] == 99
    _write(tmp_path / "old.rank1.jsonl", [_row("old", 1, 4)])
    _manifest_of(tmp_path, "old", world=2)
    opened = compare.open_run("old", tmp_path)
    assert opened["last_step"] == 4 and opened["read_from"]["judged_ranks"] == [1]
    row, = list_runs(tmp_path)
    assert row["last_step"] == 4
    direct = compare.open_run(path)
    assert direct["last_step"] == 99 and direct["manifest"] is None


@pytest.mark.parametrize("name", ["old.jsonl", "old.rank0.jsonl"])
def test_an_unnamed_record_never_inherits_a_named_stop_or_manifest(tmp_path, name):
    from tensorquill import mcp_server
    from test_selected_run_report import _manifest_of

    legacy = _row("old", 0, 9)
    del legacy["run_id"]
    path = _write(tmp_path / name, [legacy])
    assert sink.write_stop_notice(path, run_id="old", rank=0, attempt=FIRST, reason="sink_error", step=9)
    saved = evidence.build_evidence([_row("old", 0, 99, loss="nan")])
    evidence.write_evidence(saved, sink.beside_records(path, ".evidence.json"))
    row, = list_runs(tmp_path)
    assert not row["end"].get("capture_stopped_ranks")
    assert row["evidence"]["state"] == "unreadable" and row["first_incident"] is None
    _manifest_of(tmp_path, "old", world=1)
    for result in (evidence.build_evidence(path, rank=0), mcp_server.Source(path).capture_evidence(path, 0)):
        assert result["run_id"] is None and result["run_end"]["state"] == "not_closed"
        assert result["run"]["project"] != "shared"


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("reverse", [False, True])
def test_a_shared_rank_named_file_is_required_by_each_recorded_rank(tmp_path, monkeypatch, reverse, suffix):
    from test_selected_run_report import _report

    rows = [_row("trial", 0, 4), _row("trial", 1, 99, SECOND)]
    shared = _write(tmp_path / ("trial.rank0" + suffix), rows[::-1] if reverse else rows)
    _write(tmp_path / "trial.rank1.jsonl", [_row("trial", 1, 5)])
    assert compare.open_run("trial", tmp_path, rank=1)["last_step"] == 99
    assert compare.open_run("trial", tmp_path)["last_step"] == 99
    assert _report(tmp_path, "trial")["scope"]["ranks_covered"] == [0, 1]
    read = compare._read_local

    def incomplete(path, **options):
        if path == shared:
            raise PermissionError("lost")
        return read(path, **options)

    with monkeypatch.context() as patch:
        patch.setattr(compare, "_read_local", incomplete)
        assert evidence.all_ranks_evidence(tmp_path)["ranks_by_state"] == {"not_read": [0, 1]}
        opened = compare.open_run("trial", tmp_path)["read_from"]
        assert opened["judged_ranks"] == [] and opened["unknown_ranks"] == [0, 1]
    assert compare.open_run("trial", tmp_path, rank=1)["last_step"] == 99


@pytest.mark.parametrize("shared", [True, False])
def test_a_scalar_only_peer_is_present_in_progress_in_every_layout(tmp_path, shared):
    from test_selected_run_report import _report

    first = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    _write(first if shared else tmp_path / "trial.rank1.jsonl", [_point("trial", 1)])
    report = _report(tmp_path, "trial")
    assert report["scope"]["ranks_missing"] == [1]
    assert [(p["rank"], p["current"]) for p in report["progress"]["ranks"]] == [(0, True), (1, False)]
    assert report["progress"]["stored_place"]["step"] is None


@pytest.mark.parametrize("change", ["other_rank", "empty_stop", "empty_replacement", "append"])
def test_a_folder_watch_rechecks_each_member_and_new_empty_stops(tmp_path, monkeypatch, change):
    from tensorquill import evidence_watch

    empty = change == "empty_stop"
    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 9, FIRST if empty else SECOND, loss="nan")])
    extra = tmp_path / "zzz.jsonl"
    if empty:
        extra.touch()
        os.utime(extra, (1111111111, 1111111111))
    else:
        _write(extra, [_row("trial", 0, 3)])
    seen = []
    out = tmp_path / "seen.json"
    watch = evidence_watch.watch

    def update(doc, _):
        seen.append((doc["run_end"]["state"], doc["training_loss"]["last"]["step"]))
        if len(seen) > 1:
            return
        if empty:
            assert sink.write_stop_notice(extra, run_id="trial", rank=0, attempt=SECOND, reason="sink_error", step=None)
        elif change == "append":
            _write(path, [_row("trial", 0, 10, SECOND)])
        elif change == "empty_replacement":
            path.write_bytes(b"")
        else:
            _write(tmp_path / "new.jsonl", [_row("other", 1, 8)]).replace(path)

    def refresh(*args, **kwargs):
        return watch(*args, **{**kwargs, "polls": 2, "on_update": update})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "0", "--watch", "--interval", "0",
                                     "-o", str(out)])
    if change in ("other_rank", "empty_replacement"):
        with pytest.raises(SystemExit) as refused:
            evidence.main()
        assert refused.value.code == 2 and seen == [("not_closed", 9)]
        assert any(i["kind"] == "non_finite" for i in json.loads(out.read_text())["incidents"])
    else:
        evidence.main()
        assert seen == [("not_closed", 9), ("capture_stopped", 9) if empty else ("not_closed", 10)]


@pytest.mark.parametrize("replace", [False, True])
def test_cached_capture_follows_the_physical_file_even_with_restored_time(tmp_path, replace):
    from tensorquill import mcp_server

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    source = mcp_server.Source(path)
    assert source.capture_evidence(path, 0)["run_id"] == "trial"
    before = path.stat()
    other = _write(tmp_path / "new.jsonl", [_row("other", 0, 4)])
    if replace:
        other.replace(path)
    else:
        path.write_bytes(other.read_bytes())
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    for owner in ("other", "trial"):
        assert sink.write_stop_notice(path, run_id=owner, rank=0, attempt=FIRST, reason="sink_error", step=4)
        found = source.capture_evidence(path, 0)
        assert found["run_id"] == "other"
        assert (found["run_end"]["state"] == "capture_stopped") is (owner == "other")
        assert found["training_loss"]["last"]["step"] == 4


def test_a_watched_file_rechecks_a_same_length_rewrite_away_from_its_edges(tmp_path):
    from tensorquill import evidence_records

    rows = [dict(_row("trial", 0, step), padding="." * 4096) for step in range(6)]
    path = _write(tmp_path / "trial.rank0.jsonl", rows)
    tail = evidence_records._Tail(path, 0, "trial")
    assert tail.poll()
    before = path.stat()
    data = path.read_bytes()
    index = data.index(b'trial', len(data) // 2)
    path.write_bytes(data[:index] + b'other' + data[index + 5:])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="more than one run"):
        tail.poll()


def test_a_listing_rechecks_an_old_scalar_when_the_scanned_prefix_is_rewritten(tmp_path, monkeypatch):
    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 0), _point("trial")])
    _write(path, [dict(_row("trial", 0, step), padding="." * 20000) for step in range(1, 64)])
    _coarse_clock(monkeypatch, path)
    row, = list_runs(tmp_path)
    assert row["last_step"] == 63
    before = path.stat()
    data = path.read_bytes()
    index = data.index(b"trial", data.index(b"\n") + 1)
    path.write_bytes(data[:index] + b"other" + data[index + 5:])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    row, = list_runs(tmp_path)
    assert row["evidence"]["state"] == "several_run_ids"


@pytest.mark.parametrize("reader", ["compare", "all", "rank", "report", "cli"])
def test_a_shared_source_losing_one_rank_during_the_read_cannot_leave_it_current(
        tmp_path, monkeypatch, reader):
    from tensorquill import evidence_records, evidence_report

    shared = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4), _row("trial", 1, 99, SECOND)])
    _write(tmp_path / "trial.rank1.jsonl", [_row("trial", 1, 5)])
    read = evidence_records._load_counted

    def replace(path, *args, **kwargs):
        if path == shared:
            _write(tmp_path / "tmp.jsonl", [_row("trial", 0, 6)]).replace(shared)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(evidence_records, "_load_counted", replace)
    if reader == "compare":
        opened = compare.open_run("trial", tmp_path)["read_from"]
        assert opened["judged_ranks"] == [0] and opened["unknown_ranks"] == [1]
    elif reader == "all":
        assert evidence.all_ranks_evidence(tmp_path)["ranks_by_state"] == {"current": [0], "not_read": [1]}
    elif reader == "rank":
        with pytest.raises(RunLookupError):
            compare.open_run("trial", tmp_path, rank=1)
    elif reader == "report":
        with pytest.raises(SystemExit) as refused:
            evidence_report._main([str(tmp_path), "--run", "trial", "--rank", "1", "-o", str(tmp_path / "out")])
        assert refused.value.code == 2
    else:
        out = tmp_path / "rank.json"
        monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "1", "-o", str(out)])
        with pytest.raises(SystemExit) as refused:
            evidence.main()
        assert refused.value.code == 2 and not out.exists()


@pytest.mark.parametrize("saved", ["legacy", "rank"])
def test_a_saved_judgment_needs_the_same_recorded_run_and_rank(tmp_path, saved):
    path = _write(tmp_path / "old.rank0.jsonl", [_row("old", 0, 3)])
    old = _row("old", 1 if saved == "rank" else 0, 99, loss="nan")
    if saved == "legacy":
        del old["run_id"]
    evidence.write_evidence(evidence.build_evidence([old]), sink.beside_records(path, ".evidence.json"))
    row, = list_runs(tmp_path)
    assert row["last_step"] == 3 and row["first_incident"] is None
    assert row["run_state"] is None and row["evidence"]["state"] == "unreadable"


def test_unnamed_scalar_history_does_not_inherit_the_files_named_manifest(tmp_path):
    from tensorquill import evidence_report, mcp_server
    from test_selected_run_report import _manifest_of

    row = _point("old")
    del row["run_id"]
    path = _write(tmp_path / "old.rank0.jsonl", [row])
    _manifest_of(tmp_path, "old", world=1)
    for found in (evidence.build_evidence(path, rank=0), mcp_server.Source(path).capture_evidence(path, 0),
                  evidence_report._rank_file_read(path, 0, {})[0]):
        assert found["run_id"] is None and found["run"]["project"] != "shared"


def _coarse_clock(monkeypatch, path):
    from tensorquill import evidence_records, evidence_watch, mcp_source, runs_scan

    observe = sink._file_version
    version = observe(path.stat())
    now = [version.changed]

    def same_version(stat):
        observed = observe(stat)
        if observed.identity == version.identity and observed.size == version.size:
            return version
        return observed

    for module in (sink, evidence_records, evidence_watch, mcp_source, runs_scan):
        monkeypatch.setattr(module, "_file_version", same_version)
    monkeypatch.setattr(sink, "_read_clock_ns", lambda: now[0], raising=False)
    return now


def test_a_coarse_clock_cannot_hide_a_changed_owner_inside_the_watch_cursor(tmp_path, monkeypatch):
    from tensorquill import evidence_records

    rows = [dict(_row("trial", 0, step), padding="." * 4096) for step in range(6)]
    path = _write(tmp_path / "trial.rank0.jsonl", rows)
    now = _coarse_clock(monkeypatch, path)
    tail = evidence_records._Tail(path, 0, "trial")
    assert tail.poll()
    data = path.read_bytes()
    index = data.index(b"trial", len(data) // 2)
    path.write_bytes(data[:index] + b"other" + data[index + 5:])
    now[0] += 2_000_000_000
    with pytest.raises(ValueError, match="more than one run"):
        tail.poll()


def test_a_coarse_clock_capture_cache_verifies_the_first_read_after_the_tick(tmp_path, monkeypatch):
    from pathlib import Path

    from tensorquill import mcp_server, mcp_source

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    now = _coarse_clock(monkeypatch, path)
    source = mcp_server.Source(path)
    assert source.capture_evidence(path, 0)["run_id"] == "trial"
    first = path.read_bytes()
    path.write_bytes(first.replace(b"trial", b"other"))
    assert source.capture_evidence(path, 0)["run_id"] == "other"
    path.write_bytes(first)
    now[0] += 2_000_000_000
    assert source.capture_evidence(path, 0)["run_id"] == "trial"
    opened = Path.open

    def guarded(file, *args, **kwargs):
        assert file != path
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    monkeypatch.setattr(mcp_source, "_load_counted", lambda *a, **kw: pytest.fail("reread stable history"))
    assert source.capture_evidence(path, 0)["run_id"] == "trial"


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_watch_verifies_an_ambiguous_prefix_once_after_the_clock_tick(tmp_path, monkeypatch, suffix):
    from tensorquill import evidence_records

    path = _write(tmp_path / ("trial.rank0" + suffix), [_row("trial", 0, 4)])
    now = _coarse_clock(monkeypatch, path)
    tail = evidence_records._Tail(path, 0, "trial")
    assert tail.poll()
    checks = []
    verify = tail._rewritten_prefix

    def verify_during_tick():
        checks.append(now[0])
        now[0] += 2_000_000_000
        return verify()

    monkeypatch.setattr(tail, "_rewritten_prefix", verify_during_tick)
    assert not tail.poll()
    assert not tail.poll()
    assert not tail.poll()
    _write(path, [_row("trial", 0, 5)])
    assert tail.poll() and tail.restarts == 0
    assert len(checks) == 2 and [r["step"] for r in tail.records] == [4, 5]


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("top,nested", [(None, 1), (1, None), (1, 0), (0, 1), (None, 0)])
def test_saved_rank_ownership_uses_the_judged_rank_even_for_an_empty_file(tmp_path, empty, top, nested):
    from tensorquill.evidence_rank import rank_conflict

    path = tmp_path / "trial.rank0.jsonl"
    if empty:
        path.touch()
    else:
        _write(path, [_row("trial", 0, 3)])
    saved = evidence.build_evidence([_row("trial", 0, 3, loss="nan")])
    saved.pop("rank")
    if top is not None:
        saved["rank"] = top
    if nested is not None:
        saved["detection"] = {"source": "python", "rank": nested}
    evidence.write_evidence(saved, path.with_suffix(".evidence.json"))
    row, = list_runs(tmp_path)
    if (top if top is not None else nested) == 1:
        assert row["first_incident"] is None and row["run_state"] is None
        assert row["evidence"]["state"] == "unreadable"
    else:
        assert row["first_incident"]["step"] == 3
        if note := rank_conflict(saved):
            assert note in row["evidence"]["detail"]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_the_store_run_owns_its_id_before_an_anonymous_files_label(tmp_path, suffix):
    from test_runs_compare import hand_store

    hand_store(tmp_path, {"old": (None, [])})
    legacy = _row("old", 0, 99)
    del legacy["run_id"]
    path = _write(tmp_path / ("old" + suffix), [legacy])
    assert compare.open_run(path)["last_step"] == 99
    assert compare.open_run("old", tmp_path)["last_step"] == 59
    row, = list_runs(tmp_path)
    assert row["last_step"] == 59 and row["run_id"] == "old"
    _write(tmp_path / "local.jsonl", [_row("old", 0, 13)])
    assert compare.open_run("old", tmp_path)["last_step"] == 13
    assert list_runs(tmp_path)[0]["last_step"] == 13


@pytest.mark.parametrize("ending", ["whole", "torn", "collision", "interrupted", "missing_tail"])
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_selected_membership_needs_a_complete_scan_even_after_collision_routing(
        tmp_path, monkeypatch, suffix, ending):
    import gzip

    from tensorquill import runs_scan

    first = _row("trial", 0, 4)
    last = _row("trial", 1, 99, SECOND)
    data = json.dumps(first).encode() + b"\n" + json.dumps(last).encode()
    if ending == "torn":
        data = data[:-3]
    elif ending != "whole":
        data += b"\n"
    shared = tmp_path / ("trial.rank0" + suffix)
    shared.write_bytes(gzip.compress(data) if suffix.endswith(".gz") else data)
    _write(tmp_path / "trial.rank1.jsonl", [_row("trial", 1, 5)])
    if ending == "collision":
        _write(tmp_path / "trial.rank2.jsonl", [_row("trial", 2, 12)])
        _write(tmp_path / "trial.rank3.jsonl", [_row("trial", 2, 13)])
    if ending in ("interrupted", "missing_tail"):
        parts = runs_scan._tail_parts
        start = 12 if ending == "interrupted" else 0
        monkeypatch.setattr(runs_scan, "_tail_parts", lambda p: ([], False, start, b"") if p == shared else parts(p))
        monkeypatch.setattr(runs_scan, "_scan_file", lambda *args: ({}, False))
    expected = 5 if ending == "torn" else 99
    assert compare.open_run("trial", tmp_path, rank=1)["last_step"] == expected
    assert evidence.all_ranks_evidence(tmp_path)["last_step"]["max"] == expected


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_rank_read_cannot_assume_a_persistently_unreadable_source_was_empty(tmp_path, monkeypatch, suffix):
    from test_selected_run_report import _refuse_reading

    shared = _write(tmp_path / ("trial.rank0" + suffix), [_row("trial", 0, 4), _row("trial", 1, 99, SECOND)])
    _write(tmp_path / "trial.rank1.jsonl", [_row("trial", 1, 5)])
    with monkeypatch.context() as patch:
        _refuse_reading(patch, shared.name)
        with pytest.raises(RunLookupError, match="not read"):
            compare.open_run("trial", tmp_path, rank=1)
    assert compare.open_run("trial", tmp_path, rank=1)["last_step"] == 99


@pytest.mark.parametrize("saved", [False, True])
def test_an_mcp_summary_and_its_incident_sequence_follow_the_same_file(tmp_path, monkeypatch, saved):
    from tensorquill import mcp_server, mcp_summary

    path = tmp_path / ("summary.evidence.json" if saved else "trial.rank0.jsonl")

    def replace(run, step):
        row = _row(run, 0, step, loss="nan")
        contents = evidence.build_evidence([row]) if saved else row
        path.write_bytes(json.dumps(contents).encode().ljust(65536, b" ") + b"\n")

    replace("trial", 3)
    _coarse_clock(monkeypatch, path)
    source = mcp_server.Source(path)
    for owner, step in (("trial", 3), ("other", 7), ("trial", 9)):
        replace(owner, step)
        found = mcp_summary.get_run_summary(source, {})
        assert found["scope"]["run_id"] == owner
        assert found["incidents_sequence"]["matches_list_incidents"]
        assert [i["step"] for i in mcp_summary._kept_sequence(source, None)[0]] == [step]
        if not saved:
            assert source.capture_evidence(path, 0)["run_id"] == owner


@pytest.mark.parametrize("dependency", ["notice", "manifest", "saved_manifest", "shared"])
def test_cached_summary_follows_only_the_selected_files_sidecars(tmp_path, monkeypatch, dependency):
    from pathlib import Path

    from tensorquill import manifest, mcp_server, mcp_summary
    from test_selected_run_report import _manifest_of

    steps = [_row("trial", 0, 3)]
    if dependency == "shared":
        steps.insert(0, _point("other", 1))
    path = _write(tmp_path / "trial.rank0.jsonl", steps)
    if dependency == "saved_manifest":
        doc = evidence.build_evidence(path)
        path = tmp_path / "saved.evidence.json"
        evidence.write_evidence(doc, path)
    if dependency == "notice":
        assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason="sink_error", step=3)
        sidecar = sink.stop_notice_path(path)
    else:
        _manifest_of(tmp_path, "trial", world=1)
        sidecar = manifest.local_manifest_path(path, "trial")
    unrelated = _write(tmp_path / "other.rank0.jsonl", [_row("other", 0, 8)])
    _manifest_of(tmp_path, "other", world=1)
    guarded = {unrelated, manifest.local_manifest_path(unrelated, "other")}
    opened = Path.open

    def only_related(file, *args, **kwargs):
        assert file not in guarded
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", only_related)
    _coarse_clock(monkeypatch, sidecar)
    source = mcp_server.Source(path)
    first = mcp_summary.get_run_summary(source, {"include_provenance": True})
    if dependency == "notice":
        assert first["progress"]["capture_stopped"]
        sidecar.write_bytes(sidecar.read_bytes().replace(b"trial", b"other"))
        assert not mcp_summary.get_run_summary(source, {})["progress"]["capture_stopped"]
    else:
        assert first["provenance"]["identity"]["name"]["value"] == "same"
        sidecar.write_bytes(sidecar.read_bytes().replace(b"same", b"next"))
        after = mcp_summary.get_run_summary(source, {"include_provenance": True})
        assert after["provenance"]["identity"]["name"]["value"] == "next"


@pytest.mark.parametrize("name", ["old.jsonl", "old.rank0.jsonl"])
@pytest.mark.parametrize("owner", [None, "other", "old"])
def test_a_stored_id_is_only_shadowed_by_observed_local_records_even_without_a_newline(tmp_path, name, owner):
    from test_runs_compare import hand_store

    hand_store(tmp_path, {"old": (None, [])})
    record = _row(owner, 0, 13)
    if owner is None:
        del record["run_id"]
    path = tmp_path / name
    path.write_text(json.dumps(record))
    assert compare.open_run(path)["last_step"] == 13
    expected = 13 if owner == "old" else 59
    assert compare.open_run("old", tmp_path)["last_step"] == expected
    row, = (r for r in list_runs(tmp_path) if r["run_id"] == "old")
    assert row["source"] == ("local" if owner == "old" else "store")
    assert row["last_step"] == expected


@pytest.mark.parametrize("name", ["old.jsonl", "old.rank0.jsonl", "old.rank0.jsonl.gz"])
@pytest.mark.parametrize("owner", [None, "old"])
def test_an_incomplete_local_owner_check_never_lets_a_label_displace_the_store(
        tmp_path, monkeypatch, name, owner):
    from tensorquill import runs_find
    from test_runs_compare import hand_store

    hand_store(tmp_path, {"old": (None, []), "peer": (None, [])})
    peer = next(r for r in list_runs(tmp_path) if r["run_id"] == "peer")
    row = _row("old", 0, 99)
    if owner is None:
        del row["run_id"]
    path = _write(tmp_path / name, [row])
    read = runs_find._membership_rows

    def interrupted(callback):
        missed = False

        def fail_once(selected):
            nonlocal missed
            if selected == path and not missed:
                missed = True
                raise PermissionError("private diagnostic")
            return read(selected)

        with monkeypatch.context() as patch:
            patch.setattr(runs_find, "_membership_rows", fail_once)
            return callback()

    found = interrupted(lambda: compare.open_run("old", tmp_path))
    assert found["last_step"] == 59 and found["evidence"]["run_state"]["state"] == "unknown"
    assert "not_read" in {r["code"] for r in found["evidence"]["run_state"]["reasons"]}
    rows = {r["run_id"]: r for r in interrupted(lambda: list_runs(tmp_path))}
    assert rows["old"]["last_step"] == 59 and rows["old"]["run_state"] == "unknown"
    assert "private diagnostic" not in str(rows)
    assert rows["peer"]["run_state"] == peer["run_state"]
    assert compare.open_run("old", tmp_path)["last_step"] == (99 if owner else 59)
    assert compare.open_run(path)["last_step"] == 99


def test_an_unconfirmed_local_copy_does_not_clear_the_stores_known_failure(tmp_path, monkeypatch):
    from tensorquill import runs_find
    from test_runs_compare import NOT_FINITE, hand_store

    hand_store(tmp_path, {"old": (None, [NOT_FINITE])})
    path = _write(tmp_path / "old.rank0.jsonl", [_row("old", 0, 4)])

    def fail(_):
        raise PermissionError("lost")

    monkeypatch.setattr(runs_find, "_membership_rows", fail)
    assert compare.open_run("old", tmp_path)["evidence"]["run_state"]["state"] == "unhealthy"
    row, = list_runs(tmp_path)
    assert row["run_state"] == "unhealthy" and row["last_step"] == 59
    assert compare.open_run(path)["last_step"] == 4


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_bare_copy_lost_during_discovery_keeps_the_matching_store_uncertain(tmp_path, monkeypatch, suffix):
    from test_runs_compare import hand_store
    from test_selected_run_report import _refuse_reading

    hand_store(tmp_path, {"old": (None, []), "peer": (None, [])})
    path = _write(tmp_path / ("old" + suffix), [_row("old", 0, 9)])
    baseline = next(r for r in list_runs(tmp_path) if r["run_id"] == "peer")
    with monkeypatch.context() as patch:
        _refuse_reading(patch, path.name)
        opened = compare.open_run("old", tmp_path)
        assert opened["last_step"] == 59 and opened["evidence"]["run_state"]["state"] == "unknown"
        listed = {r["run_id"]: r for r in list_runs(tmp_path)}
        assert listed["old"]["run_state"] == "unknown"
        assert listed["peer"]["run_state"] == baseline["run_state"]
    assert compare.open_run("old", tmp_path)["last_step"] == 9


def test_a_shared_copy_can_only_establish_its_observed_named_ranks(tmp_path):
    from test_runs_compare import hand_store

    hand_store(tmp_path, {"old": (None, [])})
    anonymous = _row("old", 0, 99)
    del anonymous["run_id"]
    path = _write(tmp_path / "old.jsonl", [anonymous, _row("old", 1, 13)])
    found = compare.open_run("old", tmp_path)
    assert found["read_from"]["judged_ranks"] == [1] and found["last_step"] == 13
    assert compare.open_run(path, rank=0)["last_step"] == 99
    with pytest.raises(RunLookupError):
        compare.open_run("old", tmp_path, rank=0)


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_cached_summary_tracks_the_readers_manifest_candidates_in_order(tmp_path, monkeypatch, suffix):
    from tensorquill import mcp_server, mcp_summary
    from test_selected_run_report import _refuse_reading

    path = _write(tmp_path / ("trial.rank0" + suffix), [_row("other", 0, 4)])
    fallback = tmp_path / "trial.run.json"
    primary = tmp_path / "other.run.json"
    cached = mcp_server.Source(path)

    def update(file, lr, owner="other"):
        file.write_text(json.dumps({"schema_version": 1, "run_id": owner, "world_size": 1, "config": {"lr": lr}}))

    def check(expected):
        for src in (cached, mcp_server.Source(path)):
            reply = mcp_summary.get_run_summary(src, {"include_config": True})
            assert reply["scope"]["run_id"] == "other"
            assert reply["provenance"]["config"].get("value") == expected

    check(None)
    update(fallback, 1)
    _coarse_clock(monkeypatch, fallback)
    check({"lr": 1})
    update(fallback, 2)
    check({"lr": 2})
    update(primary, 3)
    check({"lr": 3})
    with monkeypatch.context() as patch:
        _refuse_reading(patch, primary.name)
        check({"lr": 2})
    check({"lr": 3})
    primary.write_text("{")
    check({"lr": 2})
    update(primary, 4, owner="trial")
    check(None)
    primary.unlink()
    check({"lr": 2})
    (tmp_path / "copy").write_bytes(fallback.read_bytes().replace(b"2}", b"5}"))
    (tmp_path / "copy").replace(fallback)
    check({"lr": 5})
    fallback.unlink()
    check(None)


@pytest.mark.parametrize("run_id", ["r" * 300, "é" * 150, "../../escape", "a/b", "..", "a\\b"])
def test_an_absent_or_unsafe_optional_manifest_cannot_hide_saved_evidence(tmp_path, monkeypatch, run_id):
    from pathlib import Path

    from tensorquill import mcp_server, mcp_summary

    path = tmp_path / "odd.evidence.json"
    evidence.write_evidence(evidence.build_evidence([_row(run_id, 0, 3, loss="nan")]), path)
    opened = Path.open

    def local(file, *args, **kwargs):
        assert file.parent == tmp_path
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", local)
    source = mcp_server.Source(path)
    for _ in range(2):
        found = mcp_summary.get_run_summary(source, {})
        assert found["scope"]["rank"] == 0
        assert found["incidents_sequence"]["matches_list_incidents"]
        assert found["incidents"][0]["step"] == 3


def test_a_whole_path_error_at_a_saved_manifest_is_not_treated_as_an_absent_component(tmp_path, monkeypatch):
    from pathlib import Path

    from tensorquill import manifest, mcp_server, mcp_source, mcp_summary

    path = tmp_path / "trial.evidence.json"
    evidence.write_evidence(evidence.build_evidence([_row("trial", 0, 3)]), path)
    deep = Path("/", *["d" * 200] * 30, "trial.run.json")
    monkeypatch.setattr(manifest, "local_manifest_path", lambda *args: deep)
    with pytest.raises(mcp_source.ToolError):
        mcp_summary.get_run_summary(mcp_server.Source(path), {})


@pytest.mark.parametrize("lost", [0, 1])
def test_a_verified_local_rank_remains_authoritative_when_a_peer_look_fails(tmp_path, monkeypatch, lost):
    from tensorquill import runs_find
    from test_runs_compare import hand_store

    hand_store(tmp_path, {"old": (None, [])})
    for rank in (0, 1):
        _write(tmp_path / f"old.rank{rank}.jsonl", [_row("old", rank, 13, loss="nan")])
    read = runs_find._membership_rows

    def incomplete(path):
        if path.name == f"old.rank{lost}.jsonl":
            raise PermissionError("lost")
        return read(path)

    monkeypatch.setattr(runs_find, "_membership_rows", incomplete)
    found = compare.open_run("old", tmp_path)
    assert found["evidence"]["run_state"]["state"] == "unhealthy"
    assert found["last_step"] == 13
    assert list_runs(tmp_path)[0]["source"] == "local"


@pytest.mark.parametrize("name,notice", [
    ("old.jsonl", None), ("old.jsonl", "old"), ("old.rank0.jsonl", None), ("old.rank0.jsonl", "other"),
])
def test_empty_local_candidates_keep_their_own_stop_identity_at_a_store_join(tmp_path, name, notice):
    from test_runs_compare import hand_store

    hand_store(tmp_path, {"old": (None, [])})
    path = tmp_path / name
    path.touch()
    if notice is not None:
        assert sink.write_stop_notice(path, run_id=notice, rank=0, attempt=FIRST, reason="sink_error", step=None)
    if notice == "old" or name == "old.rank0.jsonl" and notice is None:
        with pytest.raises(RunLookupError, match="no whole record"):
            compare.open_run("old", tmp_path)
    else:
        assert compare.open_run("old", tmp_path)["last_step"] == 59


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("restore_before_return", [False, True])
def test_a_manifest_arriving_during_a_summary_cannot_be_cached_after_it_leaves(
        tmp_path, monkeypatch, saved, restore_before_return):
    from tensorquill import evidence_report, mcp_server, mcp_summary

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("other", 0, 4)])
    if saved:
        doc = evidence.build_evidence(path)
        path = tmp_path / "saved.evidence.json"
        evidence.write_evidence(doc, path)
    manifest = tmp_path / "other.run.json"
    source = mcp_server.Source(path)
    method = "_read_sources" if saved else "_rank_file_report"
    report = getattr(evidence_report, method)

    def arrive(*args, **kwargs):
        manifest.write_text(json.dumps({"schema_version": 1, "run_id": "other", "config": {"lr": 2}}))
        result = report(*args, **kwargs)
        if restore_before_return:
            manifest.unlink()
        return result

    def read():
        reply = mcp_summary.get_run_summary(source, {"include_config": True})
        return reply["provenance"]["config"].get("value")

    with monkeypatch.context() as patch:
        patch.setattr(evidence_report, method, arrive)
        assert read() == {"lr": 2}
    if not restore_before_return:
        manifest.unlink()
    assert read() is None


@pytest.mark.parametrize("empty", [False, True])
def test_only_an_empty_capture_can_inherit_a_manifest_from_its_canonical_name(tmp_path, monkeypatch, empty):
    from tensorquill import mcp_server, mcp_summary
    from test_selected_run_report import _manifest_of

    path = tmp_path / "trial.rank0.jsonl"
    if empty:
        path.touch()
    else:
        row = _row("trial", 0, 4)
        del row["run_id"]
        _write(path, [row])
    _manifest_of(tmp_path, "trial", world=1)
    manifest = tmp_path / "trial.run.json"
    _coarse_clock(monkeypatch, manifest)
    source = mcp_server.Source(path)
    for name in ("same", "next"):
        manifest.write_bytes(manifest.read_bytes().replace(b"same", name.encode()))
        reply = mcp_summary.get_run_summary(source, {"include_provenance": True})
        value = reply["provenance"]["identity"]["name"].get("value")
        assert value == (name if empty else None)


@pytest.mark.parametrize("changed", ["notice", "capture", "saved"])
def test_a_summary_never_keeps_a_transient_read_under_the_original_files_stamp(tmp_path, monkeypatch, changed):
    from tensorquill import evidence_report, mcp_server, mcp_summary

    path = tmp_path / ("saved.evidence.json" if changed == "saved" else "trial.rank0.jsonl")

    def body(step):
        row = _row("trial", 0, step, loss="nan")
        document = evidence.build_evidence([row]) if changed == "saved" else row
        return json.dumps(document).encode().ljust(65536) + b"\n"

    original, replacement = body(3), body(4)
    path.write_bytes(original)
    _coarse_clock(monkeypatch, path)
    source = mcp_server.Source(path)
    method = "_read_sources" if changed == "saved" else "_rank_file_report"
    report = getattr(evidence_report, method)

    def transient(*args, **kwargs):
        if changed == "notice":
            sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason="sink_error", step=3)
        else:
            path.write_bytes(replacement)
        answer = report(*args, **kwargs)
        if changed == "notice":
            sink.stop_notice_path(path).unlink()
        else:
            path.write_bytes(original)
        return answer

    def read():
        reply = mcp_summary.get_run_summary(source, {})
        return reply["incidents"][0]["step"], bool(reply["progress"]["capture_stopped"])

    with monkeypatch.context() as patch:
        patch.setattr(evidence_report, method, transient)
        assert read() == ((3, True) if changed == "notice" else (4, False))
    assert read() == (3, False)


@pytest.mark.parametrize("form", ["plain", "gzip", "saved"])
@pytest.mark.parametrize("settled", [False, True])
def test_a_reverted_decode_cannot_own_the_next_evidence_or_history(tmp_path, monkeypatch, form, settled):
    from pathlib import Path

    from tensorquill import mcp_server, mcp_source, mcp_summary

    path = tmp_path / {"plain": "trial.rank0.jsonl", "gzip": "trial.rank0.jsonl.gz", "saved": "odd.evidence.json"}[form]

    def write(target, owner, step):
        row = _row(owner, 0, step, loss="nan")
        if form == "saved":
            evidence.write_evidence(evidence.build_evidence([row]), target)
        else:
            _write(target, [row])
        return target.read_bytes()

    original = write(path, "trial", 3)
    replacement = write(tmp_path / ("other-" + path.name), "other", 4)
    now = _coarse_clock(monkeypatch, path)
    if settled:
        now[0] += 2_000_000_000
    source = mcp_server.Source(path)

    def read():
        if form == "saved":
            return source.document(path)["run_id"]
        return source.capture_evidence(path, 0)["run_id"]

    def transient(original_read):
        def decode(file, *args, **kwargs):
            if file != path:
                return original_read(file, *args, **kwargs)
            path.write_bytes(replacement)
            try:
                return original_read(file, *args, **kwargs)
            finally:
                path.write_bytes(original)
        return decode

    with monkeypatch.context() as patch:
        if form == "saved":
            patch.setattr(Path, "read_text", transient(Path.read_text))
            patch.setattr(Path, "read_bytes", transient(Path.read_bytes))
        else:
            patch.setattr(mcp_source, "_load_counted", transient(mcp_source._load_counted))
        assert read() == "other"
    now[0] += 2_000_000_000
    assert read() == "trial"
    assert source.open(None)["evidence"]["run_id"] == "trial"
    if form != "saved":
        assert [r["step"] for r in source.rank_records(0, history=True)[0]] == [3]
    report = mcp_summary.get_run_summary(source, {})
    assert report["scope"]["run_id"] == "trial"
    assert [i["step"] for i in report["incidents"]] == [3]
    assert report["incidents_sequence"]["matches_list_incidents"]


@pytest.mark.parametrize("mode", ["writer", "peer", "fallback", "directory"])
def test_a_summary_never_keeps_a_temporary_single_writer_decision(tmp_path, monkeypatch, mode):
    from tensorquill import evidence_report, mcp_server, mcp_summary
    from test_selected_run_report import _manifest_of

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    _manifest_of(tmp_path, "trial", world=1)
    sibling = tmp_path / ("trial.rank1.jsonl" if mode == "peer" else "trial.rank0.4242.jsonl")
    _write(sibling, [_row("trial", int(mode == "peer"), 4)])
    hidden = tmp_path / "removed"
    source = mcp_server.Source(path)
    rank_file = evidence_report._rank_file_report

    def during(*args, **kwargs):
        if mode == "fallback":
            with monkeypatch.context() as patch:
                patch.setattr(sink, "writers_of", lambda path: [path])
                return rank_file(*args, **kwargs)
        sibling.rename(hidden)
        if mode == "directory":
            sibling.mkdir()
        try:
            return rank_file(*args, **kwargs)
        finally:
            if mode == "directory":
                sibling.rmdir()
            hidden.rename(sibling)

    def warned():
        scope = mcp_summary.get_run_summary(source, {})["scope"]
        if mode == "peer":
            return bool(scope["single_rank_disclaimer"])
        return (scope.get("writers") or {}).get("state") == "several"

    with monkeypatch.context() as patch:
        patch.setattr(evidence_report, "_rank_file_report", during)
        assert not warned()
    assert warned()


@pytest.mark.parametrize("temporary", [False, 0.0, -0.0])
@pytest.mark.parametrize("saved", [False, True])
def test_a_reverted_manifest_preserves_the_types_of_nested_values(tmp_path, monkeypatch, temporary, saved):
    from tensorquill import evidence_report, mcp_server, mcp_summary

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("other", 0, 4)])
    if saved:
        doc = evidence.build_evidence(path)
        path = tmp_path / "saved.evidence.json"
        evidence.write_evidence(doc, path)
    primary = tmp_path / "other.run.json"
    fallback = primary if saved else tmp_path / "trial.run.json"

    def write(file, value):
        file.write_text(json.dumps({"schema_version": 1, "run_id": "other",
                                    "config": {"group": {"flag": [value]}}}).ljust(512))

    write(fallback, 0)
    _coarse_clock(monkeypatch, fallback)
    source = mcp_server.Source(path)
    method = "_read_sources" if saved else "_rank_file_report"
    report = getattr(evidence_report, method)

    def transient(*args, **kwargs):
        write(primary, temporary)
        try:
            return report(*args, **kwargs)
        finally:
            if saved:
                write(primary, 0)
            else:
                primary.unlink()

    def flag():
        reply = mcp_summary.get_run_summary(source, {"include_config": True})
        return reply["provenance"]["config"]["value"]["group"]["flag"][0]

    with monkeypatch.context() as patch:
        patch.setattr(evidence_report, method, transient)
        assert type(flag()) is type(temporary)
    assert type(flag()) is int


@pytest.mark.parametrize("mode", ["primary", "notice", "unreadable"])
def test_a_disappearing_read_failure_is_not_a_durable_fallback(tmp_path, monkeypatch, mode):
    from pathlib import Path

    from tensorquill import mcp_server, mcp_summary

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("other", 0, 4)])
    for stem, value in (("trial", 1), ("other", 2)):
        (tmp_path / f"{stem}.run.json").write_text(json.dumps({"schema_version": 1, "run_id": "other",
                                                              "config": {"lr": value}}))
    target = tmp_path / "other.run.json"
    if mode == "notice":
        assert sink.write_stop_notice(path, run_id="other", rank=0, attempt=FIRST, reason="sink_error", step=4)
        target = sink.stop_notice_path(path)
    source = mcp_server.Source(path)

    def lost(reader):
        def read(file, *args, **kwargs):
            if file == target:
                if mode == "unreadable":
                    raise PermissionError("temporary")
                raise FileNotFoundError("missing")
            return reader(file, *args, **kwargs)
        return read

    def answer():
        reply = mcp_summary.get_run_summary(source, {"include_config": True})
        return reply["provenance"]["config"]["value"]["lr"], bool(reply["progress"]["capture_stopped"])

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", lost(Path.read_bytes))
        patch.setattr(Path, "read_text", lost(Path.read_text))
        assert answer() == ((2, False) if mode == "notice" else (1, False))
    assert answer() == (2, mode == "notice")


@pytest.mark.parametrize("key", ["last_step", "batch_pass_end"])
@pytest.mark.parametrize("other", [False, 0.0])
def test_a_typed_change_at_the_same_end_step_rechecks_batch_coverage(tmp_path, key, other):
    from tensorquill import mcp_server
    from test_batch_plan_rank import FLUSH, closed, mark, note, rows, write

    plan = FLUSH if key == "batch_pass_end" else {"microbatches": 1, "updates": 5}
    records = rows(plan, [note(n=1)])
    path = write(tmp_path / "r.rank0.jsonl", records)
    source = mcp_server.Source(path)

    def state(value):
        mark(path, closed(records, **{key: value}))
        return source.open(None)["evidence"]["run_state"]["state"]

    valid = "healthy" if key == "batch_pass_end" else "unhealthy"
    assert state(0) == valid
    assert state(other) == "degraded"
    assert state(0) == valid


def test_a_stop_notice_read_against_a_temporary_file_size_cannot_be_reused(tmp_path, monkeypatch):
    from tensorquill import mcp_server, mcp_summary

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason="sink_error", step=4)
    _coarse_clock(monkeypatch, path)
    original = path.read_bytes()
    source = mcp_server.Source(path)
    notice = sink._read_stop_notice

    def after_append(*args, **kwargs):
        path.write_bytes(original + b" ")
        try:
            return notice(*args, **kwargs)
        finally:
            path.write_bytes(original)

    def stopped():
        return bool(mcp_summary.get_run_summary(source, {})["progress"]["capture_stopped"])

    with monkeypatch.context() as patch:
        patch.setattr(sink, "_read_stop_notice", after_append)
        assert not stopped()
    assert stopped()


@pytest.mark.parametrize("transient", [True, 1.0])
def test_a_summary_cannot_keep_an_invalid_batch_size_equal_to_the_integer_one(tmp_path, monkeypatch, transient):
    from tensorquill import evidence_report, mcp_server, mcp_summary
    from test_batch_plan_rank import note, rows

    path = tmp_path / "r.rank0.jsonl"
    records = rows({"microbatches": 1, "updates": 5}, [note(n=1)])

    def write(size):
        records[0]["batch_units"]["groups"][0]["n"] = size
        path.write_text(json.dumps(records[0]).ljust(1024) + "\n")

    write(1)
    _coarse_clock(monkeypatch, path)
    source = mcp_server.Source(path)
    report = evidence_report._rank_file_report

    def changed(*args, **kwargs):
        write(transient)
        try:
            return report(*args, **kwargs)
        finally:
            write(1)

    def grouping():
        reply = mcp_summary.get_run_summary(source, {})
        return reply["data_and_batch"]["carried"]["batch_plan"]["categories"]["grouping"]["state"]

    with monkeypatch.context() as patch:
        patch.setattr(evidence_report, "_rank_file_report", changed)
        assert grouping() == "unavailable"
    assert grouping() == "matched"


@pytest.mark.parametrize("swap", ["rotate", "symlink"])
def test_a_reverted_link_or_rotation_does_not_move_the_next_attempts_steps(tmp_path, monkeypatch, swap):
    from tensorquill import mcp_server, mcp_source

    a = _write(tmp_path / "a.jsonl", [_row("trial", 0, 3)])
    b = _write(tmp_path / "b.jsonl", [_row("other", 0, 7)])
    path = tmp_path / "input.jsonl"
    if swap == "rotate":
        a.rename(path)
    else:
        path.symlink_to(a)
    now = _coarse_clock(monkeypatch, path)
    now[0] += 2_000_000_000
    source = mcp_server.Source(path)
    decode = mcp_source._load_counted

    def rotate(*args, **kwargs):
        if swap == "rotate":
            path.rename(a)
            b.rename(path)
        else:
            path.unlink()
            path.symlink_to(b)
        try:
            return decode(*args, **kwargs)
        finally:
            if swap == "rotate":
                path.rename(b)
                a.rename(path)
            else:
                path.unlink()
                path.symlink_to(a)

    def read():
        records = source.rank_records(0, history=True)[0]
        return [(row["run_id"], row["step"]) for row in records]

    with monkeypatch.context() as patch:
        patch.setattr(mcp_source, "_load_counted", rotate)
        assert read() == [("other", 7)]
    assert read() == [("trial", 3)]


def test_a_summary_discards_a_priority_list_built_during_a_temporary_decode(tmp_path, monkeypatch):
    from pathlib import Path

    from tensorquill import mcp_server, mcp_summary

    path = tmp_path / "trial.evidence.json"
    doc = evidence.build_evidence([_row("trial", 0, 4, loss="nan")])
    entry = doc["incidents"][0]
    doc["incidents"] = [{**entry, "step": step} for step in (5, 3, 4)]
    evidence.write_evidence(doc, path)
    source = mcp_server.Source(path)
    original = path.read_bytes()
    doc["incidents"] = [{**entry, "step": step} for step in (8, 6, 7)]
    replacement = json.dumps(doc).encode()
    _coarse_clock(monkeypatch, path)
    monkeypatch.setattr(mcp_summary, "LIMIT", 1)

    def moved(read):
        def transient(file, *args, **kwargs):
            if file != path:
                return read(file, *args, **kwargs)
            path.write_bytes(replacement)
            try:
                return read(file, *args, **kwargs)
            finally:
                path.write_bytes(original)
        return transient

    def sequence():
        entries, pagination, _ = mcp_summary._kept_sequence(source, None)
        assert pagination(1)["remaining"] == 2
        return [entry["step"] for entry in entries]

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", moved(Path.read_text))
        patch.setattr(Path, "read_bytes", moved(Path.read_bytes))
        assert sequence() == [6, 7, 8]
    assert sequence() == [3, 4, 5]


@pytest.mark.parametrize("form", ["plain", "gzip", "saved"])
def test_a_stable_summary_reuses_its_observed_sources_without_opening_them(tmp_path, monkeypatch, form):
    from pathlib import Path

    from tensorquill import mcp_server, mcp_summary
    from test_selected_run_report import _manifest_of

    path = tmp_path / {"plain": "trial.rank0.jsonl", "gzip": "trial.rank0.jsonl.gz", "saved": "saved.evidence.json"}[form]
    record = _row("trial", 0, 3, loss="nan")
    if form == "saved":
        evidence.write_evidence(evidence.build_evidence([record]), path)
    else:
        _write(path, [record])
        assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason="sink_error", step=3)
    _manifest_of(tmp_path, "trial", world=1)
    now = _coarse_clock(monkeypatch, path)
    now[0] += 2_000_000_000
    source = mcp_server.Source(path)
    first = mcp_summary.get_run_summary(source, {})
    assert first["incidents"][0]["step"] == 3
    if form != "saved":
        assert first["progress"]["capture_stopped"]
    monkeypatch.setattr(Path, "open", lambda path, *a, **kw: pytest.fail(f"reopened {path}"))
    assert mcp_summary.get_run_summary(source, {}) == first


def test_a_reverted_middle_page_cannot_hide_a_changed_priority_list(tmp_path, monkeypatch):
    from tensorquill import mcp_incidents, mcp_server, mcp_summary

    path = tmp_path / "trial.evidence.json"
    doc = evidence.build_evidence([_row("trial", 0, 4, loss="nan")])
    entry = doc["incidents"][0]

    def write(first):
        doc["incidents"] = [{**entry, "step": first + index} for index in (2, 0, 1)]
        evidence.write_evidence(doc, path)

    write(3)
    source = mcp_server.Source(path)
    monkeypatch.setattr(mcp_summary, "LIMIT", 1)
    list_page = mcp_incidents.list_incidents
    calls = 0

    def temporary(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls != 2:
            return list_page(*args, **kwargs)
        write(6)
        try:
            return list_page(*args, **kwargs)
        finally:
            write(3)

    def sequence():
        entries, _, changed = mcp_summary._kept_sequence(source, None)
        return [entry["step"] for entry in entries], changed

    with monkeypatch.context() as patch:
        patch.setattr(mcp_incidents, "list_incidents", temporary)
        assert sequence() == ([3, 7, 5], True)
    assert sequence() == ([3, 4, 5], False)


def test_a_report_of_changing_rank_settings_is_not_a_stable_snapshot(tmp_path, monkeypatch):
    from tensorquill import evidence_records, manifest, mcp_server, mcp_summary

    path = _write(tmp_path / "r.rank0.jsonl", [_row("r", 0, 3)])
    settings = manifest.rank_settings_path(path, "r", 0)
    source = mcp_server.Source(path)
    decode = evidence_records._load_counted

    def changed(*args, **kwargs):
        rows = decode(*args, **kwargs)
        if settings.exists():
            settings.unlink()
        else:
            settings.write_text("{}")
        return rows

    def snapshot():
        return mcp_summary.get_run_summary(source, {})["snapshot"]

    with monkeypatch.context() as patch:
        patch.setattr(evidence_records, "_load_counted", changed)
        assert snapshot()["changed_sources"] == [settings.name]
    assert snapshot()["changed_sources"] == []


@pytest.mark.parametrize("kind", ["plain", "gzip", "saved", "manifest", "notice"])
@pytest.mark.parametrize("change", ["link", "rewrite"])
def test_a_settled_path_cannot_keep_bytes_observed_from_a_temporary_descriptor(
        tmp_path, monkeypatch, kind, change):
    from contextlib import contextmanager
    from pathlib import Path

    from tensorquill import mcp_server, mcp_summary

    path = tmp_path / {"gzip": "trial.rank0.jsonl.gz", "saved": "saved.evidence.json"}.get(kind, "trial.rank0.jsonl")
    target = path
    if kind == "saved":
        evidence.write_evidence(evidence.build_evidence([_row("trial", 0, 3)]), path)
    else:
        _write(path, [_row("trial", 0, 3)])
    if kind == "manifest":
        target = tmp_path / "trial.run.json"
        target.write_text(json.dumps({"schema_version": 1, "run_id": "trial", "config": {"lr": 1}}))
    elif kind == "notice":
        assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason="sink_error", step=3)
        target = sink.stop_notice_path(path)
    original = target.read_bytes()
    held, other = tmp_path / "held", tmp_path / "other"
    if kind == "gzip":
        replacement = _write(tmp_path / "alternate.jsonl.gz", [_row("other", 0, 3)]).read_bytes()
    elif kind == "manifest":
        replacement = original.replace(b'"lr": 1', b'"lr": 2')
    else:
        replacement = original.replace(b"trial", b"other")
    other.write_bytes(replacement)
    if change == "link":
        target.rename(held)
        target.symlink_to(held)
    version = target.stat()
    monkeypatch.setattr(sink, "_read_clock_ns", lambda: version.st_ctime_ns + 2_000_000_000)
    stat, opened = os.stat, Path.open

    @contextmanager
    def temporary():
        if change == "link":
            target.unlink()
            target.symlink_to(other)
        else:
            with opened(target, "wb") as stream:
                stream.write(replacement)
            os.utime(target, ns=(version.st_atime_ns, version.st_mtime_ns + 5_000_000_000))
        try:
            with opened(target, "rb") as stream:
                yield stream
        finally:
            if change == "link":
                target.unlink()
                target.symlink_to(held)
            else:
                with opened(target, "wb") as stream:
                    stream.write(original)

    def rotated(file, mode="r", *args, **kwargs):
        if file == target and mode == "rb":
            return temporary()
        return opened(file, mode, *args, **kwargs)

    def value(source):
        if kind == "manifest":
            reply = mcp_summary.get_run_summary(source, {"include_config": True})
            return reply["provenance"]["config"]["value"]["lr"]
        if kind == "notice":
            return bool(mcp_summary.get_run_summary(source, {})["progress"]["capture_stopped"])
        return source.open(None)["evidence"]["run_id"]

    if change == "rewrite":
        monkeypatch.setattr(os, "stat", lambda file, *a, **kw: version if file == target else stat(file, *a, **kw))
    source = mcp_server.Source(path)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", rotated)
        assert value(source) == {"notice": False, "manifest": 2}.get(kind, "other")
    assert value(source) == value(mcp_server.Source(path)) == {"notice": True, "manifest": 1}.get(kind, "trial")


@pytest.mark.parametrize("settled", [False, True])
@pytest.mark.parametrize("change", ["foreign", "same", "gzip", "missing", "writer", "notice", "manifest"])
def test_a_folder_watch_rechecks_the_inputs_used_during_a_reverted_look(tmp_path, monkeypatch, change, settled):
    from tensorquill import evidence_all_ranks, evidence_watch
    from test_selected_run_report import _manifest_of

    folder = tmp_path / "training"
    folder.mkdir()
    suffix = ".jsonl.gz" if change == "gzip" else ".jsonl"
    path = _write(folder / ("trial.rank0" + suffix), [_row("trial", 0, 4)])
    peer = _write(folder / "trial.rank1.jsonl", [_row("trial", 1, 4)])
    _manifest_of(folder, "trial", world=2)
    manifest = folder / "trial.run.json"
    if change == "notice":
        assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason="sink_error", step=4)
    target = {"missing": peer, "manifest": manifest, "notice": sink.stop_notice_path(path)}.get(change, path)
    original = target.read_bytes()
    if change == "manifest":
        temporary = original.replace(b"same", b"next")
    elif change in ("same", "gzip"):
        temporary = _write(tmp_path / ("other" + suffix), [_row("trial", 0, 8, loss="nan")]).read_bytes()
    else:
        temporary = original.replace(b"trial", b"other")
    now = _coarse_clock(monkeypatch, target)
    if settled:
        now[0] += 2_000_000_000
    view = evidence_all_ranks._records_view
    calls = 0
    held = tmp_path / "away"
    writer = folder / "trial.rank0.4242.jsonl"

    def changed(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls != 1:
            return view(*args, **kwargs)
        if change == "writer":
            writer.write_bytes(original)
        elif change == "missing":
            target.rename(held)
        else:
            target.write_bytes(temporary)
        try:
            return view(*args, **kwargs)
        finally:
            if change == "writer":
                writer.unlink()
            elif change == "missing":
                held.rename(target)
            else:
                target.write_bytes(original)

    def facts(report):
        return (report["ranks_by_state"], report.get("ranks_with_incidents"),
                report.get("capture_stopped_ranks"), report["run"]["name"])

    expected = facts(view(folder))
    updates = []
    monkeypatch.setattr(evidence_all_ranks, "_records_view", changed)
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=4, interval=0,
                                   on_update=lambda report, _: updates.append(facts(report)))
    assert updates[0] != expected
    assert updates[-1] == expected
    assert calls == 2


@pytest.mark.parametrize("change", ["plain", "gzip", "notice"])
def test_a_watched_restart_rechecks_a_reverted_member_before_skipping_a_poll(tmp_path, monkeypatch, change):
    from pathlib import Path

    from tensorquill import evidence_records, evidence_watch

    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    extra = _write(tmp_path / ("zzz.jsonl.gz" if change == "gzip" else "zzz.jsonl"), [_row("trial", 0, 8, SECOND)])
    if change == "notice":
        assert sink.write_stop_notice(extra, run_id="trial", rank=0, attempt=SECOND, reason="sink_error", step=8)
    target = sink.stop_notice_path(extra) if change == "notice" else extra
    _coarse_clock(monkeypatch, target)
    temporary = json.dumps(_row("trial", 0, 9, SECOND)).encode() + b"\n"
    if change == "gzip":
        temporary = sink.gzip_member(temporary)
    original = target.read_bytes()
    changed = False
    observed = []

    def transient(reader):
        def moved(path, *args, **kwargs):
            nonlocal changed
            if path != target or changed:
                return reader(path, *args, **kwargs)
            changed = True
            target.write_bytes(original.replace(b"trial", b"other") if change == "notice" else temporary)
            try:
                return reader(path, *args, **kwargs)
            finally:
                target.write_bytes(original)
        return moved

    watch = evidence_watch.watch

    def refresh(*args, **kwargs):
        def save(doc, _):
            observed.append((doc["training_loss"]["last"]["step"], doc["run_end"]["state"]))

        if change == "notice":
            monkeypatch.setattr(Path, "read_text", transient(Path.read_text))
            monkeypatch.setattr(Path, "read_bytes", transient(Path.read_bytes))
        else:
            monkeypatch.setattr(evidence_records, "_load_counted", transient(evidence_records._load_counted))
        return watch(*args, **{**kwargs, "polls": 4, "on_update": save})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "0", "--watch", "--interval", "0",
                                     "-o", str(tmp_path / "seen.json")])
    evidence.main()
    assert observed == [((8 if change == "notice" else 9), "not_closed"),
                        (8, "capture_stopped" if change == "notice" else "not_closed")]


def test_a_watched_stop_notice_keeps_the_latest_reason_at_the_same_step(tmp_path):
    from tensorquill import evidence_watch

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])

    def stop(reason):
        assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason=reason, step=4)

    reasons = []

    def save(report, _):
        reasons.append(report["run_end"]["reason"])
        if len(reasons) == 1:
            stop("worker_failed")

    stop("sink_error")
    evidence_watch.watch(path, tmp_path / "observed.json", interval=0, polls=3, on_update=save)
    assert reasons == ["sink_error", "worker_failed"]


@pytest.mark.parametrize("resumed", [False, True])
def test_a_watched_rank_tracks_its_selected_manifest_even_without_growth(tmp_path, monkeypatch, resumed):
    from tensorquill import evidence_watch
    from test_selected_run_report import _manifest_of

    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    if resumed:
        _write(tmp_path / "zzz.jsonl", [_row("trial", 0, 8, SECOND)])
    _manifest_of(tmp_path, "trial", world=1)
    manifest = tmp_path / "trial.run.json"
    _coarse_clock(monkeypatch, manifest)
    names = []
    watch = evidence_watch.watch

    def save(doc, _):
        names.append(doc["run"]["name"])
        if len(names) == 1:
            manifest.write_bytes(manifest.read_bytes().replace(b"same", b"next"))

    def refresh(*args, **kwargs):
        return watch(*args, **{**kwargs, "polls": 4, "on_update": save})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "0", "--watch", "--interval", "0",
                                     "-o", str(tmp_path / "seen.json")])
    evidence.main()
    assert names == ["same", "next"]


@pytest.mark.parametrize("mode", ["named", "bare", "collision"])
@pytest.mark.parametrize("restore", ["during", "after", "settled"])
def test_a_temporary_change_in_an_unselected_candidate_cannot_pin_the_wrong_view(tmp_path, monkeypatch, mode, restore):
    from tensorquill import evidence_all_ranks, evidence_report_runs, evidence_watch

    folder = tmp_path / "training"
    folder.mkdir()
    target = _write(folder / ("restart.jsonl" if mode == "bare" else "trial.rank0.jsonl"),
                    [_row("trial", 0, 4, SECOND)])
    peer = "trial" if mode == "collision" else "other"
    _write(folder / f"{peer}.rank1.jsonl", [_row(peer, 1, 5, FIRST)])
    original = target.read_bytes()
    temporary = _write(tmp_path / "alternate.jsonl", [_row("trial", int(mode == "collision"), 4, FIRST - 5000)])
    now = _coarse_clock(monkeypatch, target)
    discover = evidence_report_runs._reader_runs
    selections = 0

    def count(*args, **kwargs):
        nonlocal selections
        selections += 1
        return discover(*args, **kwargs)

    view = evidence_all_ranks._records_view
    calls = 0

    def changed(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            return view(*args, **kwargs)
        target.write_bytes(temporary.read_bytes())
        try:
            return view(*args, **kwargs)
        finally:
            if restore == "during":
                target.write_bytes(original)

    def save(info, _):
        seen.append((info["run_id"], info["ranks_by_state"]))
        if len(seen) == 1 and restore != "during":
            target.write_bytes(original)
            if restore == "settled":
                now[0] += 2_000_000_000

    seen = []
    monkeypatch.setattr(evidence_report_runs, "_reader_runs", count)
    monkeypatch.setattr(evidence_all_ranks, "_records_view", changed)
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", interval=0, polls=4, on_update=save)
    assert seen[0] == (("trial", {"rank_collision": [1]}) if mode == "collision" else ("other", {"current": [1]}))
    assert seen[-1] == ("trial", {"current": [0, 1] if mode == "collision" else [0]})
    assert calls == 2
    assert selections <= (2 if restore == "settled" else 4)


def test_a_rank_watch_adopts_a_new_restart_once_then_skips_the_unchanged_poll(tmp_path, monkeypatch):
    from tensorquill import evidence_watch

    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    watch = evidence_watch.watch
    steps = []

    def save(doc, _):
        steps.append(doc["training_loss"]["last"]["step"])
        if len(steps) == 1:
            _write(tmp_path / "zzz.jsonl", [_row("trial", 0, 8, SECOND)])

    def refresh(*args, **kwargs):
        return watch(*args, **{**kwargs, "polls": 5, "on_update": save})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "0", "--watch", "--interval", "0",
                                     "-o", str(tmp_path / "seen.json")])
    evidence.main()
    assert steps == [4, 8]


@pytest.mark.parametrize("kind", ["closed", "capture_stopped"])
@pytest.mark.parametrize("field,foreign", [("run_id", "other"), ("rank", 1), ("rank", False)])
@pytest.mark.parametrize("selected", [None, 0])
def test_a_direct_watch_rechecks_the_identity_of_an_otherwise_unchanged_marker(
        tmp_path, monkeypatch, kind, field, foreign, selected):
    from tensorquill import evidence_watch

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    if kind == "closed":
        assert sink.write_end_marker(path, run_id="trial", rank=0, attempt=FIRST, last_step=4)
        marker = sink.end_marker_path(path)
    else:
        assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=FIRST, reason="sink_error", step=4)
        marker = sink.stop_notice_path(path)
    own = marker.read_bytes()
    changed = json.dumps({**json.loads(own), field: foreign}).encode()
    writes = iter((changed, own, own))
    seen = []

    def between(_):
        marker.write_bytes(next(writes))

    monkeypatch.setattr(evidence_watch.time, "sleep", between)
    evidence_watch.watch(path, tmp_path / "seen.json", polls=4, rank=selected, interval=0,
                         on_update=lambda doc, _: seen.append(doc["run_end"]["state"]))
    assert seen == [kind, "not_closed", kind]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("losses", [1, 2])
def test_a_failed_initial_run_lookup_cannot_pin_an_alias_in_the_folder_watch(tmp_path, monkeypatch, suffix, losses):
    from tensorquill import evidence_all_ranks, evidence_watch, runs_find
    from test_selected_run_report import _refuse_reading

    folder = tmp_path / "logs"
    folder.mkdir()
    target = _write(folder / ("restart" + suffix), [_row("trial", 0, 4)])
    first = runs_find._first_record
    view = evidence_all_ranks._records_view
    observed = []
    lookups = calls = 0

    def fail(path, *args, **kwargs):
        nonlocal lookups
        if not calls or path != target or lookups >= losses:
            return first(path, *args, **kwargs)
        lookups += 1
        with monkeypatch.context() as patch:
            _refuse_reading(patch, target.name)
            return first(path, *args, **kwargs)

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return view(*args, **kwargs)

    def save(doc, _):
        observed.append((doc["run_id"], doc["ranks_by_state"]))

    monkeypatch.setattr(runs_find, "_first_record", fail)
    monkeypatch.setattr(evidence_all_ranks, "_records_view", count)
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", interval=0, polls=5, on_update=save)
    assert observed[0] == ("restart", {"other_run_id": [0]})
    assert observed[-1] == ("trial", {"current": [0]})
    assert 2 <= calls <= losses + 1


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("look", ["older", "repeated", "unreadable"])
def test_a_rank_watch_cannot_keep_a_projection_from_an_earlier_file_handle(tmp_path, monkeypatch, suffix, look):
    from pathlib import Path

    from tensorquill import evidence_report_runs, evidence_watch

    folder = tmp_path / "logs"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    peer = folder / ("trial.rank1" + suffix)
    old = _write(tmp_path / ("old" + suffix), [_row("trial", 1, 4)])
    recorded = evidence_report_runs._recorded
    opened = Path.open
    changed = 0
    observed = []

    def other(file, *args, **kwargs):
        if file == peer:
            if look == "unreadable":
                raise PermissionError("temporary")
            file = old
        return opened(file, *args, **kwargs)

    def previous(file, *args, **kwargs):
        nonlocal changed
        if file != peer or changed >= (2 if look == "repeated" else 1):
            return recorded(file, *args, **kwargs)
        changed += 1
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", other)
            return recorded(file, *args, **kwargs)

    def save(doc, _):
        observed.append(doc["training_loss"]["last"]["step"])
        if len(observed) == 1:
            _write(peer, [_row("trial", 1, 4), _row("trial", 0, 99, SECOND)])

    watch = evidence_watch.watch

    def refresh(*args, **kwargs):
        monkeypatch.setattr(evidence_report_runs, "_recorded", previous)
        return watch(*args, **{**kwargs, "polls": 5, "on_update": save})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(folder), "--rank", "0", "--watch", "--interval", "0",
                                     "-o", str(tmp_path / "seen.json")])
    if look == "unreadable":
        with pytest.raises(SystemExit) as error:
            evidence.main()
        assert error.value.code == 2
        assert observed == [4]
    else:
        evidence.main()
        assert observed == [4, 99]


@pytest.mark.parametrize("reader", ["head", "tail"])
def test_a_fallback_after_lost_discovery_is_retried_even_when_the_same_lookup_fails_again(
        tmp_path, monkeypatch, reader):
    from tensorquill import evidence_all_ranks, evidence_report_runs, evidence_watch, runs_find
    from test_selected_run_report import _refuse_reading

    folder = tmp_path / "logs"
    folder.mkdir()
    other = "trial" if reader == "head" else "other"
    target = _write(folder / "trial.rank0.jsonl", [_row("trial", int(reader == "head"), 4, SECOND)])
    _write(folder / f"{other}.rank1.jsonl", [_row(other, 1, 5, FIRST)])
    os.utime(target, (10, 10))
    module, name = (evidence_report_runs, "_named_owner") if reader == "head" else (runs_find, "_last_attempts")
    read = getattr(module, name)
    view = evidence_all_ranks._records_view
    calls = losses = 0
    seen = []

    def missing(path, *args, **kwargs):
        nonlocal losses
        if path != target or not calls or losses >= 2:
            return read(path, *args, **kwargs)
        losses += 1
        with monkeypatch.context() as patch:
            _refuse_reading(patch, target.name)
            return read(path, *args, **kwargs)

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return view(*args, **kwargs)

    def save(doc, _):
        seen.append((doc["run_id"], doc["ranks_by_state"]))

    monkeypatch.setattr(module, name, missing)
    monkeypatch.setattr(evidence_all_ranks, "_records_view", count)
    evidence_watch.watch_all_ranks(folder, tmp_path / "out.json", polls=5, interval=0, on_update=save)
    expected = {"rank_collision": [1]} if reader == "head" else {"current": [0]}
    assert seen[-1] == ("trial", expected)
    assert 2 <= calls <= 3


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("primary", [True, False])
@pytest.mark.parametrize("failure", [False, True])
def test_a_direct_watch_applies_the_same_writer_warning_when_a_peer_joins_and_leaves(
        tmp_path, monkeypatch, suffix, primary, failure):
    from tensorquill import evidence_watch

    first = tmp_path / ("trial.rank0" + suffix)
    second = tmp_path / ("trial.rank0.42" + suffix)
    path, peer = (first, second) if primary else (second, first)
    _write(path, [_row("trial", 0, 4, **({"loss": "nan"} if failure else {}))])
    _write(peer, [_row("trial", 0, 8)])
    _write(tmp_path / ("trial.rank1" + suffix), [_row("trial", 1, 3)])
    held = tmp_path / "removed"
    seen = []
    polls = 0

    def between(_):
        nonlocal polls
        polls += 1
        if polls == 1:
            peer.rename(held)
        elif polls == 2:
            held.rename(peer)

    def facts(doc):
        state = doc["run_state"]
        return (state["state"], [r["code"] for r in state["reasons"]].count("several_writers"),
                (doc.get("writers") or {}).get("files"))

    def save(doc, output):
        assert facts(doc) == facts(json.loads(output.read_bytes())) == facts(evidence.build_evidence(path))
        seen.append(facts(doc))

    monkeypatch.setattr(evidence_watch.time, "sleep", between)
    evidence_watch.watch(path, tmp_path / "seen.json", polls=4, interval=0, on_update=save)
    warned = ("unhealthy" if failure else "unknown", 1, [first.name, second.name])
    assert seen == [warned, ("unhealthy" if failure else "healthy", 0, None), warned]


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("peer", [False, True])
def test_a_direct_watch_retries_an_unavailable_writer_listing_without_losing_the_records(
        tmp_path, monkeypatch, failure, peer):
    from tensorquill import evidence_watch

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4, **({"loss": "nan"} if failure else {}))])
    if peer:
        _write(tmp_path / "trial.rank0.42.jsonl", [_row("trial", 0, 8)])
    scan = os.scandir
    denied = True
    observed = []

    def unavailable(folder):
        if denied and str(folder) == str(tmp_path):
            raise PermissionError("private error")
        return scan(folder)

    def between(_):
        nonlocal denied
        denied = False

    def save(doc, output):
        assert "private error" not in output.read_text()
        state = doc["run_state"]
        codes = [r["code"] for r in state["reasons"]]
        observed.append((state["state"], "not_read" in codes, "several_writers" in codes,
                         doc["training_loss"]["last"]["step"]))

    monkeypatch.setattr(os, "scandir", unavailable)
    monkeypatch.setattr(evidence_watch.time, "sleep", between)
    assert evidence.build_evidence(path)["run_id"] == "trial"
    evidence_watch.watch(path, tmp_path / "seen.json", polls=3, interval=0, on_update=save)
    restored = "unhealthy" if failure else "unknown" if peer else "healthy"
    assert observed == [("unhealthy" if failure else "unknown", True, False, 4), (restored, False, peer, 4)]


def test_a_temporary_scan_cannot_cache_an_earlier_files_prefix_as_the_current_ranks(tmp_path, monkeypatch):
    from pathlib import Path

    from tensorquill import runs_scan

    folder = tmp_path / "logs"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 4)])

    def history(path, rank):
        return _write(path, [*[_row("trial", 1, n) for n in range(4)], _row("trial", rank, 99, SECOND),
                             *[_row("trial", 1, n, SECOND) for n in range(100, 110)]])

    peer = history(folder / "trial.rank1.jsonl", 0)
    earlier = history(tmp_path / "earlier.jsonl", 1)
    monkeypatch.setattr(runs_scan, "_TAIL_BYTES", 512)
    now = _coarse_clock(monkeypatch, peer)
    now[0] += 2_000_000_000
    opened = Path.open
    scan = runs_scan._scan_file

    def earlier_handle(file, *args, **kwargs):
        return opened(earlier if file == peer else file, *args, **kwargs)

    def moved(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", earlier_handle)
            return scan(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(runs_scan, "_scan_file", moved)
        assert compare.open_run("trial", folder, rank=0)["last_step"] == 4
    assert compare.open_run("trial", folder, rank=0)["last_step"] == 99


@pytest.mark.parametrize("reader", ["notice", "size"])
def test_a_missing_discovery_input_cannot_make_an_independent_read_authoritative(tmp_path, monkeypatch, reader):
    from pathlib import Path

    from tensorquill import evidence_all_ranks, evidence_watch, runs_find
    from test_selected_run_report import _refuse_reading

    folder = tmp_path / "logs"
    folder.mkdir()
    if reader == "notice":
        file = folder / "restart.jsonl"
        file.touch()
        assert sink.write_stop_notice(file, run_id="trial", rank=0, attempt=SECOND, reason="sink_error", step=None)
    else:
        file = _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 4, SECOND)])
        _write(folder / "other.rank1.jsonl", [_row("other", 1, 4, FIRST)])
        os.utime(file, (10, 10))
    expected = evidence_all_ranks._records_view(folder)
    method = "_local_runs" if reader == "notice" else "_last_attempts"
    read = getattr(runs_find, method)
    view = evidence_all_ranks._records_view
    calls = losses = 0
    seen = []

    def unavailable(*args, **kwargs):
        raise PermissionError("temporary")

    def changed(path, *args, **kwargs):
        nonlocal losses
        if not calls or losses >= 2 or reader == "size" and path != file:
            return read(path, *args, **kwargs)
        losses += 1
        with monkeypatch.context() as patch:
            if reader == "notice":
                _refuse_reading(patch, sink.stop_notice_path(file).name)
            else:
                patch.setattr(Path, "stat", unavailable)
            return read(path, *args, **kwargs)

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return view(*args, **kwargs)

    monkeypatch.setattr(runs_find, method, changed)
    monkeypatch.setattr(evidence_all_ranks, "_records_view", count)
    evidence_watch.watch_all_ranks(folder, tmp_path / "out.json", polls=5, interval=0,
                                   on_update=lambda doc, _: seen.append((doc["run_id"], doc["ranks_by_state"])))
    assert seen[-1] == ("trial", expected["ranks_by_state"])
    assert calls <= 3


def test_a_reassigned_watch_ignores_another_writer_of_the_original_rank(tmp_path, monkeypatch):
    from tensorquill import evidence_watch

    _write(tmp_path / "x.rank0.jsonl", [_row("x", 0, 2)])
    _write(tmp_path / "x.rank0.111.jsonl", [_row("x", 0, 3)])
    _write(tmp_path / "x.rank0.222.jsonl", [_row("y", 1, 5, SECOND)])
    observed = []
    watch = evidence_watch.watch

    def save(doc, _):
        observed.append((doc["run_id"], doc["rank"], doc["run_state"]["state"], doc.get("writers")))
        if len(observed) == 1:
            _write(tmp_path / "x.rank0.333.jsonl", [_row("x", 0, 4)])

    def refresh(*args, **kwargs):
        return watch(*args, **{**kwargs, "polls": 4, "on_update": save})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "1", "--watch", "--interval", "0",
                                     "-o", str(tmp_path / "seen.json")])
    evidence.main()
    assert observed == [("y", 1, "healthy", None)]


@pytest.mark.parametrize("appears", [False, True])
def test_a_writer_arriving_or_leaving_while_judging_is_observed_once_on_the_next_poll(tmp_path, monkeypatch, appears):
    from tensorquill import evidence_rank, evidence_watch

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    peer = tmp_path / "trial.rank0.42.jsonl"
    if not appears:
        peer.write_bytes(b"{")
    judged = evidence_rank._build_evidence
    calls = 0
    observed = []

    def moved(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            if appears:
                peer.write_bytes(b"{")
            else:
                peer.unlink()
        return judged(*args, **kwargs)

    def save(doc, _):
        observed.append((bool(doc.get("writers")), doc["run_state"]["state"]))

    monkeypatch.setattr(evidence_rank, "_build_evidence", moved)
    evidence_watch.watch(path, tmp_path / "seen.json", interval=0, polls=4, on_update=save)
    states = [(False, "healthy"), (True, "unknown")]
    assert observed == (states if appears else states[::-1])
    assert calls == 2


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("settled", [False, True])
def test_a_rank_watch_refreshes_shared_membership_without_losing_a_primary_append(
        tmp_path, monkeypatch, prefix, settled):
    from tensorquill import evidence_report_runs, evidence_watch, runs_scan

    folder = tmp_path / "logs"
    folder.mkdir()
    primary = _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    peer = folder / "trial.rank1.jsonl"
    if prefix:
        monkeypatch.setattr(runs_scan, "_TAIL_BYTES", 512)

    def history(path, rank):
        return _write(path, [_row("trial", 1, 4), _row("trial", rank, 99, SECOND),
                             *[_row("trial", 1, n, SECOND) for n in range(100, 110)]]).read_bytes()

    saved = history(tmp_path / "shared.jsonl", 0)
    temporary = history(tmp_path / "peer.jsonl", 1)
    assert len(saved) == len(temporary)
    observed = []
    sleeps = 0
    recorded = evidence_report_runs._recorded
    watch = evidence_watch.watch

    def change(file, *args, **kwargs):
        if file == peer and sleeps in (1, 2):
            peer.write_bytes(temporary)
        return recorded(file, *args, **kwargs)

    def between(_):
        nonlocal sleeps, now
        sleeps += 1
        if sleeps == 1:
            peer.write_bytes(saved)
            now = _coarse_clock(monkeypatch, peer)
        elif sleeps == 2:
            peer.write_bytes(saved)
            _write(primary, [_row("trial", 0, 5)])
        elif sleeps == 3:
            peer.write_bytes(saved)
            if settled:
                now[0] += 2_000_000_000

    def save(doc, _):
        observed.append(doc["training_loss"]["last"]["step"])

    def refresh(*args, **kwargs):
        monkeypatch.setattr(evidence_report_runs, "_recorded", change)
        monkeypatch.setattr(evidence_watch.time, "sleep", between)
        return watch(*args, **{**kwargs, "polls": 6, "on_update": save})

    now = None
    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(folder), "--rank", "0", "--watch", "--interval", "0",
                                     "-o", str(tmp_path / "seen.json")])
    evidence.main()
    assert observed == [4, 5, 99]


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("problem", ["entry", "partial", "link", "other"])
def test_an_incomplete_listing_preserves_the_writers_already_known(tmp_path, monkeypatch, problem, failure):
    from contextlib import contextmanager

    from tensorquill import evidence_watch, mcp_source

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4, **({"loss": "nan"} if failure else {}))])
    peer = _write(tmp_path / "trial.rank0.42.jsonl", [_row("trial", 0, 5)])
    bad = tmp_path / ("trial.rank1.1.jsonl" if problem == "other" else "trial.rank0.1.jsonl")
    if problem == "link":
        bad.symlink_to(bad.name)
    scan = os.scandir
    denied = True
    observed = []

    class Unavailable:
        name = bad.name

        def is_file(self):
            raise PermissionError("temporary")

    def entries(existing):
        if problem in ("entry", "other"):
            yield Unavailable()
        yield from existing
        if problem == "partial":
            raise PermissionError("temporary")

    @contextmanager
    def partial(folder):
        with scan(folder) as existing:
            yield entries(existing) if denied and str(folder) == str(tmp_path) else existing

    def available(_):
        nonlocal denied
        if denied and problem == "link":
            bad.unlink()
        denied = False

    def check(doc):
        reasons = [reason["code"] for reason in doc["run_state"]["reasons"]]
        assert doc["run_state"]["state"] == ("unhealthy" if failure else "unknown")
        assert reasons.count("several_writers") == 1
        assert doc["writers"]["files"] == [path.name, peer.name]
        return "not_read" in reasons

    monkeypatch.setattr(os, "scandir", partial)
    monkeypatch.setattr(evidence_watch.time, "sleep", available)
    assert sink.writers_of(path) == [path, peer]
    check(evidence.build_evidence(path))
    check(mcp_source.Source(path).capture_evidence(path, 0))
    evidence_watch.watch(path, tmp_path / "seen.json", polls=3, interval=0,
                         on_update=lambda doc, _: observed.append(check(doc)))
    assert observed == ([False] if problem == "other" else [True, False])


def test_a_partial_listing_orders_a_selected_pid_with_its_confirmed_writers(tmp_path, monkeypatch):
    from contextlib import contextmanager

    primary = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 1)])
    selected = _write(tmp_path / "trial.rank0.12.jsonl", [_row("trial", 0, 1)])
    later = _write(tmp_path / "trial.rank0.100.jsonl", [_row("trial", 0, 1)])
    scan = os.scandir

    def before_failure():
        with scan(tmp_path) as entries:
            yield from (entry for entry in entries if entry.name != selected.name)
        raise PermissionError

    @contextmanager
    def partial(_):
        yield before_failure()

    monkeypatch.setattr(os, "scandir", partial)
    assert sink.writers_of(selected) == [primary, selected, later]


@pytest.mark.parametrize("unrelated", [False, True])
def test_a_rank_watch_appending_only_to_its_primary_keeps_the_cursor(tmp_path, monkeypatch, unrelated):
    from tensorquill import evidence_report_runs, evidence_watch

    path = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    _coarse_clock(monkeypatch, path)
    if unrelated:
        bad = tmp_path / "peer.rank0.1.jsonl"
        bad.symlink_to(bad.name)
    watch = evidence_watch.watch
    recorded = evidence_report_runs._recorded
    scans = []
    observed = []

    def count(file, *args, **kwargs):
        scans.append(file)
        return recorded(file, *args, **kwargs)

    def save(doc, _):
        observed.append(doc["training_loss"]["last"]["step"])
        _write(path, [_row("trial", 0, 4 + len(observed))])

    def refresh(*args, **kwargs):
        monkeypatch.setattr(evidence_report_runs, "_recorded", count)
        return watch(*args, **{**kwargs, "polls": 4, "on_update": save})

    monkeypatch.setattr(evidence_watch, "watch", refresh)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(tmp_path), "--rank", "0", "--watch", "--interval", "0",
                                     "-o", str(tmp_path / "seen.json")])
    evidence.main()
    assert observed == [4, 5, 6, 7]
    assert scans == [path]


@pytest.mark.parametrize("broken", ["trial.rank0.1.jsonl", "unrelated.txt"])
def test_an_uninspectable_entry_does_not_hide_a_collision_from_folder_readers(tmp_path, broken):
    from tensorquill import evidence_report, evidence_watch, mcp_source, mcp_summary

    folder = tmp_path / "logs"
    folder.mkdir()
    path = _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    peer = _write(folder / "trial.rank0.42.jsonl", [_row("trial", 0, 5)])
    bad = folder / broken
    bad.symlink_to(bad.name)
    report, _ = evidence_report._rank_file_report(path, generated_at_utc="2026-12-29T00:00:00Z")
    summary = mcp_summary.get_run_summary(mcp_source.Source(path), {})
    for document in report, summary:
        assert document["scope"]["writers"]["files"] == [path.name, peer.name]
    with pytest.raises(RunLookupError, match="two processes"):
        compare.open_run(path)
    assert evidence.all_ranks_evidence(folder)["ranks_by_state"] == {"rank_collision": [0]}
    seen = []

    def save(doc, _):
        seen.append(doc["ranks_by_state"])
        if len(seen) == 1:
            bad.unlink()
            peer.unlink()

    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", interval=0, polls=3, on_update=save)
    assert seen == [{"rank_collision": [0]}, {"current": [0]}]


def test_an_unresolved_writer_candidate_keeps_the_folder_uncertain_until_recovery(tmp_path):
    from tensorquill import evidence_watch

    folder = tmp_path / "logs"
    folder.mkdir()
    path = _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    bad = folder / "trial.rank0.1.jsonl"
    bad.symlink_to(bad.name)
    assert sink.writers_of(path) == [path]
    assert evidence.build_evidence(path)["run_state"]["state"] == "healthy"
    seen = []

    def save(doc, _):
        seen.append((doc["ranks_by_state"], doc["run_state"]["state"]))
        if len(seen) == 1:
            bad.unlink()

    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=3, interval=0, on_update=save)
    assert seen == [({"current": [0]}, "unknown"), ({"current": [0]}, "healthy")]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_failed_file_check_preserves_confirmed_competing_writers(tmp_path, monkeypatch, suffix):
    from pathlib import Path

    from tensorquill import evidence_report_runs, evidence_watch

    folder = tmp_path / "records"
    folder.mkdir()
    primary = _write(folder / ("trial.rank0" + suffix), [_row("trial", 0, 1)])
    peer = _write(folder / ("trial.rank0.42" + suffix), [_row("trial", 0, 2)])
    extra = _write(folder / ("trial.rank0.1" + suffix), [_row("trial", 0, 3)])
    is_file = Path.is_file
    observed = []

    def unavailable(path):
        if path == extra:
            raise PermissionError("temporary")
        return is_file(path)

    def save(doc, _):
        observed.append(doc["ranks_by_state"])
        if len(observed) == 1:
            peer.unlink()
            extra.unlink()

    monkeypatch.setattr(Path, "is_file", unavailable)
    for selected in [(primary,), ("trial", folder)]:
        with pytest.raises(RunLookupError, match="processes"):
            compare.open_run(*selected)
    cell = list_runs(folder)[0]["evidence"]
    assert cell["state"] == "several_writers"
    assert cell["writers"] == [{"rank": 0, "files": [primary.name, peer.name]}]
    runs, _ = evidence_report_runs._folder_runs(folder)
    assert peer in runs[0]["other_writers"][0]
    assert evidence.all_ranks_evidence(folder)["ranks_by_state"] == {"rank_collision": [0]}
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=3, interval=0, on_update=save)
    assert observed == [{"rank_collision": [0]}, {"current": [0]}]


def test_an_uninspectable_restart_leaves_known_steps_uncertain_until_the_next_poll(tmp_path, monkeypatch):
    from pathlib import Path

    from tensorquill import evidence_watch

    folder = tmp_path / "records"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    restart = _write(folder / "restart.jsonl", [_row("trial", 0, 9, SECOND)])
    is_file = Path.is_file
    observed = []

    def unavailable(path):
        if path == restart and not observed:
            raise PermissionError("temporary")
        return is_file(path)

    def save(doc, _):
        observed.append(doc["run_state"]["state"])

    monkeypatch.setattr(Path, "is_file", unavailable)
    assert list_runs(folder)[0]["run_state"] == "unknown"
    opened = compare.open_run("trial", folder)
    assert (opened["last_step"], opened["evidence"]["run_state"]["state"]) == (4, "unknown")
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=4, interval=0, on_update=save)
    assert observed == ["unknown", "degraded"]
    assert observed[-1] == evidence.all_ranks_evidence(folder)["run_state"]["state"]
    assert compare.open_run("trial", folder)["last_step"] == 9


@pytest.mark.parametrize("name", ["old.jsonl", "old.rank0.jsonl.gz"])
def test_a_failed_file_check_cannot_clear_uncertainty_at_the_matching_store(tmp_path, monkeypatch, name):
    from pathlib import Path

    from test_runs_compare import hand_store

    hand_store(tmp_path, {"old": (None, []), "peer": (None, [])})
    peer = compare.open_run("peer", tmp_path)["evidence"]["run_state"]
    target = _write(tmp_path / name, [_row("old", 0, 9)])
    is_file = Path.is_file

    def unavailable(path):
        if path == target:
            raise PermissionError("temporary")
        return is_file(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_file", unavailable)
        opened = compare.open_run("old", tmp_path)
        assert (opened["last_step"], opened["evidence"]["run_state"]["state"]) == (59, "unknown")
        assert compare.open_run("peer", tmp_path)["evidence"]["run_state"] == peer
        rows = {row["run_id"]: row for row in list_runs(tmp_path)}
        assert rows["old"]["run_state"] == "unknown"
    assert compare.open_run("old", tmp_path)["last_step"] == 9


@pytest.mark.parametrize("competing", [False, True])
def test_an_interrupted_folder_iterator_preserves_the_ranks_it_already_found(tmp_path, monkeypatch, competing):
    from contextlib import contextmanager

    from tensorquill import evidence_watch

    folder = tmp_path / "records"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    if competing:
        _write(folder / "trial.rank0.42.jsonl", [_row("trial", 0, 5)])
    original = os.scandir
    seen = []

    def partial(entries):
        yield from entries
        raise PermissionError("temporary")

    @contextmanager
    def interrupted(path):
        with original(path) as entries:
            yield partial(entries) if str(path) == str(folder) and not seen else entries

    def save(doc, _):
        state = doc["run_state"]
        seen.append((doc["ranks_by_state"], "not_read" in {reason["code"] for reason in state["reasons"]}))

    monkeypatch.setattr(os, "scandir", interrupted)
    row, = list_runs(folder)
    assert row["run_state"] == "unknown"
    if competing:
        assert row["evidence"]["state"] == "several_writers"
        with pytest.raises(RunLookupError, match="processes"):
            compare.open_run("trial", folder)
    else:
        opened = compare.open_run("trial", folder)
        assert (opened["last_step"], opened["evidence"]["run_state"]["state"]) == (4, "unknown")
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=3, interval=0, on_update=save)
    ranks = {"rank_collision": [0]} if competing else {"current": [0]}
    assert seen == [(ranks, True), (ranks, False)]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("confirmed", [False, True])
def test_a_report_keeps_unclassified_entries_apart_from_confirmed_writers(tmp_path, suffix, confirmed):
    from tensorquill import evidence_report_runs

    folder = tmp_path / "records"
    folder.mkdir()
    _write(folder / ("trial.rank0" + suffix), [_row("trial", 0, 4)])
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 1)])
    peer = folder / ("trial.rank0.42" + suffix)
    if confirmed:
        _write(peer, [_row("trial", 0, 5)])
    missing = folder / ("trial.rank0.1" + suffix)
    missing.symlink_to(missing.name)
    done = _cli(tmp_path, str(folder), "--run", "trial")
    assert done.returncode == 0, done.stderr
    report = _written(tmp_path)
    assert report["scope"]["rank_states"][0]["state"] == ("rank_collision" if confirmed else "current")
    assert report["progress"]["run_state"]["state"] == "unknown"
    assert any(item["reason"] == "not_read" for item in report["source_limitations"])
    runs, unknown = evidence_report_runs._folder_runs(folder)
    trial = next(run for run in runs if run["run_id"] == "trial")
    assert trial.get("other_writers", {}) == ({0: [peer]} if confirmed else {})
    assert [name for name, _ in unknown] == [missing.name]
    if not confirmed:
        out = tmp_path / "selected"
        out.mkdir()
        done = _cli(out, str(folder), "--run", "trial", "--rank", "0")
        assert done.returncode == 0, done.stderr
        selected = _written(out)
        assert selected["progress"]["run_state"]["state"] == "unknown"
        assert any(item["reason"] == "not_read" for item in selected["source_limitations"])
    other = tmp_path / "other"
    other.mkdir()
    done = _cli(other, str(folder), "--run", "other")
    assert done.returncode == 0, done.stderr
    assert _written(other)["progress"]["run_state"]["state"] == "healthy"


def test_an_established_writer_with_unreadable_rows_still_holds_out_its_rank(tmp_path, monkeypatch):
    from tensorquill import evidence_report_runs
    from test_selected_run_report import _refuse_reading

    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 4)])
    peer = _write(tmp_path / "trial.rank0.42.jsonl", [_row("trial", 0, 5)])
    _refuse_reading(monkeypatch, peer.name)
    runs, unknown = evidence_report_runs._folder_runs(tmp_path)
    assert not unknown
    assert runs[0]["other_writers"] == {0: [peer]}


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("attempt", [FIRST, 0])
def test_a_watched_tie_uses_the_time_of_the_observed_link_target(tmp_path, monkeypatch, suffix, attempt):
    from pathlib import Path

    from tensorquill import evidence_all_ranks, evidence_watch, runs_find

    folder = tmp_path / "training"
    folder.mkdir()
    stable = _write(tmp_path / ("stable" + suffix), [_row("trial", 0, 4, attempt)])
    target = folder / ("trial.rank0" + suffix)
    target.symlink_to(stable)
    peer = _write(folder / ("other.rank0" + suffix), [_row("other", 0, 5, attempt)])
    later = _write(tmp_path / ("later" + suffix), [_row("trial", 0, 4, attempt)])
    for n, path in enumerate((stable, peer, later)):
        os.utime(path, (1_600_000_000 + 100 * n,) * 2)
    now = later.stat().st_ctime_ns + 2_000_000_000
    monkeypatch.setattr(sink, "_read_clock_ns", lambda: now)
    newest = runs_find._newest_records
    stat = Path.stat
    view = evidence_all_ranks._records_view
    calls = []
    observed = []

    def changed(path, *args, **kwargs):
        if path != target:
            return stat(path, *args, **kwargs)
        target.unlink()
        target.symlink_to(later)
        try:
            return stat(path, *args, **kwargs)
        finally:
            target.unlink()
            target.symlink_to(stable)

    def during(run, *, receipt=None):
        with monkeypatch.context() as patch:
            if receipt is not None and len(calls) == 1:
                patch.setattr(Path, "stat", changed)
            return newest(run, receipt=receipt)

    def count(*args, **kwargs):
        calls.append(1)
        return view(*args, **kwargs)

    monkeypatch.setattr(runs_find, "_newest_records", during)
    monkeypatch.setattr(evidence_all_ranks, "_records_view", count)
    evidence_watch.watch_all_ranks(folder, tmp_path / "out.json", interval=0, polls=4,
                                   on_update=lambda doc, _: observed.append(doc["run_id"]))
    assert observed == ["other"]
    assert len(calls) == 1
    assert observed[-1] == evidence.all_ranks_evidence(folder)["run_id"]


@pytest.mark.parametrize("attempt", [FIRST, 0])
def test_the_newest_run_breaks_ties_with_the_same_precision_in_fresh_and_watched_looks(tmp_path, attempt):
    from tensorquill import evidence_watch

    folder = tmp_path / "training"
    folder.mkdir()
    earlier = _write(folder / "alpha.rank0.jsonl", [_row("alpha", 0, 3, attempt)])
    later = _write(folder / "beta.rank0.jsonl.gz", [_row("beta", 0, 4, attempt)])
    time = 1_600_000_000_000_000_000
    os.utime(earlier, ns=(time, time))
    os.utime(later, ns=(time, time))
    seen = []

    def promote(doc, _):
        seen.append(doc["run_id"])
        assert evidence.all_ranks_evidence(folder)["run_id"] == seen[-1]
        if len(seen) == 1:
            os.utime(later, ns=(time, time + 1))

    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=3, interval=0, on_update=promote)
    assert seen == ["alpha", "beta"]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("candidate", ["trial.rank0.42", "trial.rank1", "unknown", "bad.rank2.17"])
def test_unclassified_candidates_limit_only_the_affected_local_runs(tmp_path, suffix, candidate):
    from tensorquill import evidence_watch

    folder = tmp_path / "training"
    folder.mkdir()
    for name, attempt in (("trial", FIRST), ("other", SECOND), ("bad", FIRST)):
        path = _write(folder / (name + ".rank0" + suffix),
                      [_row(name, 0, 4, attempt, loss="nan" if name == "bad" else 2)])
        evidence.write_evidence(evidence.build_evidence(path), sink.beside_records(path, ".evidence.json"))
    missing = folder / (candidate + suffix)
    missing.symlink_to(missing.name)
    unassigned = candidate == "unknown"
    seen = []

    def check(doc):
        name = doc["run_id"]
        state = doc["run_state"]
        uncertain = unassigned or candidate.startswith(name + ".")
        expected = "unhealthy" if name == "bad" else "unknown" if uncertain else "healthy"
        assert state["state"] == expected
        assert ("not_read" in {reason["code"] for reason in state["reasons"]}) == uncertain
        return expected

    expected = {name: check(compare.open_run(name, folder)["evidence"]) for name in ("trial", "other", "bad")}
    assert {r["run_id"]: r["run_state"] for r in list_runs(folder)} == expected
    fresh = evidence.all_ranks_evidence(folder)
    assert fresh["run_id"] == "other"
    assert check(fresh) == expected["other"]

    def save(doc, _):
        seen.append((doc["run_id"], doc["run_state"]["state"]))
        if len(seen) == 1:
            missing.unlink()

    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=4, interval=0, on_update=save)
    assert seen == ([("other", "unknown")] if unassigned else []) + [("other", "healthy")]
    assert compare.open_run("trial", folder)["evidence"]["run_state"]["state"] == "healthy"


@pytest.mark.parametrize("watching", [False, True])
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_an_unclassified_writer_of_another_run_does_not_block_the_selected_rank(
        tmp_path, monkeypatch, watching, suffix):
    from tensorquill import evidence_watch

    folder = tmp_path / "logs"
    folder.mkdir()
    _write(folder / ("trial.rank0" + suffix), [_row("trial", 0, 4)])
    _write(folder / ("other.rank0" + suffix), [_row("other", 0, 5, SECOND)])
    bad = folder / ("trial.rank0.42" + suffix)
    bad.symlink_to(bad.name)
    output = tmp_path / "seen.json"
    args = ["tensorquill", str(folder), "--rank", "0", "-o", str(output)]
    if watching:
        watch = evidence_watch.watch
        monkeypatch.setattr(evidence_watch, "watch", lambda *a, **kw: watch(*a, **kw, polls=3))
        args.extend(["--watch", "--interval", "0"])
    monkeypatch.setattr(sys, "argv", args)
    evidence.main()
    doc = json.loads(output.read_text())
    assert (doc["run_id"], doc["training_loss"]["last"]["step"], doc["run_state"]["state"]) == (
        "other", 5, "healthy")


@pytest.mark.parametrize("candidate", ["trial.rank0.9.jsonl", "trial.rank0.9.jsonl.gz"])
def test_a_matched_writer_failure_keeps_the_named_run_uncertain_but_leaves_other_stores_alone(
        tmp_path, candidate):
    from test_runs_compare import hand_store

    hand_store(tmp_path, {"trial": (None, []), "peer": (None, [])})
    _write(tmp_path / "local.rank0.jsonl", [_row("local", 0, 4)])
    peer = compare.open_run("peer", tmp_path)["evidence"]["run_state"]
    missing = tmp_path / candidate
    missing.symlink_to(missing.name)
    assert compare.open_run("peer", tmp_path)["evidence"]["run_state"] == peer
    assert compare.open_run("trial", tmp_path)["evidence"]["run_state"]["state"] == "unknown"
    assert compare.open_run("local", tmp_path)["evidence"]["run_state"]["state"] == "healthy"
    rows = {r["run_id"]: r for r in list_runs(tmp_path)}
    assert rows["trial"]["run_state"] == "unknown" and rows["local"]["run_state"] is None


def test_a_settled_unrelated_failure_skips_judgment_but_a_recovered_newer_run_wins(tmp_path, monkeypatch):
    from tensorquill import evidence_all_ranks, evidence_watch

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 5, FIRST)])
    later = _write(tmp_path / "later.jsonl", [_row("trial", 0, 6, SECOND)])
    missing = folder / "trial.rank0.jsonl"
    missing.symlink_to(missing.name)
    now = later.stat().st_ctime_ns + 2_000_000_000
    monkeypatch.setattr(sink, "_read_clock_ns", lambda: now)
    calls = []
    observed = []
    sleeps = 0
    view = evidence_all_ranks._records_view

    def between(_):
        nonlocal sleeps
        sleeps += 1
        if sleeps == 3:
            missing.unlink()
            missing.symlink_to(later)

    def count(*args, **kwargs):
        calls.append(sleeps)
        return view(*args, **kwargs)

    monkeypatch.setattr(evidence_watch.time, "sleep", between)
    monkeypatch.setattr(evidence_all_ranks, "_records_view", count)
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=4, interval=0,
                                   on_update=lambda doc, _: observed.append((doc["run_id"], doc["run_state"]["state"])))
    assert observed == [("other", "healthy"), ("trial", "healthy")]
    assert calls == [0, 3]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_failed_fingerprint_is_not_proof_that_a_newer_candidate_stayed_unavailable(
        tmp_path, monkeypatch, suffix):
    from pathlib import Path

    from tensorquill import evidence_watch

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 5, FIRST)])
    later = _write(folder / ("trial.rank0" + suffix), [_row("trial", 0, 6, SECOND)])
    now = later.stat().st_ctime_ns + 2_000_000_000
    monkeypatch.setattr(sink, "_read_clock_ns", lambda: now)
    actual = Path.is_file
    observe = sink._FileObservation.observe
    seen = []

    def unavailable(path):
        if path == later and not seen:
            raise PermissionError("temporary")
        return actual(path)

    def no_fingerprint(path, *args, **kwargs):
        if path == later:
            raise PermissionError("unavailable")
        return observe(path, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", unavailable)
    monkeypatch.setattr(sink._FileObservation, "observe", no_fingerprint)
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=2, interval=0,
                                   on_update=lambda doc, _: seen.append(doc["run_id"]))
    assert seen == ["other", "trial"]
    assert seen[-1] == evidence.all_ranks_evidence(folder)["run_id"]


@pytest.mark.parametrize("linked", [False, True])
def test_independent_entry_errors_cannot_hide_recovery_on_the_last_poll(tmp_path, monkeypatch, linked):
    from contextlib import contextmanager
    from pathlib import Path

    from tensorquill import evidence_watch

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 5, FIRST)])
    trial = folder / "trial.rank0.jsonl"
    later = _write(tmp_path / "later.jsonl" if linked else trial, [_row("trial", 0, 6, SECOND)])
    if linked:
        trial.symlink_to(later)
    now = later.stat().st_ctime_ns + 2_000_000_000
    monkeypatch.setattr(sink, "_read_clock_ns", lambda: now)
    stamp = evidence_watch._folder_stamp
    scan = os.scandir
    is_file = Path.is_file
    seen = []

    class Unavailable:
        name = trial.name
        path = str(trial)

        def is_file(self):
            raise PermissionError

        is_dir = is_file

        def is_symlink(self):
            return linked

    @contextmanager
    def blocked(path):
        with scan(path) as entries:
            yield (Unavailable() if entry.name == trial.name else entry for entry in entries)

    def uncertain(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(os, "scandir", blocked)
            return stamp(*args, **kwargs)

    def interrupted(path):
        if path == trial and not seen:
            raise PermissionError
        return is_file(path)

    monkeypatch.setattr(evidence_watch, "_folder_stamp", uncertain)
    monkeypatch.setattr(Path, "is_file", interrupted)
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=2, interval=0,
                                   on_update=lambda doc, _: seen.append(doc["run_id"]))
    assert seen == ["other", "trial"]
    assert seen[-1] == evidence.all_ranks_evidence(folder)["run_id"]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("name,rank", [("aaa", 0), ("zzz", 1)])
@pytest.mark.parametrize("order", ["attempt", "tie", "fallback"])
def test_the_newest_run_includes_a_restart_on_either_side_of_the_primary(tmp_path, suffix, name, rank, order):
    from tensorquill import evidence_watch, mcp_source
    from tensorquill.runs import records_folder_runs

    folder = tmp_path / "training"
    folder.mkdir()
    early, middle, late = {"attempt": (FIRST - 1000, FIRST, SECOND), "tie": (FIRST,) * 3, "fallback": (0,) * 3}[order]
    primary = _write(folder / f"trial.rank{rank}.jsonl", [_row("trial", rank, 3, early)])
    peer = _write(folder / "other.rank0.jsonl", [_row("other", 0, 4, middle)])
    restart = _write(folder / (name + suffix), [_row("trial", rank, 5, late)])
    base = 1_600_000_000_000_000_000
    for n, path in enumerate((primary, peer, restart)):
        os.utime(path, ns=(base, base + n))
    assert compare.open_run("trial", folder)["last_step"] == 5
    assert records_folder_runs(folder)[0]["run_id"] == "trial"
    assert evidence.all_ranks_evidence(folder)["run_id"] == "trial"
    assert mcp_source.records_folder_view(folder)["evidence"]["run_id"] == "trial"
    seen = []
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", interval=0, polls=2,
                                   on_update=lambda doc, _: seen.append(doc["run_id"]))
    assert seen == ["trial"]


def test_a_middle_restart_can_select_a_multi_rank_run_without_a_later_scalar_winning(tmp_path, monkeypatch):
    from tensorquill.runs import records_folder_runs

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 1)])
    _write(folder / "trial.rank1.jsonl.gz", [_row("trial", 1, 1)])
    _write(folder / "zzz.jsonl", [_row("trial", 1, 2, FIRST + 1)])
    _write(folder / "zz.jsonl.gz", [_row("trial", 1, 5, SECOND)])
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 2, FIRST + 2)])
    _write(folder / "z-other.jsonl", [_row("other", 0, 3, FIRST + 3), dict(_point("other"), attempt=SECOND + 1)])
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(folder), "--rank", "1", "-o", str(out)])
    assert records_folder_runs(folder)[0]["run_id"] == "trial"
    evidence.main()
    doc = json.loads(out.read_bytes())
    assert (doc["run_id"], doc["training_loss"]["last"]["step"]) == ("trial", 5)


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("change", ["join", "lost_tail", "same_tick"])
def test_a_watched_restart_becomes_newest_when_its_tail_is_visible(tmp_path, monkeypatch, suffix, change):
    from tensorquill import evidence_watch, runs_find
    from test_selected_run_report import _refuse_reading

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 3, FIRST - 1000)])
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 4, FIRST)])
    newest = _write(tmp_path / ("latest" + suffix), [_row("trial", 0, 5, SECOND)])
    alias = folder / ("zzz" + suffix)
    if change != "join":
        alias.symlink_to(newest)
    older = _write(tmp_path / ("older" + suffix), [_row("trial", 0, 5, FIRST - 1000)])
    clock = _coarse_clock(monkeypatch, newest)
    read = runs_find._recorded
    observed = []

    def temporary(path, *, receipt=None):
        if receipt is not None and path == alias and not observed:
            if change == "lost_tail":
                with monkeypatch.context() as patch:
                    _refuse_reading(patch, alias.name)
                    return read(path, receipt=receipt)
            if change == "same_tick":
                original = newest.read_bytes()
                newest.write_bytes(older.read_bytes())
                try:
                    return read(path, receipt=receipt)
                finally:
                    newest.write_bytes(original)
        return read(path, receipt=receipt)

    def update(doc, _):
        observed.append(doc["run_id"])
        if len(observed) == 1:
            if change == "join":
                alias.symlink_to(newest)
            clock[0] += 2_000_000_000

    monkeypatch.setattr(runs_find, "_recorded", temporary)
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=2, interval=0, on_update=update)
    assert observed == ["other", "trial"]


def test_newest_selection_reads_each_contributing_path_once_and_excludes_competing_writers(tmp_path, monkeypatch):
    from tensorquill import runs_find

    primary = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 2)])
    restart = _write(tmp_path / "zzz.jsonl", [_row("trial", 0, 5, SECOND)])
    writer = _write(tmp_path / "trial.rank0.42.jsonl", [_row("trial", 0, 7, SECOND + 1)])
    twin = _write(tmp_path / "trial.rank0.jsonl.gz", [_row("trial", 0, 9, SECOND + 2)])
    run, = runs_find.records_folder_runs(tmp_path)
    run["more_files"][1] = [primary, restart]
    read = runs_find._last_attempts
    seen = []

    def count(path, **kwargs):
        seen.append(path)
        return read(path, **kwargs)

    monkeypatch.setattr(runs_find, "_last_attempts", count)
    assert runs_find._newest_records(run)[0] == SECOND * 1_000_000
    assert seen == [primary, restart]
    assert writer not in seen and twin not in seen


@pytest.mark.parametrize("name", ["aaa", "zzz"])
@pytest.mark.parametrize("form", ["plain", "gzip", "twin"])
@pytest.mark.parametrize("foreign", ["newer", "older", "scalar"])
def test_a_foreign_tail_cannot_promote_or_hide_the_owners_restart(tmp_path, name, form, foreign):
    from tensorquill import evidence_watch, mcp_source
    from tensorquill.runs import records_folder_runs

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 3, FIRST - 1000)])
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 4, FIRST)])
    attempt = FIRST - 500 if foreign == "newer" else SECOND
    extra = _point("separate", 1) if foreign == "scalar" else _row("separate", 1, 90)
    extra["attempt"] = FIRST - 2000 if foreign == "older" else SECOND + 1000
    restart = _write(folder / (name + (".jsonl.gz" if form == "gzip" else ".jsonl")),
                     [_row("trial", 0, 7, attempt), extra])
    if form == "twin":
        twin = _write(folder / (name + ".jsonl.gz"), [_row("trial", 0, 99, SECOND + 5000)])
        assert compare.open_run(twin, rank=0)["last_step"] == 99
    winner = "other" if foreign == "newer" else "trial"
    assert compare.open_run("trial", folder, rank=0)["last_step"] == 7
    listing = next(run for run in list_runs(folder) if run["run_id"] == "trial")
    assert listing["last_step"] == 7
    if form == "twin":
        assert listing["other_form"]["files"] == {"0": [twin.name]}
    assert records_folder_runs(folder)[0]["run_id"] == winner
    assert evidence.all_ranks_evidence(folder)["run_id"] == winner
    assert mcp_source.records_folder_view(folder)["source"]["run_id"] == winner
    seen = []

    def advance(doc, _):
        seen.append(doc["run_id"])
        if len(seen) == 1:
            changed = SECOND if foreign == "newer" else FIRST - 500
            _write(tmp_path / restart.name, [_row("trial", 0, 8, changed), extra]).replace(restart)

    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", interval=0, polls=3, on_update=advance)
    assert seen == [winner, "trial" if winner == "other" else "other"]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("prefix", ["training", "scalar"])
def test_an_established_run_keeps_its_rank_in_a_supplement_beginning_with_a_different_owner(
        tmp_path, suffix, prefix):
    from tensorquill import evidence_report_runs
    from tensorquill.runs import records_folder_runs

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 3, FIRST - 1000)])
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 4, FIRST)])
    first = _point("other", 1) if prefix == "scalar" else _row("other", 1, 2, FIRST - 500)
    _write(folder / ("zzz" + suffix), [first, _row("trial", 0, 7, SECOND)])
    assert compare.open_run("trial", folder, rank=0)["last_step"] == 7
    assert compare.open_run("other", folder, rank=0)["last_step"] == 4
    assert records_folder_runs(folder)[0]["run_id"] == "trial"
    assert evidence.all_ranks_evidence(folder)["run_id"] == "trial"
    listed = {r["run_id"]: r for r in list_runs(folder)}
    assert listed["trial"]["last_step"] == 7
    run, runs = evidence_report_runs._choose(folder, "trial")
    report, _ = evidence_report_runs._folder_report(folder, run, runs, generated_at_utc="2026-12-29T02:00:00Z")
    assert [span["last_step"] for span in report["attempts"] if span["rank"] == 0] == [3, 7]


@pytest.mark.parametrize("reverse", [False, True])
def test_a_shared_restart_contributes_only_its_own_rank_to_each_existing_run(tmp_path, reverse):
    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    _write(tmp_path / "other.rank0.jsonl", [_row("other", 0, 4, FIRST + 500)])
    rows = [_row("other", 1, 5), _row("trial", 0, 7, SECOND)]
    _write(tmp_path / "shared.jsonl", rows[::-1] if reverse else rows)
    assert compare.open_run("trial", tmp_path, rank=0)["last_step"] == 7
    assert compare.open_run("other", tmp_path, rank=0)["last_step"] == 4
    assert compare.open_run("other", tmp_path, rank=1)["last_step"] == 5
    assert compare.open_run("other", tmp_path)["read_from"]["judged_ranks"] == [0, 1]


def test_a_mixed_rank_in_a_restart_cannot_hide_behind_the_first_rows_owner(tmp_path):
    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    _write(tmp_path / "other.rank0.jsonl", [_row("other", 0, 4)])
    _write(tmp_path / "shared.jsonl", [_row("other", 0, 5), _row("trial", 0, 7, SECOND)])
    for owner in ("trial", "other"):
        with pytest.raises(ValueError):
            compare.open_run(owner, tmp_path, rank=0)


@pytest.mark.parametrize("case", ["collision", "unavailable"])
@pytest.mark.parametrize("owner,peer", [("alpha", "zeta"), ("zeta", "alpha")])
def test_a_shared_restart_survives_an_unrelated_rank_collision_or_lost_sibling(
        tmp_path, monkeypatch, case, owner, peer):
    from test_selected_run_report import _refuse_reading

    _write(tmp_path / f"{owner}.rank0.jsonl", [_row(owner, 0, 3, FIRST - 1000)])
    _write(tmp_path / f"{peer}.rank0.jsonl", [_row(peer, 0, 4)])
    _write(tmp_path / "shared.jsonl.gz", [_row(peer, 1, 2), _row(owner, 0, 7, SECOND)])
    if case == "collision":
        _write(tmp_path / f"{owner}.rank2.jsonl", [_row(owner, 2, 5)])
        _write(tmp_path / "misnamed.rank3.jsonl", [_row(owner, 2, 6)])
    else:
        lost = _write(tmp_path / f"{owner}.jsonl", [_row(owner, 2, 6)])
        _refuse_reading(monkeypatch, lost.name)
    opened = compare.open_run(owner, tmp_path, rank=0)
    assert opened["last_step"] == 7
    assert compare.open_run(peer, tmp_path, rank=1)["last_step"] == 2
    view = evidence.all_ranks_evidence(tmp_path)
    assert view["run_id"] == owner
    if case == "collision":
        assert view["ranks_by_state"]["rank_collision"] == [2]
    else:
        assert opened["evidence"]["run_state"]["state"] == "unknown"


def test_a_local_store_claim_reuses_the_membership_that_identified_the_shared_restart(tmp_path, monkeypatch):
    from tensorquill import runs_find
    from test_runs_compare import hand_store

    hand_store(tmp_path, {"trial": (None, [])})
    _write(tmp_path / "other.rank0.jsonl", [_row("other", 0, 4)])
    shared = _write(tmp_path / "shared.jsonl", [_row("trial", 0, 7, SECOND), _row("other", 1, 2)])
    read = runs_find._membership_rows

    def unavailable(path):
        if path == shared:
            raise PermissionError
        return read(path)

    monkeypatch.setattr(runs_find, "_membership_rows", unavailable)
    assert compare.open_run("trial", tmp_path, rank=0)["last_step"] == 7
    assert next(row for row in list_runs(tmp_path) if row["run_id"] == "trial")["source"] == "local"


def test_a_folder_watch_does_not_read_an_ignored_twin_and_adopts_it_when_plain_leaves(tmp_path, monkeypatch):
    from pathlib import Path

    from tensorquill import evidence_watch

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 3, FIRST - 1000)])
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 5)])
    plain = _write(folder / "zzz.jsonl", [_row("trial", 0, 4, FIRST - 500)])
    twin = _write(folder / "zzz.jsonl.gz", [_row("trial", 0, 6, SECOND)])
    opened = Path.open
    seen = []
    ignored_reads = []

    def count(path, *args, **kwargs):
        if path == twin and plain.exists():
            ignored_reads.append(path)
        return opened(path, *args, **kwargs)

    def update(doc, _):
        seen.append(doc["run_id"])
        if len(seen) == 1:
            plain.unlink()

    monkeypatch.setattr(Path, "open", count)
    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", interval=0, polls=3, on_update=update)
    assert seen == ["other", "trial"]
    assert not ignored_reads


def test_a_secondary_writers_compressed_twin_remains_disclosed_without_joining_the_rank(tmp_path):
    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 1)])
    peer = _write(tmp_path / "trial.rank0.42.jsonl", [_row("trial", 0, 2)])
    twin = _write(tmp_path / "trial.rank0.42.jsonl.gz", [_row("trial", 0, 3)])
    row, = list_runs(tmp_path)
    assert row["other_form"]["files"] == {"0": [twin.name]}
    assert row["evidence"]["writers"] == [{"rank": 0, "files": ["trial.rank0.jsonl", peer.name]}]


@pytest.mark.parametrize("kind", ["bare", "canonical", "tied"])
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_only_foreign_training_cannot_supply_a_write_time_for_another_run(tmp_path, kind, suffix):
    from tensorquill.runs import records_folder_runs

    peer = _write(tmp_path / "other.rank0.jsonl", [_row("other", 0, 4)])
    rows = [_row("trial", 0, 7, FIRST - 1000)]
    if kind == "bare":
        _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3, FIRST - 2000)])
        rows.insert(0, _point("third", 1))
    if kind == "tied":
        primary = _write(tmp_path / "third.rank0.jsonl", [_row("third", 0, 3)])
        os.utime(primary, (100, 100))
        rows.insert(0, _point("third", 1))
    target = _write(tmp_path / (("third.rank1" if kind == "canonical" else "restart") + suffix), rows)
    os.utime(peer, (200, 200))
    os.utime(target, (SECOND / 1000, SECOND / 1000))
    assert records_folder_runs(tmp_path)[0]["run_id"] == "other"
    assert evidence.all_ranks_evidence(tmp_path)["run_id"] == "other"


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_public_newest_order_uses_the_same_reassigned_collision_as_the_readers(tmp_path, suffix):
    from tensorquill import mcp_source
    from tensorquill.runs import records_folder_runs

    _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3, FIRST - 1000)])
    _write(tmp_path / "other.rank0.jsonl", [_row("other", 0, 4)])
    _write(tmp_path / ("alias.rank0" + suffix), [_row("trial", 0, 5, SECOND)])
    ordered = records_folder_runs(tmp_path)
    assert [run["run_id"] for run in ordered] == ["trial", "other"]
    assert {row["run_id"] for row in list_runs(tmp_path)} == {"trial", "other"}
    view = evidence.all_ranks_evidence(tmp_path)
    assert (view["run_id"], view["ranks_by_state"]) == ("trial", {"rank_collision": [0]})
    assert mcp_source.records_folder_view(tmp_path)["source"]["run_id"] == "trial"


@pytest.mark.parametrize("reader", ["report", "watch"])
def test_classification_does_not_scan_a_shared_supplement_again_to_choose_a_reader(tmp_path, monkeypatch, reader):
    from tensorquill import evidence_report_runs, evidence_watch, runs_scan

    folder = tmp_path / "training"
    folder.mkdir()
    _write(folder / "trial.rank0.jsonl", [_row("trial", 0, 3, FIRST - 1000)])
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 4)])
    shared = _write(folder / "shared.jsonl", [_row("other", 1, 2), _row("trial", 0, 7, SECOND)])
    scans = []
    read = runs_scan._membership_rows

    def count(path, *args, **kwargs):
        if path == shared:
            scans.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(runs_scan, "_membership_rows", count)
    if reader == "report":
        assert evidence_report_runs._choose(folder, "trial")[0]["run_id"] == "trial"
    else:
        evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", polls=1, interval=0)
    assert scans == [shared]


def test_both_public_discovery_calls_keep_the_resolved_collision_and_its_twin(tmp_path):
    from tensorquill.runs import discover_runs, records_folder_runs

    primary = _write(tmp_path / "trial.rank0.jsonl", [_row("trial", 0, 3)])
    also = _write(tmp_path / "alias.rank0.jsonl", [_row("trial", 0, 4, SECOND)])
    twin = _write(tmp_path / "alias.rank0.jsonl.gz", [_row("trial", 0, 99, SECOND + 1)])
    for found in (discover_runs(tmp_path), records_folder_runs(tmp_path)):
        run, = found
        assert (run["run_id"], run["files"]) == ("trial", {0: primary})
        assert run["other_writers"] == {0: [also]}
        assert run["other_forms"] == {0: [twin]}
    listed, = list_runs(tmp_path)
    assert listed["other_form"]["files"] == {"0": [twin.name]}


def test_an_unclassified_entry_alone_is_not_a_discovered_run(tmp_path):
    from tensorquill.runs import discover_runs, records_folder_runs

    lost = tmp_path / "trial.rank0.jsonl"
    lost.symlink_to(lost.name)
    assert discover_runs(tmp_path) == []
    assert records_folder_runs(tmp_path) is None


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("order", ["attempt", "tie", "fallback"])
def test_a_reassigned_alias_does_not_promote_an_ordinary_competing_writer(tmp_path, suffix, rank, order):
    from tensorquill import mcp_source, runs_find

    early, middle, late = {"attempt": (FIRST - 1000, FIRST, SECOND), "tie": (FIRST,) * 3, "fallback": (0,) * 3}[order]
    paths = [_write(tmp_path / (f"trial.rank{n}" + suffix), [_row("trial", n, 3, early)]) for n in (0, 1)]
    paths.append(_write(tmp_path / ("alias.rank0" + suffix), [_row("trial", 0, 4, early)]))
    paths.append(_write(tmp_path / ("other.rank0" + suffix), [_row("other", 0, 9, middle)]))
    paths.append(_write(tmp_path / (f"trial.rank{rank}.42" + suffix), [_row("trial", rank, 8, late)]))
    for index, path in enumerate(paths):
        ns = 1_600_000_000_000_000_000 + index
        os.utime(path, ns=(ns, ns))
    current, trial = runs_find.records_folder_runs(tmp_path)
    assert current["run_id"] == "other"
    assert paths[-1] in trial["other_writers"][rank]
    assert paths[2] in trial["other_writers"][0]
    assert evidence.all_ranks_evidence(tmp_path)["run_id"] == "other"
    assert mcp_source.records_folder_view(tmp_path)["source"]["run_id"] == "other"
    with pytest.raises(RunLookupError):
        compare.open_run("trial", tmp_path, rank=rank)


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("stem", ["aaa", "zzz"])
@pytest.mark.parametrize("chain", [False, True])
@pytest.mark.parametrize("reverse", [True, False])
def test_a_restart_can_follow_a_rank_established_by_a_reassigned_writer(tmp_path, suffix, stem, chain, reverse):
    from tensorquill import evidence_report_runs, mcp_source, runs_find

    for name, owner, rank, step in [("x.rank0", "x", 0, 3), ("x.rank0.111", "x", 0, 4),
                                    ("other.rank0", "other", 0, 6)]:
        _write(tmp_path / (name + suffix), [_row(owner, rank, step, FIRST if owner == "other" else FIRST - 1000)])
    if chain:
        _write(tmp_path / ("x.rank0.222" + suffix), [_row("z", 3, 4, FIRST - 1000)])
    _write(tmp_path / (("z.rank3" if chain else "x.rank0.222") + suffix), [_row("y", 1, 5, FIRST - 1000)])
    rows = [_row("other", 2, 6, FIRST - 500), _row("y", 1, 7, SECOND)]
    shared = _write(tmp_path / (stem + suffix), rows[::-1] if reverse else rows)
    assert runs_find.records_folder_runs(tmp_path)[0]["run_id"] == "y"
    assert evidence.all_ranks_evidence(tmp_path)["run_id"] == "y"
    assert mcp_source.records_folder_view(tmp_path)["source"]["run_id"] == "y"
    assert compare.open_run("y", tmp_path, rank=1)["last_step"] == 7
    assert compare.open_run("other", tmp_path, rank=2)["last_step"] == 6
    assert next(run for run in list_runs(tmp_path) if run["run_id"] == "y")["last_step"] == 7
    assert evidence_report_runs._choose(tmp_path, "y")[0]["more_files"][1] == [shared]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("failure", ["unreadable", "replaced"])
@pytest.mark.parametrize("first", ["aaa", "zzz"])
def test_a_failed_owner_observation_cannot_activate_a_shared_supplement(
        tmp_path, monkeypatch, suffix, failure, first):
    from tensorquill import evidence_watch, runs_find
    from test_selected_run_report import _refuse_reading

    folder = tmp_path / "records"
    folder.mkdir()
    _write(folder / "other.rank0.jsonl", [_row("other", 0, 4)])
    lead = _write(folder / (first + suffix), [_row("trial", 1, 5, FIRST - 1000)])
    _write(folder / ("middle" + suffix), [_row("other", 2, 6, FIRST - 500), _row("trial", 1, 7, SECOND)])
    read = runs_find._recorded
    observed = []

    def lost(path, *, receipt=None):
        if path == lead and not observed:
            if failure == "unreadable":
                with monkeypatch.context() as patch:
                    _refuse_reading(patch, lead.name)
                    return read(path, receipt=receipt)
            original = lead.read_bytes()
            _write(tmp_path / lead.name, [_row("foreign", 1, 99, SECOND + 1)]).replace(lead)
            try:
                return read(path, receipt=receipt)
            finally:
                lead.write_bytes(original)
        return read(path, receipt=receipt)

    monkeypatch.setattr(runs_find, "_recorded", lost)
    assert [r["run_id"] for r in runs_find.records_folder_runs(folder)] == ["other"]
    evidence_watch.watch_all_ranks(folder, tmp_path / "out.json", interval=0, polls=2,
                                   on_update=lambda doc, _: observed.append(doc["run_id"]))
    assert observed == ["other", "trial"]
    assert compare.open_run("trial", folder, rank=1)["last_step"] == 7


def test_a_failed_shared_owner_check_keeps_its_matching_store_uncertain(tmp_path, monkeypatch):
    from tensorquill import runs_find
    from test_runs_compare import hand_store
    from test_selected_run_report import _refuse_reading

    hand_store(tmp_path, {"trial": (None, []), "peer": (None, [])})
    _write(tmp_path / "other.rank0.jsonl", [_row("other", 0, 4)])
    lead = _write(tmp_path / "alias.jsonl", [_row("trial", 1, 5, FIRST - 1000)])
    _write(tmp_path / "middle.jsonl", [_row("other", 2, 6), _row("trial", 1, 7, SECOND)])
    baseline = compare.open_run("peer", tmp_path)["evidence"]["run_state"]
    read = runs_find._recorded

    def lost(path, *, receipt=None):
        with monkeypatch.context() as patch:
            if path == lead:
                _refuse_reading(patch, lead.name)
            return read(path, receipt=receipt)

    monkeypatch.setattr(runs_find, "_recorded", lost)
    found = compare.open_run("trial", tmp_path)
    assert found["last_step"] == 59 and found["evidence"]["run_state"]["state"] == "unknown"
    assert compare.open_run("peer", tmp_path)["evidence"]["run_state"] == baseline


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("alias", [False, True])
def test_a_report_keeps_a_held_writers_reach_separate_from_the_latest_eligible_attempt(tmp_path, suffix, alias):
    from tensorquill import evidence_report_runs as reports

    _write(tmp_path / ("trial.rank0" + suffix), [_row("trial", 0, 3)])
    _write(tmp_path / ("trial.rank2" + suffix), [_row("trial", 2, 1)])
    if alias:
        _write(tmp_path / ("alias.rank1" + suffix), [_row("trial", 0, 6, SECOND)])
    _write(tmp_path / ("trial.rank0.42" + suffix), [_row("trial", 0, 99, SECOND + 1)])
    run, runs = reports._choose(tmp_path, "trial")
    assert run["latest_attempt"] == (SECOND if alias else FIRST)
    reading = reports._one_reading(tmp_path, run, runs)
    assert reading["reach"] == {0: 99}
    assert reading["view"]["ranks_by_state"] == {"rank_collision": [0], "current": [2]}


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("signal", ["pid", "other_run_id", "unknown"])
def test_only_established_owners_can_join_another_runs_supplement(tmp_path, suffix, signal):
    from tensorquill import runs_find

    _write(tmp_path / ("other.rank0" + suffix), [_row("other", 0, 3)])
    if signal == "pid":
        _write(tmp_path / ("trial.rank1.42" + suffix), [_row("trial", 1, 99, SECOND + 1)])
    if signal == "other_run_id":
        _write(tmp_path / ("trial.rank1" + suffix), [_row("foreign", 1, 99, SECOND + 1)])
    shared = _write(tmp_path / ("shared" + suffix), [_row("other", 0, 4), _row("trial", 1, 7, SECOND)])
    assert runs_find.records_folder_runs(tmp_path)[0]["run_id"] == "other"
    for run in runs_find.discover_runs(tmp_path):
        if run["run_id"] == "trial":
            assert shared not in run["files"].values()
            assert shared not in run.get("more_files", {}).get(1, [])
    with pytest.raises(RunLookupError):
        compare.open_run("trial", tmp_path, rank=1)


def _paired_writers(folder, suffix):
    _write(folder / ("x.rank0" + suffix), [_row("x", 0, 2, FIRST - 1000)])
    _write(folder / ("x.rank0.111" + suffix), [_row("x", 0, 3, FIRST - 1000)])


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("stem", ["x.rank0.222", "y.rank1", "extra"])
def test_each_rank_of_a_reassigned_file_retains_its_own_writer_role(tmp_path, suffix, reverse, stem):
    from tensorquill import evidence_report_runs as reports, mcp_source, runs_find

    _paired_writers(tmp_path, suffix)
    primary = _write(tmp_path / ("y.rank2" + suffix), [_row("y", 2, 4)])
    rows = [_row("y", 1, 5, FIRST + 1), _row("y", 2, 99, SECOND)]
    shared = _write(tmp_path / (stem + suffix), rows[::-1] if reverse else rows)
    collision = stem == "x.rank0.222"
    judged = [1] if collision else [1, 2]
    report, _ = reports._folder_report(tmp_path, *reports._choose(tmp_path, "y"),
                                       generated_at_utc="2026-12-29T00:00:00Z")
    assert report["scope"]["ranks_covered"] == judged
    view = evidence.all_ranks_evidence(tmp_path)
    assert view["judged_ranks"] == judged
    assert mcp_source.records_folder_view(tmp_path)["evidence"]["judged_ranks"] == judged
    assert compare.open_run("y", tmp_path, rank=1)["last_step"] == 5
    if collision:
        assert view["ranks_by_state"]["rank_collision"] == [2]
        with pytest.raises(RunLookupError, match="two files"):
            compare.open_run("y", tmp_path, rank=2)
        for found in (runs_find.discover_runs(tmp_path), runs_find.records_folder_runs(tmp_path)):
            y = next(run for run in found if run["run_id"] == "y")
            assert y["files"] == {1: shared, 2: primary}
            assert y["other_writers"] == {2: [shared]}
        listed = next(row for row in list_runs(tmp_path) if row["run_id"] == "y")
        assert listed["evidence"]["state"] == "several_writers"
    else:
        assert compare.open_run("y", tmp_path, rank=2)["last_step"] == 99


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_named_reader_does_not_scan_the_history_of_an_unrelated_reassignment(tmp_path, monkeypatch, suffix):
    from tensorquill import runs_scan

    _paired_writers(tmp_path, suffix)
    foreign = _write(tmp_path / ("x.rank0.222" + suffix), [_row("y", 1, 5), _row("y", 2, 99, SECOND)])
    _write(tmp_path / ("y.rank2" + suffix), [_row("y", 2, 4)])
    _write(tmp_path / ("trial.rank0" + suffix), [_row("trial", 0, 8)])
    read = runs_scan._membership_rows
    seen = []

    def count(path, *args, **kwargs):
        if path == foreign:
            seen.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(runs_scan, "_membership_rows", count)
    assert compare.open_run("trial", tmp_path, rank=0)["last_step"] == 8
    assert seen == []
    assert compare.open_run("y", tmp_path, rank=1)["last_step"] == 5
    assert seen == [foreign]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("reverse", [False, True])
def test_a_shared_writers_independent_collisions_can_recover_in_separate_polls(tmp_path, suffix, reverse):
    from tensorquill import evidence_watch, mcp_source

    folder = tmp_path / "records"
    folder.mkdir()
    _paired_writers(folder, suffix)
    rows = [_row("y", rank, step, SECOND) for rank, step in [(1, 5), (2, 99), (3, 100)]]
    target = _write(tmp_path / ("target" + suffix), rows[::-1] if reverse else rows)
    shared = folder / ("x.rank0.222" + suffix)
    shared.symlink_to(target)
    pending = {}
    for rank in (2, 3):
        role = "y.rank2" if rank == 2 else "y.rank3.4242"
        pending[rank] = _write(folder / (role + suffix), [_row("y", rank, rank)])
    source = mcp_source.Source(shared)
    observed = []

    def update(view, _):
        observed.append((view["judged_ranks"], view["ranks_by_state"].get("rank_collision", [])))
        assert compare.open_run("y", folder, rank=1)["last_step"] == 5
        assert source.capture_evidence(shared, 1)["training_loss"]["last"]["step"] == 5
        if len(observed) == 1:
            pending[3].replace(tmp_path / pending[3].name)
        elif len(observed) == 2:
            pending[2].replace(tmp_path / pending[2].name)
        elif len(observed) == 3:
            (tmp_path / pending[3].name).replace(pending[3])

    evidence_watch.watch_all_ranks(folder, tmp_path / "seen.json", interval=0, polls=5, on_update=update)
    assert observed == [([1], [2, 3]), ([1, 3], [2]), ([1, 2, 3], []), ([1, 2], [3])]


@pytest.mark.parametrize("reader", ["all", "listed"])
@pytest.mark.parametrize("during", ["unreadable", "replacement", "appeared"])
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_a_writer_observed_when_reading_cannot_be_overruled_by_an_earlier_incomplete_scan(
        tmp_path, monkeypatch, reader, during, suffix):
    from tensorquill import evidence_report_runs as reports, runs_find
    from test_selected_run_report import _refuse_reading

    folder = tmp_path / "records"
    folder.mkdir()
    _paired_writers(folder, suffix)
    _write(folder / ("y.rank2" + suffix), [_row("y", 2, 4)])
    shared = _write(folder / ("x.rank0.222" + suffix), [_row("y", 1, 5, SECOND), _row("y", 2, 99, SECOND)])
    module = reports if reader == "all" else runs_find
    read = module._recorded

    def partial(path, **options):
        if path != shared:
            return read(path, **options)
        if during == "unreadable":
            with monkeypatch.context() as patch:
                _refuse_reading(patch, path.name)
                return read(path, **options)
        saved = shared.read_bytes()
        owner = "foreign" if during == "replacement" else "y"
        _write(tmp_path / shared.name, [_row(owner, 1, 5, SECOND)]).replace(shared)
        try:
            return read(shared, **options)
        finally:
            shared.write_bytes(saved)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_recorded", partial)
        if reader == "all":
            view = evidence.all_ranks_evidence(folder)
            assert view["judged_ranks"] == [1]
            assert view["ranks_by_state"]["rank_collision"] == [2]
        else:
            listed = next(row for row in list_runs(folder) if row["run_id"] == "y")
            assert listed["evidence"]["state"] == "several_writers"
    assert compare.open_run("y", folder, rank=1)["last_step"] == 5
    with pytest.raises(RunLookupError):
        compare.open_run("y", folder, rank=2)


@pytest.mark.parametrize("reader", ["all", "compare"])
def test_two_reassigned_sources_cannot_silently_introduce_a_competing_rank(
        tmp_path, monkeypatch, reader):
    from tensorquill import evidence_report_runs as reports

    folder = tmp_path / "records"
    folder.mkdir()
    _paired_writers(folder, ".jsonl")
    prior = {}
    for rank, suffix in ((1, 222), (3, 333)):
        row = _row("y", rank, rank, SECOND)
        alias = _write(folder / f"x.rank0.{suffix}.jsonl", [row, _row("y", 2, 90 + rank, SECOND)])
        prior[alias] = _write(tmp_path / alias.name, [row])
    read = reports._recorded

    def earlier(path, **options):
        return read(prior.get(path, path), **options)

    monkeypatch.setattr(reports, "_recorded", earlier)
    if reader == "compare":
        with pytest.raises(RunLookupError, match="two files"):
            compare.open_run("y", folder)
    else:
        view = evidence.all_ranks_evidence(folder)
        assert view["judged_ranks"] == [1, 3]
        assert view["ranks_by_state"]["rank_collision"] == [2]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("present", [False, True])
def test_a_filename_does_not_establish_the_rank_which_would_make_its_other_ranks_supplements(
        tmp_path, suffix, reverse, present):
    from tensorquill import evidence_report_runs as reports, mcp_source

    rows = [_row("y", 3, 5, FIRST + 1), _row("y", 2, 99, SECOND)]
    if present:
        rows.insert(0, _row("y", 1, 3, FIRST + 1))
    _write(tmp_path / ("y.rank1" + suffix), rows[::-1] if reverse else rows)
    _write(tmp_path / ("y.rank2" + suffix), [_row("y", 2, 4)])
    expected = [1, 2, 3] if present else [3]
    report, _ = reports._folder_report(tmp_path, *reports._choose(tmp_path, "y"),
                                       generated_at_utc="2026-12-29T00:00:00Z")
    assert report["scope"]["ranks_covered"] == expected
    assert evidence.all_ranks_evidence(tmp_path)["judged_ranks"] == expected
    assert mcp_source.records_folder_view(tmp_path)["evidence"]["judged_ranks"] == expected
    assert compare.open_run("y", tmp_path, rank=3)["last_step"] == 5
    listed, = list_runs(tmp_path)
    if present:
        assert compare.open_run("y", tmp_path, rank=2)["last_step"] == 99
        assert listed["last_step"] == 99
    else:
        with pytest.raises(RunLookupError, match="two files"):
            compare.open_run("y", tmp_path, rank=2)
        assert listed["evidence"]["state"] == "several_writers"
        assert listed["ranks"] == [1, 2, 3] and listed["rank_count"] == 3


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("stem", ["x.rank0.222", "y.rank1", "bare"])
@pytest.mark.parametrize("appears", [False, True])
def test_a_rank_specific_rollback_is_not_masked_by_the_last_step_of_a_shared_file(
        tmp_path, monkeypatch, suffix, reverse, stem, appears):
    from tensorquill import runs_find

    folder = tmp_path / "records"
    folder.mkdir()
    if stem == "x.rank0.222":
        _paired_writers(folder, suffix)
    rows = [_row("y", 1, 5), _row("y", 2, 99)]
    if reverse:
        rows.reverse()
    shared = _write(folder / (stem + suffix), rows)
    restart = _write(folder / ("extra" + suffix), [dict(_row("y", 2, 4, SECOND), ts=SECOND / 1000 + 30)])
    assert sink.write_end_marker(restart, run_id="y", rank=2, attempt=SECOND)
    earlier = _write(tmp_path / shared.name, [rows[0]])
    read = runs_find._recorded

    def partial(path, **options):
        return read(earlier if path == shared else path, **options)

    with monkeypatch.context() as patch:
        if appears:
            patch.setattr(runs_find, "_recorded", partial)
        listing = next(r for r in list_runs(folder) if r["run_id"] == "y")
    assert listing["last_step"] == 5
    assert listing["end"]["closed_ranks"] == [2]
    assert listing["end"]["not_closed_ranks"] == [1]
    assert compare.open_run("y", folder, rank=1)["last_step"] == 5
    assert compare.open_run("y", folder, rank=2)["last_step"] == 4


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("stem", ["aaa", "zzz"])
@pytest.mark.parametrize("stop", [False, True])
def test_equal_attempt_markers_follow_each_ranks_own_source_order(tmp_path, suffix, stem, stop):
    from tensorquill import evidence_all_ranks, evidence_report_runs as reports

    _write(tmp_path / ("y.rank1" + suffix), [_row("y", 1, 5), _row("y", 2, 99), _row("y", 3, 8)])
    other = _write(tmp_path / (stem + suffix), [_row("y", 2, 100), _row("y", 3, 9)])
    if stop:
        assert sink.write_stop_notice(other, run_id="y", rank=2, attempt=FIRST, reason="sink_error", step=100)
        marked = "capture_stopped"
    else:
        assert sink.write_end_marker(other, run_id="y", rank=2, attempt=FIRST)
        marked = "closed"
    state = marked if stem == "zzz" else "not_closed"
    listed, = list_runs(tmp_path)
    key = "capture_stopped_ranks" if stop else "closed_ranks"
    assert listed["end"].get(key, []) == ([2] if stem == "zzz" else [])
    assert compare.open_run("y", tmp_path, rank=2)["evidence"]["run_end"]["state"] == state
    automatic = evidence_all_ranks._records_read(tmp_path)
    selected = reports._one_reading(tmp_path, *reports._choose(tmp_path, "y"))["read"]
    for reading in (automatic, selected):
        ends = reading["rows_read"]["run_ends"]
        assert [ends[n]["state"] for n in (1, 2, 3)] == ["not_closed", state, "not_closed"]


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_listing_uses_the_observed_shared_history_for_each_overlapping_split(tmp_path, monkeypatch, suffix):
    from tensorquill import runs_ranks

    folder = tmp_path / "records"
    folder.mkdir()
    _paired_writers(folder, suffix)
    original = _write(tmp_path / ("first" + suffix), [_row("y", 1, 5), _row("y", 2, 99), _row("y", 3, 8)])
    replacement = _write(tmp_path / ("other" + suffix), [
        dict(_row("y", 4, 11, SECOND + 1), ts=SECOND / 1000 + 80),
        dict(_row("y", 2, 80, SECOND + 1), ts=SECOND / 1000 + 81)])
    shared = folder / ("x.rank0.222" + suffix)
    shared.symlink_to(original)
    _write(folder / ("after" + suffix), [dict(_row("y", 2, 4, SECOND), ts=SECOND / 1000 + 3),
                                         dict(_row("y", 3, 3, SECOND), ts=SECOND / 1000 + 4)])
    read = runs_ranks._tail_parts

    def replace(link):
        staged = tmp_path / "next"
        staged.symlink_to(link)
        staged.replace(shared)

    def changed(path):
        tail = read(path)
        if path == shared:
            replace(replacement)
        return tail

    def current():
        row = next(r for r in list_runs(folder) if r["run_id"] == "y")
        return row["ranks"], row["last_step"]

    with monkeypatch.context() as patch:
        patch.setattr(runs_ranks, "_tail_parts", changed)
        assert current() == ([1, 2, 3], 5)
    assert current() == ([2, 3, 4], 80)
    replace(original)
    assert current() == ([1, 2, 3], 5)


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
@pytest.mark.parametrize("closed", [True, False])
def test_a_split_rank_can_end_with_a_scalar_without_moving_any_ranks_progress(tmp_path, suffix, closed):
    source = _write(tmp_path / ("y.rank1" + suffix), [_row("y", 1, 5), _row("y", 2, 7), _point("y", 3)])
    assert sink.write_end_marker(source, run_id="y", rank=1, attempt=FIRST)
    extra = _write(tmp_path / ("z" + suffix), [dict(_point("y", 2), step=999, attempt=SECOND, ts=SECOND / 1000),
                                               dict(_point("y", 3), step=999, attempt=SECOND, ts=SECOND / 1000)])
    if closed:
        assert sink.write_end_marker(extra, run_id="y", rank=2, attempt=SECOND)
    else:
        assert sink.write_stop_notice(extra, run_id="y", rank=2, attempt=SECOND, reason="sink_error", step=999)
    row, = list_runs(tmp_path)
    assert row["last_step"] == 7
    assert row["end"]["closed_ranks"] == ([1, 2] if closed else [1])
    assert row["end"].get("capture_stopped_ranks", []) == ([] if closed else [2])
    assert 3 in row["end"]["not_closed_ranks"]
    assert compare.open_run("y", tmp_path, rank=2)["last_step"] == 7


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("boundary", ["report", "list"])
def test_a_transient_incident_cannot_link_to_a_new_attempt_at_the_same_step(tmp_path, monkeypatch, saved, boundary):
    from tensorquill import mcp_server, mcp_summary
    from test_mcp_bounded_replies import rank_evidence

    path = rank_evidence(tmp_path, incidents=1, layers=1) if saved else tmp_path / "trial.rank0.jsonl"

    def write(attempt):
        if saved:
            body = json.loads(path.read_text())
            body["incidents"][0]["attempt"] = attempt
            path.write_text(json.dumps(body))
        else:
            path.write_text(json.dumps(dict(_row("trial", 0, 5, loss="nan"), attempt=attempt)) + "\n")

    write(9)
    source = mcp_server.Source(path)
    original = mcp_summary._Inputs.current
    moved = []

    pending = iter([boundary == "report", boundary == "list"])

    def publish(inputs, reader, file):
        if next(pending, False):
            moved.append(file)
            write(2)
        return original(inputs, reader, file)

    with monkeypatch.context() as patch:
        patch.setattr(mcp_summary._Inputs, "current", publish)
        transient = mcp_summary.get_run_summary(source, {})
    assert moved == [path]
    assert transient["incidents"][0]["attempt"] == 9
    assert not transient["incidents_sequence"]["matches_list_incidents"]
    assert "get_incident" not in transient["incidents"][0]
    assert transient["incidents_continuation"]["cursor"] is None
    recovered = mcp_summary.get_run_summary(source, {})
    assert recovered["incidents"][0]["attempt"] == 2 and recovered["incidents"][0]["get_incident"]
    assert recovered["incidents_sequence"]["matches_list_incidents"]
