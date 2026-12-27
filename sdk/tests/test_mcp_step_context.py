"""`get_step_context`: one training-step occurrence of one rank, its attempt and occurrence named, with its own numbers
ranked against the prior step of the same attempt, its batch, the save before it, its last probe, its evaluations and
its incidents; and the refusals that read nothing in place of what was asked.

The records are written by the capture's own sink. The rollback: attempt 101 writes steps 11,995 to 12,490 and saves
after step 11,999, logged at 12,003; attempt 202 loads that save and resumes at 12,000, writes 12,000 to 12,485, and its
identified loss at 12,480 is NaN. Both write two layers (abs_max 1.0 and 2.0) and two parameters (grad norms 1.0 and
2.0); at 12,480 attempt 202's blocks.0 reads 4.0 and its w0 3.0. Attempt 101 probes at 11,996 and 12,200, attempt 202 at
12,000; attempt 101 logs eval/loss at 12,480, attempt 202 eval/acc at 12,480 and eval/loss late, at 20,000. Every
expected value below is worked out from those rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_whole as _ev_whole
from tensorquill import manifest as _manifest
from tensorquill import mcp_context, mcp_protocol, mcp_series, mcp_server, sink

from _real_server_readers import _Server, needs_binary, needs_pyarrow
from test_mcp_server import needs_mcp, start  # noqa: F401  (start is a fixture)

RUN = "sc"
FIRST, SECOND = 101, 202
UNASSOCIATED = "unassociated_no_verified_checkpoint_match"


def _row(step: int, attempt: int, *, rank: int = 0, layers=None, grads=None, **fields) -> dict:
    row = {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": attempt, "step": step, "ts": 1.7e9 + step,
           "microbatches": 1, "grad_norm": 1.0, "step_skipped": False, "lr": [0.001],
           "training_loss": {"name": "objective", "value": 2.0, "contributions": 1}, "scalars": {"loss": 2.0},
           "data": {"batches": 1, "train_batches": 1, "batch_hash": f"{step:016x}"},
           "layers": layers if layers is not None else {
               "blocks.0": {"mean": 0.0, "std": 1.0, "abs_max": 1.0, "zero_frac": 0.0},
               "blocks.1": {"mean": 0.0, "std": 1.0, "abs_max": 2.0, "zero_frac": 0.0}},
           "grad_norms": grads if grads is not None else {"w0": 1.0, "w1": 2.0}}
    row.update(fields)
    return {k: v for k, v in row.items() if v is not None}


def _scalar(step: int, attempt: int, seq: int, name: str, rank: int = 0) -> dict:
    return {"schema_version": 2, "record": "scalars", "run_id": RUN, "rank": rank, "attempt": attempt, "step": step,
            "seq": seq, "ts": 0.0, "scalars": {name: 1.5}}


def _write(folder: Path, rows: list[dict], name: str = f"{RUN}.rank0") -> Path:
    """The rows through the capture's own sink, one session for each attempt in the order they first appear."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jsonl"
    for attempt in dict.fromkeys(r["attempt"] for r in rows):
        writer = sink.JsonlSink(path)
        writer.write([r for r in rows if r["attempt"] == attempt])
        writer.close()
    return path


def _world(path: Path, size: int) -> None:
    document = {"run_id": RUN, "project": "p", "name": RUN, "world_size": size}
    assert _manifest.write_manifest(_manifest.local_manifest_path(path, RUN), document)


def _rollback(twice: bool = False) -> list[dict]:
    rows = []
    for step in range(11995, 12491):
        extra = {}
        if step in (11996, 12200):
            extra["probe"] = {"head": {"module": "lm_head", "norm": 1.0}}
        if step == 12003:
            extra["checkpoint"] = {"save": {"after_step": 11999, "components": {"model": {}}}}
        rows.append(_row(step, FIRST, **extra))
    rows.append(_scalar(12480, FIRST, 0, "eval/loss"))
    for step in range(12000, 12486):
        extra = {}
        if step == 12000:
            extra["probe"] = {"head": {"module": "lm_head", "norm": 2.0}}
            extra["checkpoint"] = {"load": {"saved_after_step": 11999, "components": {"model": {}}}}
        if step == 12480:
            extra["training_loss"] = {"name": "objective", "value": "nan", "contributions": 1}
            extra["layers"] = {"blocks.0": {"mean": 0.0, "std": 1.0, "abs_max": 4.0, "zero_frac": 0.0},
                               "blocks.1": {"mean": 0.0, "std": 1.0, "abs_max": 2.0, "zero_frac": 0.0}}
            extra["grads"] = {"w0": 3.0, "w1": 2.0}
        rows.append(_row(step, SECOND, **extra))
        if twice and step == 12480:
            rows.append(_row(step, SECOND, scalars={"loss": 2.5},
                             layers={"blocks.0": {"mean": 0.0, "std": 1.0, "abs_max": 8.0, "zero_frac": 0.0},
                                     "blocks.1": {"mean": 0.0, "std": 1.0, "abs_max": 2.0, "zero_frac": 0.0}}))
    rows += [_scalar(12480, SECOND, 1, "eval/acc"), _scalar(20000, SECOND, 2, "eval/loss")]
    return rows


def _context(source, **arguments) -> dict:
    return mcp_context.get_step_context(source, arguments)


def _refused(source, **arguments) -> str:
    with pytest.raises(mcp_server.ToolError) as raised:
        mcp_context.get_step_context(source, arguments)
    return str(raised.value)


@pytest.fixture
def rolled(tmp_path) -> Path:
    return _write(tmp_path / "out", _rollback())


# --- Where: step 12,480 in two attempts -------------------------------------------------------------------------


def test_step_12480_in_two_attempts_defaults_to_the_run_as_it_stands_and_names_both(rolled):
    answer = _context(mcp_server.Source(rolled), step=12480)
    assert (answer["records"], answer["rank"]) == (str(rolled), 0)
    assert answer["requested"] == {"rank": None, "attempt": None, "occurrence": None}
    assert answer["location"] == {
        "rank": 0, "attempt": SECOND, "step": 12480, "occurrence": 1, "occurrences_at_step": 1,
        "previous_step_in_attempt": 12479,
        "attempts_at_step": [{"attempt": FIRST, "occurrences": 1, "superseded_from_step": 12000, "rolled_back": True},
                             {"attempt": SECOND, "occurrences": 1}]}
    assert answer["step_metrics"] == {
        "training_loss": {"name": "objective", "value": "nan", "contributions": 1}, "scalars": {"loss": 2.0},
        "lr": [0.001], "grad_norm": 1.0, "step_skipped": False}
    assert answer["batch_context"] == {
        "rank": 0, "attempt": SECOND, "step": 12480, "step_skipped": False, "microbatches": 1, "train_batches": 1,
        "batch_hash": "00000000000030c0", "references": [], "incomplete": ["references_unavailable"]}
    found = [i for i in answer["incidents_at_step"] if i["kind"] == "non_finite"]
    listed = {i["id"]: i for i in mcp_server.list_incidents(mcp_server.Source(rolled), {"rank": 0, "limit": 100})["incidents"]}
    assert found == [{**listed["non_finite@12480"],
                      "lookup": {"tool": "get_incident", "arguments": {"id": "non_finite@12480", "rank": 0}}}]
    assert all({k: v for k, v in i.items() if k != "lookup"} == listed[i["id"]] for i in answer["incidents_at_step"])
    assert "incidents_note" not in answer


def test_the_layer_and_parameter_changes_at_12480_against_12479_of_the_same_attempt(rolled):
    answer = _context(mcp_server.Source(rolled), step=12480)
    assert answer["layer_changes"] == {
        "layers_total": 2, "layers_returned": 2, "layers_omitted": 0, "missing_current": 0, "shed_for_size": 0,
        "top_k_requested": 10, "previous_step": 12479, "ranked_by": "abs_max",
        "top": [{"module": "blocks.0", "rank_bucket": "finite_ratio", "abs_max": 4.0, "prev_abs_max": 1.0,
                 "abs_max_ratio": 4.0, "abs_max_delta": 3.0, "std": 1.0, "prev_std": 1.0, "zero_frac": 0.0,
                 "prev_zero_frac": 0.0, "sharding_scope": "unknown"},
                {"module": "blocks.1", "rank_bucket": "finite_ratio", "abs_max": 2.0, "prev_abs_max": 2.0,
                 "abs_max_ratio": 1.0, "abs_max_delta": 0.0, "std": 1.0, "prev_std": 1.0, "zero_frac": 0.0,
                 "prev_zero_frac": 0.0, "sharding_scope": "unknown"}]}
    assert answer["parameter_changes"] == {
        "parameters_total": 2, "parameters_returned": 2, "parameters_omitted": 0, "missing_current": 0,
        "shed_for_size": 0, "top_k_requested": 10, "previous_step": 12479, "ranked_by": "grad_norm",
        "top": [{"parameter": "w0", "rank_bucket": "finite_ratio", "grad_norm": 3.0, "prev_grad_norm": 1.0,
                 "grad_norm_ratio": 3.0, "grad_norm_delta": 2.0, "sharding_scope": "unknown"},
                {"parameter": "w1", "rank_bucket": "finite_ratio", "grad_norm": 2.0, "prev_grad_norm": 2.0,
                 "grad_norm_ratio": 1.0, "grad_norm_delta": 0.0, "sharding_scope": "unknown"}]}
    assert answer["scope_note"] == SCOPE_WORDS.format(rank=0)


SCOPE_WORDS = ("Every number here is from rank {rank}'s own records, and nothing is combined from another rank:"
               " `rank_local_shard` marks a parameter whose values are over this rank's slice of it, as its slice"
               " label says, `unsharded` a value of a run of one rank, and `unknown` one whose records do not say"
               " which it is.")


def test_the_rolled_back_row_of_the_first_attempt_is_its_own_and_its_incidents_are_said_not_judged(rolled):
    answer = _context(mcp_server.Source(rolled), step=12480, attempt=FIRST)
    assert answer["requested"] == {"rank": None, "attempt": FIRST, "occurrence": None}
    place = answer["location"]
    assert (place["attempt"], place["superseded_from_step"], place["rolled_back"]) == (FIRST, 12000, True)
    assert answer["step_metrics"]["training_loss"]["value"] == 2.0
    assert [(e["module"], e["abs_max"], e["prev_abs_max"]) for e in answer["layer_changes"]["top"]] == [
        ("blocks.1", 2.0, 2.0), ("blocks.0", 1.0, 1.0)]
    assert answer["incidents_at_step"] == []
    assert answer["incidents_note"] == (
        f"This row is history a later attempt rolled back. The detectors judged the run as it stands, in which"
        f" attempt {SECOND} holds step 12480; only the kinds that read every attempt's rows can name attempt"
        f" {FIRST} at this step, and any such incident is listed here; an empty list is not a finding that this row is clean.")


def test_two_writes_in_one_attempt_default_to_the_last_written_as_a_default_series_shows_it(tmp_path):
    path = _write(tmp_path / "out", _rollback(twice=True))
    source = mcp_server.Source(path)
    series = mcp_server.get_series(source, {"name": "loss", "start": 12480, "end": 12480})
    assert (series["steps"], series["values"]["value"]) == ([12480, 12480], [2.0, 2.5])
    answer = _context(source, step=12480)
    assert (answer["location"]["occurrence"], answer["location"]["occurrences_at_step"]) == (2, 2)
    assert answer["step_metrics"]["scalars"] == {"loss": series["values"]["value"][-1]}
    assert answer["layer_changes"]["top"][0]["abs_max"] == 8.0
    first = _context(source, step=12480, occurrence=1)
    assert (first["location"]["occurrence"], first["step_metrics"]["scalars"]) == (1, {"loss": 2.0})
    assert first["layer_changes"]["top"][0]["abs_max"] == 4.0
    assert first["layer_changes"]["previous_step"] == answer["layer_changes"]["previous_step"] == 12479


def _relooped() -> list[dict]:
    """One attempt writes steps 1 to 10 (abs_max = the step), loads a save and writes 6 to 10 again (100 + step)."""
    rows = [_row(s, FIRST, layers={"m": {"mean": 0.0, "std": 1.0, "abs_max": float(s), "zero_frac": 0.0}})
            for s in range(1, 11)]
    rows += [_row(s, FIRST, layers={"m": {"mean": 0.0, "std": 1.0, "abs_max": 100.0 + s, "zero_frac": 0.0}})
             for s in range(6, 11)]
    return rows


def test_inside_an_attempt_that_rolled_back_within_itself_the_prior_step_is_the_write_before_it(tmp_path):
    source = mcp_server.Source(_write(tmp_path / "out", _relooped()))
    again = _context(source, step=8)
    assert (again["location"]["occurrence"], again["location"]["occurrences_at_step"]) == (2, 2)
    [entry] = again["layer_changes"]["top"]
    assert (entry["abs_max"], entry["prev_abs_max"], again["location"]["previous_step_in_attempt"]) == (108.0, 107.0, 7)
    [entry] = _context(source, step=8, occurrence=1)["layer_changes"]["top"]
    assert (entry["abs_max"], entry["prev_abs_max"]) == (8.0, 7.0)
    [entry] = _context(source, step=6)["layer_changes"]["top"]
    assert (entry["abs_max"], entry["prev_abs_max"]) == (106.0, 5.0)


def test_an_attempt_s_first_step_has_no_prior_step_though_another_attempt_wrote_the_one_below(rolled):
    answer = _context(mcp_server.Source(rolled), step=12000)
    assert answer["location"]["previous_step_in_attempt"] is None
    assert [(e["module"], e["rank_bucket"]) for e in answer["layer_changes"]["top"]] == [
        ("blocks.1", "no_previous_step"), ("blocks.0", "no_previous_step")]
    assert all("prev_abs_max" not in e for e in answer["layer_changes"]["top"])


def test_a_group_shown_by_another_rank_s_incident_is_placed_by_this_rank_s_own_batch():
    incident = {"kind": "duplicate_batches", "step": 5, "attempt": 7, "batch": {"rank": 1, "attempt": 7}}
    group = {"ranks": [0, 1], "incident_rank": 1,
             "batches_by_rank": [{"rank": 0, "attempt": 3}, {"rank": 1, "attempt": 7}]}
    assert mcp_context._named_attempt({"incident": incident, "group": group}, 0) == 3
    assert mcp_context._named_attempt({"incident": incident, "group": group}, 1) == 7
    assert mcp_context._named_attempt({"incident": incident, "group": {**group, "batches_by_rank": None}}, 0) is None
    assert mcp_context._named_attempt({"incident": {"kind": "k", "batch": {"attempt": 4}}, "rank": 0}, 0) == 4


# --- What: probe, save, evaluations -------------------------------------------------------------------------------


def test_the_last_probe_is_the_attempt_s_own_at_or_before_the_step(rolled):
    source = mcp_server.Source(rolled)
    assert _context(source, step=12480)["probe_context"] == {
        "probe_step": 12000, "attempt": SECOND, "steps_before_target": 480,
        "note": "The last probe of this attempt at or before step 12480 ran at step 12000; its values describe step"
                " 12000, not step 12480."}
    assert _context(source, step=12480, attempt=FIRST)["probe_context"]["probe_step"] == 12200
    assert _context(source, step=11995)["probe_context"] == {
        "probe_step": None, "attempt": FIRST,
        "note": f"Attempt {FIRST} wrote no probe at or before step 11995; its training rows begin at step 11995. No"
                " probe of another attempt is used."}


def test_the_prior_save_keeps_its_position_apart_from_where_it_was_logged(rolled):
    source = mcp_server.Source(rolled)
    assert _context(source, step=12480)["checkpoint_context"] == {
        "nearest_prior_save": {"saved_after_step": 11999, "logged_at_step": 12003, "attempt": FIRST, "via_load": True}}
    assert _context(source, step=12480, attempt=FIRST)["checkpoint_context"] == {
        "nearest_prior_save": {"saved_after_step": 11999, "logged_at_step": 12003, "attempt": FIRST}}
    assert _context(source, step=11999)["checkpoint_context"] == {
        "nearest_prior_save": None,
        "note": f"Attempt {FIRST} recorded no save before step 11999 and no load; its training rows begin at step"
                " 11995. No save of another attempt is used."}


def test_a_save_logged_after_the_step_it_followed_is_the_prior_save_of_a_step_between(tmp_path):
    rows = [_row(s, FIRST) for s in range(1, 11)]
    rows[8]["checkpoint"] = {"save": {"after_step": 6}}  # logged with step 9
    source = mcp_server.Source(_write(tmp_path / "out", rows))
    assert _context(source, step=7)["checkpoint_context"] == {
        "nearest_prior_save": {"saved_after_step": 6, "logged_at_step": 9, "attempt": FIRST}}


def test_a_late_evaluation_is_not_at_the_step_and_another_attempt_s_is_never_read(rolled):
    source = mcp_server.Source(rolled)
    assert _context(source, step=12480)["evaluations_at_step"] == [
        {"step": 12480, "seq": 1, "names": ["eval/acc"], "association": UNASSOCIATED}]
    assert _context(source, step=12480, attempt=FIRST)["evaluations_at_step"] == [
        {"step": 12480, "seq": 0, "names": ["eval/loss"], "association": UNASSOCIATED}]
    assert _refused(source, step=20000) == (
        "no training row of rank 0 at step 20000 is in the run as it stands. No other step or attempt is read in its"
        " place.")


def _real_resume(folder: Path, monkeypatch, how: str) -> Path:
    """Two attempts of a plain loop through the real capture: the first runs 16 steps and saves after step 9 (on step
    9's record); the second loads that save, by `init(..., resume_state=)` or by `start_step=10` and
    `checkpoint(state, event="load")`, and runs 8 steps from step 10. Neither load writes `saved_after_step`."""
    torch = pytest.importorskip("torch")
    import tensorquill

    monkeypatch.chdir(folder)
    torch.manual_seed(0)

    def train(steps, resume=None, save_after=None):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        extra = {}
        if resume is not None:
            model.load_state_dict(resume["model"])
            opt.load_state_dict(resume["optimizer"])
            extra = {"resume_state": resume} if how == "resume_state" else {"start_step": 10}
        session = tensorquill.init(model, run_id="resumed", quiet=True, capture="full", **extra)
        if resume is not None and how == "event":
            session.checkpoint(resume, event="load")
        saved = None
        for i in range(steps):
            loss = model(torch.randn(8, 4)).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i == save_after:
                saved = {"model": model.state_dict(), "optimizer": opt.state_dict(), "tensorquill": session.state_dict()}
                session.checkpoint(saved)
        session.close()
        return saved

    train(8, resume=train(16, save_after=9))
    path = next((folder / "tensorquill-out").glob("*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    [load] = [r for r in rows if (r.get("checkpoint") or {}).get("load")]
    assert load["step"] == 10 and "saved_after_step" not in load["checkpoint"]["load"]
    return path


def _attempts(path: Path) -> list[int]:
    return list(dict.fromkeys(json.loads(line)["attempt"] for line in path.read_text().splitlines()))


@pytest.mark.parametrize("how", ["resume_state", "event"])
def test_a_resume_that_loads_a_save_names_the_save_the_judge_resumes_from(tmp_path, monkeypatch, how):
    path = _real_resume(tmp_path, monkeypatch, how)
    first, second = _attempts(path)
    source = mcp_server.Source(path)
    for step in (10, 12, 17):
        answer = _context(source, step=step)
        assert answer["location"]["attempt"] == second
        assert answer["checkpoint_context"] == {
            "nearest_prior_save": {"saved_after_step": 9, "logged_at_step": 9, "attempt": first, "via_load": True}}
    assert _context(source, step=12, attempt=first)["checkpoint_context"] == {
        "nearest_prior_save": {"saved_after_step": 9, "logged_at_step": 9, "attempt": first}}
    assert _context(source, step=9)["checkpoint_context"]["nearest_prior_save"] is None


@needs_pyarrow
@needs_binary
def test_a_resume_that_loads_a_save_names_it_alike_from_a_store_the_server_wrote(tmp_path, monkeypatch):
    path = _real_resume(tmp_path, monkeypatch, "resume_state")
    first, second = _attempts(path)
    server = _Server(tmp_path / "store")
    try:
        _send(path, server.endpoint, "resumed")
    finally:
        server.close()
    stored = mcp_server.Source(tmp_path / "store" / "runs" / "resumed")
    for step in (10, 12):
        assert _context(stored, step=step)["checkpoint_context"] == {
            "nearest_prior_save": {"saved_after_step": 9, "logged_at_step": 9, "attempt": first, "via_load": True}}
        assert _context(stored, step=step)["checkpoint_context"] == _context(
            mcp_server.Source(path), step=step)["checkpoint_context"]


def _saves_and_loads(third_loads: bool) -> list[dict]:
    """Attempt 1 writes steps 1 to 10 and saves after step 5; attempt 2 loads with no `saved_after_step` and writes 6
    to 12, saving after step 9; attempt 3 starts at step 10, where attempt 2's save stands."""
    rows = [_row(s, 1) for s in range(1, 11)]
    rows[4]["checkpoint"] = {"save": {"after_step": 5, "components": {"model": {}}}}
    second = [_row(s, 2) for s in range(6, 13)]
    second[0]["checkpoint"] = {"load": {"components": {"model": {}}}}
    second[3]["checkpoint"] = {"save": {"after_step": 9, "components": {"model": {}}}}
    third = [_row(s, 3) for s in range(10, 15)]
    if third_loads:
        third[0]["checkpoint"] = {"load": {"components": {"model": {}}}}
    return rows + second + third


@pytest.mark.parametrize("third_loads", [False, True])
def test_a_later_attempt_reads_the_save_in_force_where_it_began_as_the_judge_reads_it(tmp_path, third_loads):
    source = mcp_server.Source(_write(tmp_path / "out", _saves_and_loads(third_loads)))
    saved = {"saved_after_step": 9, "logged_at_step": 9, "attempt": 2}
    assert _context(source, step=12)["checkpoint_context"] == ({"nearest_prior_save": {**saved, "via_load": True}}
                                                               if third_loads else {"nearest_prior_save": saved,
        "note": "Attempt 3 recorded no load where it began, at step 10; this is the save in force there, from which the"
                " resume checks judge it."})
    assert _context(source, step=8, attempt=2)["checkpoint_context"] == {
        "nearest_prior_save": {"saved_after_step": 5, "logged_at_step": 5, "attempt": 1, "via_load": True}}
    assert _context(source, step=11, attempt=2)["checkpoint_context"] == {
        "nearest_prior_save": {"saved_after_step": 9, "logged_at_step": 9, "attempt": 2}}


@pytest.mark.parametrize("through", ["function", "tool"])
def test_a_job_that_goes_back_to_an_older_save_is_given_that_save_not_the_newest_kept(tmp_path, through):
    """Attempt 1 saves after steps 9 and 14 and writes to step 17; attempt 2 loads the save after step 9 and starts at
    step 10. At step 12 the save in force is the one after step 9, though the save after step 14 was kept later."""
    rows = [_row(s, 1) for s in range(1, 18)] + [_row(s, 2) for s in range(10, 16)]
    rows[8]["checkpoint"] = {"save": {"after_step": 9, "components": {"model": {}}}}
    rows[13]["checkpoint"] = {"save": {"after_step": 14, "components": {"model": {}}}}
    rows[17]["checkpoint"] = {"load": {"components": {"model": {}}}}
    source = mcp_server.Source(_write(tmp_path / "out", rows))
    if through == "function":
        context = _context(source, step=12)["checkpoint_context"]
    else:
        reply, _ = _called(source, {"step": 12}, 512)
        context = json.loads(reply["result"]["content"][0]["text"])["checkpoint_context"]
    assert context == {"nearest_prior_save": {"saved_after_step": 9, "logged_at_step": 9, "attempt": 1, "via_load": True}}


def test_a_load_whose_save_the_records_do_not_hold_says_so_and_never_says_no_load(tmp_path):
    rows = [_row(s, 1) for s in range(1, 6)] + [_row(s, 2) for s in range(6, 9)]
    rows[5]["checkpoint"] = {"load": {"components": {"model": {}}}}
    source = mcp_server.Source(_write(tmp_path / "out", rows))
    assert _context(source, step=7)["checkpoint_context"] == {
        "nearest_prior_save": None,
        "note": "Attempt 2 recorded no save before step 7, and the save its load at step 6 started from is not in this"
                " rank's records before step 6, where its training rows begin. No other save is used."}
    fresh = [_row(s, 1) for s in range(0, 4)]
    fresh[0]["checkpoint"] = {"load": {"components": {"model": {}}}}
    source = mcp_server.Source(_write(tmp_path / "fresh", fresh))
    assert _context(source, step=2)["checkpoint_context"]["note"] == (
        "Attempt 1 recorded no save before step 2, and the save its load at step 0 started from is not in this"
        " rank's records before step 0, where its training rows begin. No other save is used.")


# --- The ranking --------------------------------------------------------------------------------------------------

CURRENT = {
    "n_nan": "nan", "z_nan2": float("nan"), "a_inf": "inf", "b_ninf": "-inf",
    "zb_small": 3.0, "zb_big": -5.0,
    "r_a": 8.0, "r_b": 4.0, "r_c": -4.0, "r_d": 4.0, "r_e": 10.0, "r_zero": 0.0,
    "p_missing": 2.0, "p_nan": 7.0, "p_inf": 1.0,
    "u_b": 0, "u_a": 0.0,
    "m_true": True, "m_str": "abc",
}
PREVIOUS = {
    "n_nan": 1.0, "z_nan2": 1.0, "a_inf": 1.0, "b_ninf": 1.0,
    "zb_small": 0.0, "zb_big": 0,
    "r_a": 4.0, "r_b": 2.0, "r_c": 2.0, "r_d": -2.0, "r_e": 1.0, "r_zero": 5.0,
    "p_nan": "nan", "p_inf": "inf",
    "u_b": 0.0, "u_a": 0,
    "m_true": 1.0, "m_str": 1.0, "m_gone": 1.0,
}
ORDER = ["n_nan", "z_nan2", "a_inf", "b_ninf", "zb_big", "zb_small", "r_e", "r_c", "r_d", "r_a", "r_b", "r_zero",
         "p_nan", "p_missing", "p_inf", "u_a", "u_b"]
BUCKETS = (["non_finite"] * 4 + ["zero_baseline_rise"] * 2 + ["finite_ratio"] * 6 + ["no_previous_step"] * 3
           + ["unchanged_zero"] * 2)


def test_every_bucket_and_tie_in_order():
    ranked, missing = mcp_context._ranked(CURRENT, PREVIOUS)
    assert [e["name"] for e in ranked] == ORDER
    assert [e["bucket"] for e in ranked] == BUCKETS
    assert missing == ["m_gone", "m_str", "m_true"]


def test_equal_ratio_ties_go_by_delta_then_current_then_name():
    ranked, _ = mcp_context._ranked(CURRENT, PREVIOUS)
    two = [(e["name"], e["ratio"], abs(e["delta"]), abs(e["value"])) for e in ranked if e.get("ratio") == 2.0]
    assert two == [("r_c", 2.0, 6.0, 4.0), ("r_d", 2.0, 6.0, 4.0), ("r_a", 2.0, 4.0, 8.0), ("r_b", 2.0, 2.0, 4.0)]


def test_a_zero_baseline_never_divides_and_carries_no_ratio():
    ranked, _ = mcp_context._ranked({"x": 3.0}, {"x": 0.0})
    assert ranked == [{"name": "x", "bucket": "zero_baseline_rise", "value": 3.0, "previous": 0.0, "delta": 3.0}]


def test_without_a_prior_row_every_finite_value_is_no_previous_step():
    ranked, missing = mcp_context._ranked({"a": 0.0, "b": -2.0, "c": "nan"}, None)
    assert [(e["name"], e["bucket"]) for e in ranked] == [
        ("c", "non_finite"), ("b", "no_previous_step"), ("a", "no_previous_step")]
    assert missing == []


def _two_steps(tmp_path: Path, current: dict, previous: dict, **more) -> Path:
    def layers(values):
        return {name: {"mean": 0.0, "std": 1.0, "abs_max": v, "zero_frac": 0.0} for name, v in values.items()}
    return _write(tmp_path / "out", [_row(1, FIRST, layers=layers(previous), **more),
                                     _row(2, FIRST, layers=layers(current), **more)])


def test_the_buckets_through_the_tool_with_exact_counts_after_top_k(tmp_path):
    numeric = {k: v for k, v in CURRENT.items() if k not in ("m_true", "m_str", "z_nan2", "p_inf")}
    before = {k: v for k, v in PREVIOUS.items() if k not in ("m_true", "m_str", "z_nan2", "p_inf")}
    source = mcp_server.Source(_two_steps(tmp_path, numeric, before))
    order = [n for n in ORDER if n not in ("z_nan2", "p_inf")]
    every = _context(source, step=2, top_k=32, include_parameters=False)["layer_changes"]
    assert [e["module"] for e in every["top"]] == order
    assert (every["layers_total"], every["layers_returned"], every["layers_omitted"], every["missing_current"]) == (
        16, 15, 1, 1)
    five = _context(source, step=2, top_k=5)["layer_changes"]
    assert [e["module"] for e in five["top"]] == order[:5]
    assert (five["layers_total"], five["layers_returned"], five["layers_omitted"]) == (16, 5, 11)
    [zero] = [e for e in every["top"] if e["module"] == "zb_big"]
    assert zero == {"module": "zb_big", "rank_bucket": "zero_baseline_rise", "abs_max": -5.0, "prev_abs_max": 0.0,
                    "abs_max_delta": -5.0, "std": 1.0, "prev_std": 1.0, "zero_frac": 0.0, "prev_zero_frac": 0.0,
                    "sharding_scope": "unknown"}


def test_names_without_a_current_value_are_listed_only_when_every_name_is_one(tmp_path):
    rows = [_row(1, FIRST, grads={"a": 1.0, "c": 2.0}), _row(2, FIRST, grads=None, update_rms={"b": 1.0})]
    rows[1].pop("grad_norms")
    answer = _context(mcp_server.Source(_write(tmp_path / "out", rows)), step=2, top_k=2)
    block = answer["parameter_changes"]
    assert block["ranked_by"] == "update_rms"
    assert [(e["parameter"], e["rank_bucket"]) for e in block["top"]] == [("b", "no_previous_step")]
    rows = [_row(1, FIRST, layers={"a": {"abs_max": 1.0}, "c": {"abs_max": 2.0}}),
            _row(2, FIRST, layers={"b": {"abs_max": None}, "a": {"abs_max": "x"}})]
    block = _context(mcp_server.Source(_write(tmp_path / "all", rows)), step=2, top_k=2)["layer_changes"]
    assert [(e["module"], e["rank_bucket"]) for e in block["top"]] == [("a", "missing_current"), ("b", "missing_current")]
    assert (block["layers_total"], block["layers_returned"], block["layers_omitted"], block["missing_current"]) == (
        3, 2, 1, 3)


@pytest.mark.parametrize("fields, metric, companions", [
    ({"grad_norms": {"w": 4.0}, "update_rms": {"w": 0.5}, "weight_norms": {"w": 9.0}}, "grad_norm",
     {"update_rms": 0.5, "prev_update_rms": 0.5, "weight_norm": 9.0, "prev_weight_norm": 9.0}),
    ({"grad_norms": None, "update_rms": {"w": 4.0}, "weight_norms": {"w": 9.0}}, "update_rms",
     {"weight_norm": 9.0, "prev_weight_norm": 9.0}),
    ({"grad_norms": None, "weight_norms": {"w": 4.0}}, "weight_norm", {}),
])
def test_parameters_are_ranked_by_grad_norm_then_update_rms_then_weight_norm(tmp_path, fields, metric, companions):
    rows = []
    for step, value in ((1, 2.0), (2, 4.0)):
        row = _row(step, FIRST)
        row.pop("grad_norms")
        for key, values in fields.items():
            if values is not None:
                row[key] = {"w": value} if key == dict(mcp_context.METRIC_FIELDS)[metric] else dict(values)
        rows.append(row)
    block = _context(mcp_server.Source(_write(tmp_path / "out", rows)), step=2)["parameter_changes"]
    assert block["ranked_by"] == metric
    assert block["top"] == [{"parameter": "w", "rank_bucket": "finite_ratio", metric: 4.0, f"prev_{metric}": 2.0,
                             f"{metric}_ratio": 2.0, f"{metric}_delta": 2.0, **companions,
                             "sharding_scope": "unknown"}]


def test_a_row_with_no_parameter_metric_ranks_none(tmp_path):
    rows = [_row(1, FIRST), _row(2, FIRST)]
    rows[1].pop("grad_norms")
    block = _context(mcp_server.Source(_write(tmp_path / "out", rows)), step=2)["parameter_changes"]
    assert block == {"parameters_total": 0, "parameters_returned": 0, "parameters_omitted": 0, "missing_current": 0,
                     "shed_for_size": 0, "top_k_requested": 10, "previous_step": 1, "ranked_by": None, "top": []}


def test_a_grad_norm_is_never_compared_with_the_prior_step_s_update_rms(tmp_path):
    rows = [_row(1, FIRST, grads=None, update_rms={"w": 1.0}), _row(2, FIRST, grads={"w": 4.0})]
    rows[0].pop("grad_norms")
    block = _context(mcp_server.Source(_write(tmp_path / "out", rows)), step=2)["parameter_changes"]
    assert block["top"] == [{"parameter": "w", "rank_bucket": "no_previous_step", "grad_norm": 4.0,
                             "sharding_scope": "unknown"}]


def test_switches_leave_a_list_out_and_top_k_and_switches_are_checked(rolled):
    source = mcp_server.Source(rolled)
    answer = _context(source, step=12480, include_layers=False, include_parameters=False)
    assert "layer_changes" not in answer and "parameter_changes" not in answer
    assert _refused(source, step=12480, top_k=0) == "`top_k` must be between 1 and 32, not 0."
    assert _refused(source, step=12480, top_k=33) == "`top_k` must be between 1 and 32, not 33."
    assert _refused(source, step=12480, include_layers="yes") == "`include_layers` must be true or false."
    assert _refused(source) == "`step` is required: the training step to read, as an incident's `step` gives it."
    assert _refused(source, step=-1) == "`step` must be 0 or more, not -1."


# --- Scope --------------------------------------------------------------------------------------------------------


def _scoped(tmp_path: Path, label: dict | None, world: int | None) -> dict:
    rows = [_row(s, FIRST, grads={"w.sharded": 1.0, "w.flat": 1.0, "w.unread": 1.0, "w.plain": 1.0})
            for s in (1, 2)]
    if label is not None:
        rows[0]["slices"] = {"v": 1, "launch": None, **label}
    path = _write(tmp_path / "out", rows)
    if world is not None:
        _world(path, world)
    answer = _context(mcp_server.Source(path), step=2)
    return {**{e["parameter"]: e["sharding_scope"] for e in answer["parameter_changes"]["top"]},
            **{e["module"]: e["sharding_scope"] for e in answer["layer_changes"]["top"]}}


LABEL = {"params": {"w.sharded": {"local": 2, "whole": 4, "ranks": [0, 1]}},
         "not_combined": {"w.flat": "flattened into one by its wrapper", "w.unread": _ev_whole.LAYOUT_NOT_READ_WORDS}}


def test_scope_comes_from_the_slice_label_and_the_world_size_never_from_a_name(tmp_path):
    assert _scoped(tmp_path / "a", LABEL, 2) == {"w.sharded": "rank_local_shard", "w.flat": "rank_local_shard",
                                                 "w.unread": "unknown", "w.plain": "unknown",
                                                 "blocks.0": "unknown", "blocks.1": "unknown"}
    assert set(_scoped(tmp_path / "b", None, 1).values()) == {"unsharded"}
    assert set(_scoped(tmp_path / "c", None, 2).values()) == {"unknown"}
    assert set(_scoped(tmp_path / "d", None, None).values()) == {"unknown"}


def test_the_label_slice_table_writes_for_a_layout_it_cannot_read_is_read_as_unknown(tmp_path):
    pytest.importorskip("torch")
    from tensorquill import distributed

    class Unreadable:
        def __getattr__(self, name):
            raise RuntimeError("no layout here")

    label = distributed.slice_table([("w.unread", Unreadable())])
    assert label == {"params": {}, "not_combined": {"w.unread": _ev_whole.LAYOUT_NOT_READ_WORDS}}
    assert label["not_combined"]["w.unread"] == "its layout could not be read"
    scopes = _scoped(tmp_path, {**label, "not_combined": {**label["not_combined"], "w.flat": distributed.FSDP1_WORDS}},
                     2)
    assert (scopes["w.unread"], scopes["w.flat"]) == ("unknown", "rank_local_shard")


# --- Refusals and the missing rank ------------------------------------------------------------------------------


def test_an_absent_attempt_is_refused_in_the_series_words_and_nothing_is_read_in_its_place(rolled):
    words = _refused(mcp_server.Source(rolled), step=12480, attempt=99)
    assert words == (f"rank 0 has no attempt 99 in {rolled}. Its attempts, in the order they were written in, are"
                     f" {FIRST} (superseded from step 12000), {SECOND} (active). No other attempt is read in its place.")
    assert words == str(pytest.raises(mcp_server.ToolError, mcp_series.get_series, mcp_server.Source(rolled),
                                      {"name": "loss", "attempt": 99}).value)


def test_an_unknown_occurrence_and_a_step_an_attempt_did_not_write_are_refused(rolled):
    source = mcp_server.Source(rolled)
    assert _refused(source, step=12480, occurrence=2) == (
        f"attempt {SECOND} of rank 0 holds 1 training row at step 12480, so it has no occurrence 2: occurrences are"
        " numbered from 1 in the order written. No other row is read in its place.")
    assert _refused(source, step=12490, attempt=SECOND) == (
        f"attempt {SECOND} of rank 0 wrote no training row at step 12490: its training rows run from step 12000 to"
        " step 12485. No other attempt is read in its place.")
    assert _refused(source, step=12490) == (
        f"no training row of rank 0 at step 12490 is in the run as it stands: attempt {FIRST} wrote it, and a later"
        " attempt rolled it back. No other step or attempt is read in its place.")


def test_a_missing_peer_is_an_answer_with_the_known_ranks_and_nothing_of_theirs(rolled):
    _world(rolled, 2)
    answer = _context(mcp_server.Source(rolled), step=12480, rank=1)
    assert answer == {
        "records": str(rolled), "requested": {"rank": 1, "attempt": None, "occurrence": None},
        "location": {"rank": 1, "step": 12480}, "available": False, "rank_status": "missing",
        "reason": f"rank 1 has no records in {rolled}; the ranks with records there are 0. Nothing of another rank is"
                  " given in its place.",
        "known_peer_ranks": [0]}


def test_a_rank_the_run_cannot_have_is_refused_as_the_series_refuses_it(rolled):
    _world(rolled, 2)
    words = _refused(mcp_server.Source(rolled), step=12480, rank=2)
    assert words == f"rank 2 is not in the capture {rolled}: it holds rank 0."
    assert words == str(pytest.raises(mcp_server.ToolError, mcp_series.get_series, mcp_server.Source(rolled),
                                      {"name": "loss", "rank": 2}).value)


def test_at_most_64_peers_are_named(tmp_path):
    rows = [_row(1, FIRST, rank=r) for r in range(70)]
    path = _write(tmp_path / "out", rows)
    answer = _context(mcp_server.Source(path), step=1, rank=99)
    assert answer["known_peer_ranks"] == list(range(64)) and answer["known_peer_ranks_omitted"] == 6


def test_an_evidence_file_with_no_records_beside_it_is_refused(tmp_path):
    path = tmp_path / "x.evidence.json"
    path.write_text(json.dumps({"run_id": RUN, "rank": 0, "incidents": [], "samples": []}))
    assert _refused(mcp_server.Source(path), step=1) == (
        f"get_step_context reads one step's own records, and the evidence file {path} has none beside it: its"
        " samples are not a step's records, so none is given in their place. Start the server on the .jsonl capture"
        " or the run folder, or with --records, to read a step.")


def test_saved_evidence_older_than_the_step_never_answers_an_empty_list_alone(tmp_path):
    rows = _rollback()
    folder = tmp_path / "out"
    path = _write(folder, [r for r in rows if not (r["attempt"] == SECOND and r["step"] >= 12400)])
    saved = folder / f"{RUN}.rank0.evidence.json"
    saved.write_text(json.dumps(ev.build_evidence(str(path))), encoding="utf-8")
    writer = sink.JsonlSink(path)
    writer.write([r for r in rows if r["attempt"] == SECOND and r["step"] >= 12400])
    writer.close()
    answer = _context(mcp_server.Source(saved), step=12480)
    assert answer["location"]["attempt"] == SECOND and answer["incidents_at_step"] == []
    assert answer["incidents_note"] == (
        f"The incidents here are those of the saved evidence {saved}, which does not say through which step it judged,"
        " and the records beside it can be newer than it; step 12480 may not be judged, so this step's incidents are"
        " not known, and the empty list is not a finding that the step is clean.")
    assert "non_finite@12480" in [i["id"] for i in _context(mcp_server.Source(path), step=12480)["incidents_at_step"]]


def _store(root: Path, rows: list[dict]) -> Path:
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from tensorquill.flight import records_to_batch

    run = root / "runs" / RUN
    for attempt in (FIRST, SECOND):
        training = [r for r in rows if r["attempt"] == attempt and r["schema_version"] == 1]
        folder = run / "rank=0" / f"attempt={attempt}"
        folder.mkdir(parents=True)
        pq.write_table(pa.Table.from_batches([records_to_batch(training)]),
                       folder / f"part-{training[0]['step']:08d}-{training[-1]['step']:08d}.parquet")
    return run


def test_a_store_without_pyarrow_is_refused_in_the_words_the_series_gives(tmp_path, monkeypatch):
    run = _store(tmp_path, [r for r in _rollback() if r["schema_version"] == 1])
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    words = _refused(mcp_server.Source(run), step=12480)
    assert words.startswith("reading a store's step records needs pyarrow")
    assert words == str(pytest.raises(mcp_server.ToolError, mcp_series.get_series, mcp_server.Source(run),
                                      {"name": "loss"}).value)


# --- Bounds: 500 hostile names at both margins ---------------------------------------------------------------------

HOSTILE = ["\"\\\x00\U0001F680" * 60 + f"<b>{i}</b>" for i in range(500)]


def _sent(source, arguments: dict, margin: int, request_id: str) -> tuple[dict, bytes]:
    """The answer as the server sends it: shed by `fits`, then made strict, cleaned and cut by the generic fitting."""
    def fits(payload):
        line = mcp_protocol._line(mcp_protocol._tool_reply(request_id, mcp_protocol._text(mcp_protocol._strict(payload)),
                                                           False))
        return len(line) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES

    answer = mcp_context.get_step_context(source, arguments, fits)
    sent = mcp_protocol.fit(mcp_protocol._private(mcp_protocol._strict(answer), mcp_protocol._own_paths(source)), fits)
    return sent, mcp_protocol._line(mcp_protocol._tool_reply(request_id, mcp_protocol._text(sent), False))


@pytest.mark.parametrize("margin", [256, 512])
def test_500_hostile_names_fit_the_line_with_exact_counts_after_shedding(tmp_path, margin):
    layers = {name: {"mean": 0.0, "std": 1.0, "abs_max": 1.0, "zero_frac": 0.0} for name in HOSTILE}
    grown = {name: {**layers[name], "abs_max": float(i + 2)} for i, name in enumerate(HOSTILE)}
    rows = [_row(1, FIRST, layers=layers, grads={n: 1.0 for n in HOSTILE}),
            _row(2, FIRST, layers=grown, grads={n: float(i + 2) for i, n in enumerate(HOSTILE)})]
    source = mcp_server.Source(_write(tmp_path / "out", rows))
    sent, line = _sent(source, {"step": 2, "top_k": 32}, margin, "x" * 300)
    assert len(line) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES
    assert "truncated" not in sent
    expected = [HOSTILE[i] for i in range(499, -1, -1)]  # ratio i + 2 over 1.0: the largest first
    for block, key, total in ((sent["layer_changes"], "layers", 500), (sent["parameter_changes"], "parameters", 500)):
        returned = block[f"{key}_returned"]
        assert 1 <= returned == len(block["top"]) < 32
        assert (block[f"{key}_total"], block[f"{key}_omitted"], block["shed_for_size"]) == (
            total, total - returned, 32 - returned)
        names = [e["module" if key == "layers" else "parameter"] for e in block["top"]]
        assert names == expected[:returned]
    assert abs(sent["layer_changes"]["layers_returned"] - sent["parameter_changes"]["parameters_returned"]) <= 1


def _counted(sent: dict) -> None:
    """Every count of the answer as sent says what the reply holds, and the generic cut cut nothing."""
    assert "truncated" not in sent
    for key, plural in (("layer_changes", "layers"), ("parameter_changes", "parameters")):
        block = sent[key]
        assert block[f"{plural}_returned"] == len(block["top"])
        assert block[f"{plural}_omitted"] == block[f"{plural}_total"] - len(block["top"])
        assert block["shed_for_size"] == min(block["top_k_requested"], block[f"{plural}_total"]) - len(block["top"])


@pytest.mark.parametrize("margin", [256, 512])
@pytest.mark.parametrize("width", [1300, 1500])
def test_names_the_sanitizer_lengthens_are_shed_as_sent_with_true_counts(tmp_path, margin, width):
    layers = [f"/tmp/{i}" for i in range(500)]
    parameters = [f"model.layers.{i}." + "w" * width for i in range(500)]
    rows = [_row(1, FIRST, layers={n: {"abs_max": 1.0, "std": 1.0, "zero_frac": 0.0} for n in layers},
                 grads={n: 1.0 for n in parameters}),
            _row(2, FIRST, layers={n: {"abs_max": float(i + 2), "std": 1.0, "zero_frac": 0.0} for i, n in enumerate(layers)},
                 grads={n: float(i + 2) for i, n in enumerate(parameters)})]
    source = mcp_server.Source(_write(tmp_path / "out", rows))
    for request_id in ("x" * 300, "x" * 32_900):
        sent, line = _sent(source, {"step": 2, "top_k": 32}, margin, request_id)
        assert len(line) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES
        _counted(sent)
        assert sent["layer_changes"]["top"][0]["module"] == "<redacted:private_path>"


@pytest.mark.parametrize("margin", [256, 512])
def test_every_list_of_the_answer_is_shed_as_sent_with_true_counts(tmp_path, margin):
    rows = []
    for attempt in range(1, 21):
        rows += [_row(1, attempt), _row(2, attempt, scalars={f"/tmp/s{i}/" + "v" * 150: 1.0 for i in range(200)})]
    rows += [{**_scalar(2, 20, seq, "x"), "scalars": {f"/tmp/e{seq}/{k}/" + "n" * 190: 1.0 for k in range(300)}}
             for seq in range(40)]
    source = mcp_server.Source(_write(tmp_path / "out", rows))
    sent, line = _sent(source, {"step": 2}, margin, "x" * 300)
    assert len(line) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES
    _counted(sent)
    assert len(sent["evaluations_at_step"]) + sent.get("evaluations_at_step_omitted", 0) == 40
    assert len(sent["location"]["attempts_at_step"]) + sent["location"].get("attempts_at_step_omitted", 0) == 20
    assert sent["location"]["attempt"] in [e["attempt"] for e in sent["location"]["attempts_at_step"]]
    metrics = sent["step_metrics"]
    assert len(metrics["scalars"]) + metrics.get("scalars_omitted", 0) == 200
    assert sent.get("evaluations_at_step_omitted", 0) > 0


def _fixed(folder: Path, length: int, name: str) -> Path:
    """A folder under `folder` in which `name` has a path of `length` characters: every answer shows the path of the
    file it read, so what fits one reply follows the length of the temporary folder's name."""
    made = folder / ("p" * (length - len(str(folder)) - len(name) - 2))
    made.mkdir()
    return made


def _kept(source) -> str:
    """What the source keeps of rank 0 (its records, its attempts' rows and its evidence), as text to compare."""
    records = source.rank_records(0, history=True)
    return json.dumps([records, source.attempt_history(records[0]), source.open(0)], sort_keys=True, default=repr)


def test_a_cut_of_the_logged_values_gives_the_same_reply_twice_and_the_series_keeps_both_steps(tmp_path):
    """Steps 1 and 2 each log 1,500 per-layer values. A call that has to leave some out leaves them out of its own
    copy: the same call again gives the same bytes, and the series of a value left out still has both steps."""
    names = {f"train/model.layers.{i // 8}.mlp.proj{i % 8}.grad_norm": 0.5 for i in range(1500)}
    shape = {"run_id": "w", "layers": {"a": {"abs_max": 1.0, "std": 1.0, "zero_frac": 0.0}}, "grads": {"p": 1.0}}
    rows = [_row(1, 1, scalars=dict(names), **shape), _row(2, 1, scalars=dict(names), **shape)]
    path = _write(_fixed(tmp_path, 200, "w.rank0.jsonl"), rows, name="w.rank0")
    assert len(str(path)) == 200
    source = mcp_server.Source(path)
    first, line = _called(source, {"step": 2}, 256, "r" * 178)
    again, line_again = _called(source, {"step": 2}, 256, "r" * 178)
    assert line_again == line
    metrics = json.loads(first["result"]["content"][0]["text"])["step_metrics"]
    assert (len(metrics["scalars"]), metrics["scalars_omitted"]) == (939, 561)
    left_out = "train/model.layers.187.mlp.proj3.grad_norm"
    assert left_out not in metrics["scalars"]
    series = mcp_server.get_series(source, {"name": left_out})
    assert (series["recorded"]["first_step"], series["recorded"]["last_step"], series["recorded"]["steps"]) == (1, 2, 2)


def _every_stage(folder: Path) -> Path:
    """40 attempts at step 5, the last with 300 layers and parameters of long names (30 of them NaN, so an incident
    is at the step), 150 logged values and 40 evaluations of 20 names each: a reply cut at every stage."""
    names = [f"/tmp/l{i}/" + "\"\\\x01<b>" * 40 for i in range(300)]
    rows = []
    for attempt in range(1, 41):
        for step in ((5, 6) if attempt < 40 else (4, 5)):
            last = attempt == 40 and step == 5
            layers = {n: {"abs_max": "nan" if last and i < 30 else float(i + step), "std": 1.0, "zero_frac": 0.0}
                      for i, n in enumerate(names)}
            scalars = {f"/tmp/s{j}/" + "v" * 110: 1.0 for j in range(150)} if last else {"loss": 1.0}
            rows.append(_row(step, attempt, layers=layers, grads={n: float(i + step) for i, n in enumerate(names)},
                             scalars=scalars))
    rows += [{**_scalar(5, 40, seq, "x"), "scalars": {f"/tmp/e{seq}/{k}/" + "n" * 190: 1.0 for k in range(20)}}
             for seq in range(40)]
    return _write(_fixed(folder, 200, f"{RUN}.rank0.jsonl"), rows)


def test_the_cut_changes_nothing_the_server_keeps_and_the_same_call_gives_the_same_bytes_at_every_stage(tmp_path):
    source = mcp_server.Source(_every_stage(tmp_path))
    whole = _context(source, step=5, top_k=32)
    before = _kept(source)
    reached = set()
    for request_id in (44_000, 46_000, 42_000, 40_000, 38_000, 33_000, 20_000, 300):
        reply, line = _called(source, {"step": 5, "top_k": 32}, 512, "r" * request_id)
        assert _called(source, {"step": 5, "top_k": 32}, 512, "r" * request_id)[1] == line
        assert _kept(source) == before
        sent = json.loads(reply["result"]["content"][0]["text"])
        _counted(sent)
        stages = {
            "ranked": sent["layer_changes"]["shed_for_size"] + sent["parameter_changes"]["shed_for_size"] > 0,
            "evaluations": sent.get("evaluations_at_step_omitted", 0) > whole.get("evaluations_at_step_omitted", 0),
            "incidents": sent.get("incidents_at_step_omitted", 0) > 0,
            "attempts": sent["location"].get("attempts_at_step_omitted", 0) > whole["location"].get(
                "attempts_at_step_omitted", 0),
            "scalars": sent["step_metrics"].get("scalars_omitted", 0) > 0}
        reached |= {stage for stage, cut in stages.items() if cut}
        for key in ("evaluations_at_step", "incidents_at_step"):
            assert len(sent[key]) + sent.get(f"{key}_omitted", 0) == len(whole[key]) + whole.get(f"{key}_omitted", 0)
        assert len(sent["step_metrics"]["scalars"]) + sent["step_metrics"].get("scalars_omitted", 0) == 150
    assert reached == {"ranked", "evaluations", "incidents", "attempts", "scalars"}
    assert _context(source, step=5, top_k=32) == whole


def test_a_step_of_2000_hostile_names_is_measured_a_bounded_number_of_times(tmp_path):
    """Each stage of the cut finds how much fits by halving: fewer than 3 + log2 of its choices size checks, so 2,000
    logged values and 500 layers and parameters under 200-byte names that grow as they are sent are measured at most
    40 times, not once for each value left out."""
    def hostile(i: int) -> str:
        return (f"\"\\\x01\U0001F680<b>{i}</b>" * 20).encode()[:200].decode("utf-8", "ignore")

    names = [hostile(i) for i in range(500)]
    rows = [_row(1, FIRST),
            _row(2, FIRST, scalars={hostile(10_000 + j): 1.0 for j in range(2000)},
                 layers={n: {"abs_max": float(i + 2), "std": 2.0, "zero_frac": 0.5} for i, n in enumerate(names)},
                 grads={n: float(i + 2) for i, n in enumerate(names)})]
    source = mcp_server.Source(_write(tmp_path / "out", rows))
    measured = []

    def fits(payload):
        measured.append(1)
        assert len(measured) <= 40, "measured once for each value left out"
        line = mcp_protocol._line(mcp_protocol._tool_reply("x" * 300, mcp_protocol._text(mcp_protocol._strict(payload)),
                                                           False))
        return len(line) + 1 + 256 <= mcp_protocol.MAX_ANSWER_BYTES

    answer = mcp_context.get_step_context(source, {"step": 2, "top_k": 32}, fits)
    assert answer["step_metrics"]["scalars_omitted"] > 0 and answer["step_metrics"]["scalars"]


def test_keys_the_sanitizer_makes_one_text_are_each_cleaned_once_and_numbered_as_before(monkeypatch):
    cleaned = []
    safe = mcp_protocol._safe

    def counted(text, own, names=None):
        cleaned.append(text)
        assert len(cleaned) <= 2000, "a key cleaned again for each number tried"
        return safe(text, own, names)

    monkeypatch.setattr(mcp_protocol, "_safe", counted)
    value = {f"/tmp/{i}/x": i for i in range(2000)}
    out = mcp_protocol._private(value, ())
    assert list(out) == ["<redacted:private_path>"] + [f"<redacted:private_path> #{n}" for n in range(2, 2001)]
    assert list(out.values()) == list(range(2000))
    assert len(cleaned) == 2000


@pytest.mark.parametrize("margin", [256, 512])
def test_the_missing_rank_answer_and_a_refusal_fit_the_line_under_a_long_id(rolled, margin):
    _world(rolled, 2)
    sent, line = _sent(mcp_server.Source(rolled), {"step": 12480, "rank": 1}, margin, "y" * 300)
    assert len(line) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES and sent["available"] is False
    words = _refused(mcp_server.Source(rolled), step=12480, attempt=99)
    error = mcp_protocol._tool_error("y" * 45_000, words, margin)
    assert len(mcp_protocol._line(error)) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES


# --- A store the real server wrote --------------------------------------------------------------------------------


def _send(path: Path, endpoint: str, run: str = RUN):
    from tensorquill import flight

    sender = flight.FlightSender(path, endpoint, run, 0, await_attempt=False)
    sender.close(timeout=30.0)
    assert sender.acked_offset == path.stat().st_size
    return sender


COMPARED = ("step_metrics", "layer_changes", "parameter_changes", "batch_context", "probe_context",
            "checkpoint_context", "evaluations_at_step", "scope_note")


@needs_pyarrow
@needs_binary
def test_a_store_the_server_wrote_gives_the_file_s_facts_where_it_keeps_them_and_no_second_write(tmp_path):
    """The rollback with 12,480 written twice by attempt 202, sent to a real server, then sent again from its first byte
    as a sender with no offset file does: the second sending is answered `replayed`, and the store holds attempt 202's
    first write of 12,480 alone."""
    path = _write(tmp_path / "out", _rollback(twice=True))
    server = _Server(tmp_path / "store")
    try:
        first = _send(path, server.endpoint)
        first.offset_path.unlink()
        again = _send(path, server.endpoint)
    finally:
        server.close()
    assert again.verdicts["replayed"] > 0
    run = tmp_path / "store" / "runs" / RUN
    stored, local = mcp_server.Source(run), mcp_server.Source(path)
    answer = _context(stored, step=12480)
    assert answer["location"]["occurrences_at_step"] == 1 and answer["location"]["occurrence"] == 1
    assert answer["location"]["occurrences_counted"] == "stored_rows_only"
    assert answer["location"]["occurrences_note"] == STORED_WORDS
    series = mcp_server.get_series(stored, {"name": "loss", "start": 12480, "end": 12480})
    assert series["values"]["value"] == [answer["step_metrics"]["scalars"]["loss"]] == [2.0]
    from_file = _context(local, step=12480, occurrence=1)
    assert {k: answer[k] for k in COMPARED} == {k: from_file[k] for k in COMPARED}
    assert answer["incidents_at_step"] == []
    assert answer["incidents_note"] == (
        "No judged report of rank 0 reaches step 12480: no report of this rank has been judged yet, so this step's"
        " incidents are not known, and the empty list is not a finding that the step is clean.")
    report = {"schema_version": 1, "source": "tensorquill-server", "run_id": RUN, "rank": 0, "attempt": SECOND,
              "last_step": 12470, "steps": 12471, "rebuilds": 0, "checked": list(ev.SERVER_KINDS),
              "thresholds": {name.lower(): value for name, value in vars(ev).items() if name.isupper()
                             and isinstance(value, (int, float)) and not isinstance(value, bool)},
              "moe_flagged": {"samples": 0, "last_step": None}, "incidents": [], "not_checked": []}
    report["thresholds"]["below_precision"] = ev.BELOW_PRECISION_SHOWN
    (run / "rank=0" / "incidents.json").write_text(json.dumps(report), encoding="utf-8")
    assert ev.read_server_report(run / "rank=0")["state"] == "behind"
    judged = _context(mcp_server.Source(run), step=12480)
    assert (judged["incidents_at_step"], judged["incidents_note"]) == ([], (
        "No judged report of rank 0 reaches step 12480: its report was judged through step 12470, so this step's"
        " incidents are not known, and the empty list is not a finding that the step is clean."))
    assert _context(mcp_server.Source(run), step=12470)["incidents_note"] == (
        "Rank 0's stored report is not current (behind): none of its incidents is given as the run's, so this step's"
        " incidents are not known, and the empty list is not a finding that the step is clean.")
    assert _context(stored, step=12480, attempt=FIRST)["location"]["rolled_back"] is True
    assert _refused(stored, step=12480, occurrence=2) == (
        f"attempt {SECOND} of rank 0 holds 1 training row at step 12480, so it has no occurrence 2: occurrences are"
        " numbered from 1 in the order written. No other row is read in its place. The store keeps an attempt's"
        " training row only when its step is above the last it kept for that attempt, so a training step written"
        " again is not stored and cannot be read here.")
    missing = _context(stored, step=12480, rank=1)
    assert (missing["available"], missing["rank_status"], missing["known_peer_ranks"]) == (False, "missing", [0])
    assert missing["look_next"] == [{"tool": "get_all_ranks_status", "arguments": {}}]
    said = json.dumps({**answer, "location": {k: v for k, v in answer["location"].items() if k != "occurrences_note"}})
    assert "replayed" not in said and "rows_not_newer" not in said


STORED_WORDS = ("Only stored rows are counted: the store keeps an attempt's training row only when its step is above"
                " the last it kept for that attempt, so a step written again is not stored, and a row the store did not"
                " keep, or a row sent again and answered as replayed, is no second write of this step.")


def test_no_value_is_a_float_strict_json_cannot_carry(rolled):
    json.dumps(_context(mcp_server.Source(rolled), step=12480), allow_nan=False)
    json.dumps(_context(mcp_server.Source(rolled), step=12480, attempt=FIRST), allow_nan=False)


# --- Through the server's dispatch ------------------------------------------------------------------------------


def _called(source, arguments: dict, margin: int, request_id: str = "x" * 300) -> tuple[dict, bytes]:
    reply = mcp_server.call_tool(source, request_id, {"name": "get_step_context", "arguments": arguments}, margin)
    line = json.dumps(reply, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    assert len(line) + 1 + margin <= mcp_protocol.MAX_ANSWER_BYTES
    return reply, line


@pytest.mark.parametrize("margin", [256, 512])
def test_through_the_server_the_reply_fits_and_says_what_it_holds(rolled, margin):
    reply, _ = _called(mcp_server.Source(rolled), {"step": 12480}, margin)
    assert reply["result"]["isError"] is False
    sent = json.loads(reply["result"]["content"][0]["text"])
    _counted(sent)
    assert (sent["location"]["attempt"], sent["location"]["occurrence"]) == (SECOND, 1)
    assert sent == json.loads(json.dumps(_context(mcp_server.Source(rolled), step=12480), allow_nan=False))


@pytest.mark.parametrize("margin", [256, 512])
def test_through_the_server_names_the_sanitizer_lengthens_keep_every_count_true(tmp_path, margin):
    layers = [f"/tmp/{i}" for i in range(500)]
    parameters = [f"model.layers.{i}." + "w" * 1300 for i in range(500)]
    rows = [_row(1, FIRST, layers={n: {"abs_max": 1.0} for n in layers}, grads={n: 1.0 for n in parameters}),
            _row(2, FIRST, layers={n: {"abs_max": "nan" if i < 40 else float(i + 2)} for i, n in enumerate(layers)},
                 grads={n: float(i + 2) for i, n in enumerate(parameters)})]
    source = mcp_server.Source(_write(tmp_path / "out", rows))
    whole = _context(source, step=2, top_k=32)
    for request_id in ("x" * 300, "x" * 32_900):
        reply, _ = _called(source, {"step": 2, "top_k": 32}, margin, request_id)
        sent = json.loads(reply["result"]["content"][0]["text"])
        _counted(sent)
        assert len(sent["incidents_at_step"]) + sent.get("incidents_at_step_omitted", 0) == len(
            whole["incidents_at_step"]) >= 1
        assert "<redacted:private_path>" in json.dumps(sent["layer_changes"]["top"][0])


def test_the_schema_names_every_argument_and_the_server_refuses_any_other_and_a_wrong_type(rolled):
    schema = next(t for t in mcp_server.TOOLS if t["name"] == "get_step_context")["inputSchema"]
    assert list(schema["properties"]) == ["step", "rank", "attempt", "occurrence", "top_k", "include_layers",
                                          "include_parameters"]
    assert (schema["required"], schema["additionalProperties"]) == (["step"], False)
    assert (schema["properties"]["top_k"]["minimum"], schema["properties"]["top_k"]["maximum"]) == (1, 32)
    source = mcp_server.Source(rolled)
    for arguments, words in (
            ({"step": 12480, "layer": 3}, "get_step_context takes no argument named 'layer'. It takes: step, rank,"
                                          " attempt, occurrence, top_k, include_layers, include_parameters."),
            ({"step": "ten"}, "`step` must be a whole number, not 'ten'."),
            ({"step": 12480, "top_k": 40}, "`top_k` must be between 1 and 32, not 40."),
            ({"step": 12480, "include_layers": "yes"}, "`include_layers` must be true or false."),
            ({}, "`step` is required: the training step to read, as an incident's `step` gives it.")):
        reply, _ = _called(source, arguments, 256)
        assert reply["result"]["isError"] is True and reply["result"]["content"][0]["text"] == words


@needs_pyarrow
@needs_binary
def test_over_stdio_a_store_the_server_wrote_and_the_records_give_the_same_step(tmp_path, start):  # noqa: F811
    """The server program started on the store's run folder and on the records file, each asked over its standard
    input and output: the same facts at step 12,480 but for what the store says of stored rows and of the incidents a
    judge has not reached."""
    needs_mcp()
    path = _write(tmp_path / "out", _rollback())
    server = _Server(tmp_path / "store")
    try:
        _send(path, server.endpoint)
    finally:
        server.close()
    replies = {}
    for name, where in (("store", tmp_path / "store" / "runs" / RUN), ("records", path)):
        reply = start(where).request("tools/call", {"name": "get_step_context", "arguments": {"step": 12480}})
        assert reply["result"]["isError"] is False
        print(name, json.dumps(reply))
        replies[name] = json.loads(reply["result"]["content"][0]["text"])
    stored, local = replies["store"], replies["records"]
    assert stored["location"].pop("occurrences_counted") == "stored_rows_only"
    assert stored["location"].pop("occurrences_note") == STORED_WORDS
    assert stored["location"] == local["location"] and stored["requested"] == local["requested"]
    assert {k: stored[k] for k in COMPARED} == {k: local[k] for k in COMPARED}
    assert stored["incidents_at_step"] == [] and stored["incidents_note"].startswith("No judged report of rank 0")
    assert "non_finite@12480" in [i["id"] for i in local["incidents_at_step"]]


def test_the_reply_cap_property_draws_this_tool():
    pytest.importorskip("hypothesis")
    import test_mcp_bounded_replies_property as cap

    assert "'get_step_context'" in repr(cap.CALLS) and "'get_step_context'" in repr(cap.STEP_CONTEXT)
