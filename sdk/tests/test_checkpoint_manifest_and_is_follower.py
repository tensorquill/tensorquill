"""`Session.checkpoint_manifest` and `Session.is_follower`, the two public calls a framework integration (the Lightning
callback) makes for a checkpoint read before the session existed and for the optimizer that steps after another one
already ended the step. Each is held here in a plain loop with no framework.

- A load note taken with `tensorquill.data.load_manifest` before `init` and recorded with `checkpoint_manifest` is the
  load `checkpoint(state, event="load")` records after `init`, apart from `state_id`, which only `checkpoint` reads
  from the live optimizer; the evidence gives the same resume verdicts for a complete checkpoint and for one with its
  optimizer left out.
- `is_follower` is what the step account answers for an optimizer under automatic steps, False wherever no step was
  ended by another optimizer, and never raises.

Run on macOS with Python 3.12 and PyTorch 2.15.0, CPU only, Dec 19, 2026.
"""

from __future__ import annotations

import copy
import gc
import itertools
import threading
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.data import checkpoint_manifest, load_manifest
from tensorquill.disabled import DisabledSession
from tensorquill.sink import MemorySink

_VARYING = frozenset({"attempt", "ts", "closed_at", "step_time", "data_wait"})


def _without(value, names):
    """`value` with every key in `names` left out, at any depth."""
    if isinstance(value, dict):
        return {k: _without(v, names) for k, v in value.items() if k not in names}
    if isinstance(value, list):
        return [_without(v, names) for v in value]
    return value


def _attempt(state, way, steps, start):
    """One attempt of a plain loop with Adam; `way` says how the load of `state` is recorded: "note" takes
    `load_manifest` before `init` and records it with `checkpoint_manifest`, "call" calls `checkpoint` after
    `init`. Returns the records and what the loop would save at its end."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    note = None
    state = copy.deepcopy(state)
    if state is not None:
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if way == "note":
            note = load_manifest(state, model, model_state=state["model"])
    sink = MemorySink()
    session = tensorquill.init(model, run_id="note", sink=sink, heartbeat_seconds=None, start_step=start)
    if note is not None:
        session.checkpoint_manifest(note, event="load")
    elif state is not None:
        session.checkpoint(state, event="load", model_state=state["model"])
    for _ in range(steps):
        model(torch.randn(3, 4)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
    saved = {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
             "rng": torch.get_rng_state(), "dataloader": {"position": start + steps}, "step": start + steps}
    session.close()
    return sink.records, saved


@pytest.mark.parametrize("left_out", [(), ("optimizer",)])
def test_a_note_taken_before_init_records_the_load_checkpoint_records_but_its_state_id(left_out):
    first, saved = _attempt(None, None, 4, 0)
    state = {k: v for k, v in saved.items() if k not in left_out}
    by_note, _ = _attempt(state, "note", 4, 4)
    by_call, _ = _attempt(state, "call", 4, 4)
    assert [r["step"] for r in by_note] == [4, 5, 6, 7]
    assert ("state_id" in by_call[0]["checkpoint"]["load"]) is not bool(left_out)
    assert "state_id" not in by_note[0]["checkpoint"]["load"]
    assert _without(by_note, _VARYING | {"state_id"}) == _without(by_call, _VARYING | {"state_id"})
    judged = {way: _without(ev.build_evidence(first + second), _VARYING)
              for way, second in (("note", by_note), ("call", by_call))}
    assert judged["note"] == judged["call"]
    found = [i for i in judged["note"]["incidents"] if i["kind"] == "resume_incomplete"]
    if left_out:
        [incident] = found
        assert {"component": "optimizer", "finding": "missing"} in incident["changes"][0]["findings"]
    else:
        assert found == []


def _two(**options):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    lead = torch.optim.SGD(model[0].parameters(), lr=0.01)
    other = torch.optim.Adam(model[1].parameters(), lr=0.01)
    if callable(options.get("ends_step")):
        options["ends_step"] = options["ends_step"](lead, other)
    sink = MemorySink()
    session = tensorquill.init(model, sink=sink, heartbeat_seconds=None, **options)
    return model, lead, other, session, sink


def _iteration(model, lead, other, session, scaler=None, by_hand=False):
    """One batch: both optimizers step, the lead first; gives what `is_follower` said just before each step."""
    loss = model(torch.randn(3, 4)).pow(2).mean()
    said = []
    if scaler is not None:
        scaler.scale(loss).backward()
        said.append(session.is_follower(lead))
        scaler.step(lead)
        said.append(session.is_follower(other))
        scaler.step(other)
        scaler.update()
    else:
        loss.backward()
        said.append(session.is_follower(lead))
        lead.step()
        said.append(session.is_follower(other))
        other.step()
        if by_hand:
            session.step()
    lead.zero_grad()
    other.zero_grad()
    return said


def test_with_two_optimizers_the_one_that_steps_second_is_the_follower_from_the_first_steps_end():
    model, lead, other, session, sink = _two()
    assert (session.is_follower(lead), session.is_follower(other)) == (False, False)
    said = [_iteration(model, lead, other, session) for _ in range(3)]
    assert said == [[False, True]] * 3
    session.close()
    assert [r["step"] for r in sink.records] == [0, 1, 2]


@pytest.mark.parametrize("options", [
    {"auto_step": False},
    {"scaler": "scaler"},
    {"ends_step": lambda lead, other: other},
], ids=["manual_steps", "scaler", "ends_step"])
def test_is_follower_is_false_when_the_steps_are_not_ended_by_the_lead(options):
    scaler = torch.amp.GradScaler("cpu") if "scaler" in options else None
    if scaler is not None:
        options = {"scaler": scaler}
    model, lead, other, session, sink = _two(**options)
    said = [_iteration(model, lead, other, session, scaler, by_hand="auto_step" in options) for _ in range(3)]
    session.close()
    assert said == [[False, False]] * 3
    assert [r["step"] for r in sink.records] == [0, 1, 2]


def test_is_follower_is_false_after_a_flush_after_the_lead_is_freed_and_on_a_closed_session():
    model, lead, other, session, _ = _two()
    _iteration(model, lead, other, session)
    session.flush()
    assert session.is_follower(other) is False
    _iteration(model, lead, other, session)
    assert session.is_follower(other) is True
    del lead
    gc.collect()
    assert session.is_follower(other) is False
    session.close()
    assert session.is_follower(other) is False


def test_is_follower_on_a_session_whose_capture_stopped_and_on_a_disabled_session():
    model, lead, other, session, _ = _two()
    _iteration(model, lead, other, session)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.stop(RuntimeError("the caller's own code"))
    assert session.is_follower(other) is False
    session.close()
    off = tensorquill.init(nn.Linear(4, 1), enabled=False)
    assert isinstance(off, DisabledSession) and off.is_follower(other) is False


class _Unhashable(torch.optim.SGD):
    __hash__ = None


class _Slots:
    """Holds parameter groups and can be neither hashed by value nor weakly referenced."""

    __slots__ = ("param_groups",)
    __hash__ = None


def test_is_follower_never_raises_and_answers_as_the_step_account_does():
    """Something with no `param_groups` is no follower. One that cannot be hashed or weakly referenced answers as an
    optimizer that can, over the same parameters: a follower when it holds the model's."""
    model, lead, other, session, _ = _two()
    _iteration(model, lead, other, session)
    for given in (object(), {}, None, "optimizer", 3):
        assert session.is_follower(given) is False
    unhashable = _Unhashable(model[1].parameters(), lr=0.01)
    slots = _Slots()
    slots.param_groups = [{"params": list(model[1].parameters())}]
    elsewhere = _Slots()
    elsewhere.param_groups = [{"params": [nn.Parameter(torch.zeros(2))]}]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert session.is_follower(unhashable) is session.is_follower(other) is True
        assert session.is_follower(slots) is True
        assert session.is_follower(elsewhere) is False
        assert session.is_follower(torch.optim.SGD([nn.Parameter(torch.zeros(2))], lr=0.1)) is False
    session.close()


def test_is_follower_from_another_thread_never_raises():
    model, lead, other, session, _ = _two()
    said, raised, done = [], [], threading.Event()

    def ask():
        while not done.is_set():
            try:
                said.append(session.is_follower(other))
            except BaseException as error:  # noqa: BLE001
                raised.append(error)

    thread = threading.Thread(target=ask)
    thread.start()
    try:
        for _ in range(20):
            _iteration(model, lead, other, session)
    finally:
        done.set()
        thread.join()
    session.close()
    assert raised == [] and said and set(said) <= {False, True}


def _session():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = MemorySink()
    session = tensorquill.init(model, sink=sink, heartbeat_seconds=None)
    return model, optimizer, session, sink


def _step(model, optimizer):
    model(torch.randn(3, 4)).pow(2).mean().backward()
    optimizer.step()
    optimizer.zero_grad()


def test_a_save_note_is_placed_as_checkpoint_places_a_save():
    model, optimizer, session, sink = _session()
    _step(model, optimizer)
    note = checkpoint_manifest({"model": model.state_dict(), "optimizer": optimizer.state_dict()})
    session.checkpoint_manifest(note)
    _step(model, optimizer)
    session.checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, event="save")
    _step(model, optimizer)
    session.close()
    saves = {r["step"]: r["checkpoint"]["save"] for r in sink.records if "save" in r.get("checkpoint", {})}
    assert sorted(saves) == [0, 1]
    assert saves[0] == {**note, "after_step": 0}
    assert _without(saves[0], {"after_step", "state_id", "counters"}) == _without(
        saves[1], {"after_step", "state_id", "counters"})


def test_load_manifest_is_a_name_of_the_package_beside_checkpoint_manifest():
    assert tensorquill.load_manifest is load_manifest and tensorquill.checkpoint_manifest is checkpoint_manifest
    assert {"load_manifest", "checkpoint_manifest"} <= set(tensorquill.__all__)


def test_the_session_keeps_its_own_copy_and_never_writes_to_the_dict_given():
    model, optimizer, session, sink = _session()
    _step(model, optimizer)
    note = checkpoint_manifest({"model": model.state_dict()})
    given = copy.deepcopy(note)
    session.checkpoint_manifest(note)
    assert note == given and "after_step" not in note
    note["components"] = {"changed": True}
    note["added"] = 1
    _step(model, optimizer)
    session.checkpoint_manifest(note)
    _step(model, optimizer)
    session.close()
    saves = [r["checkpoint"]["save"] for r in sink.records if "save" in r.get("checkpoint", {})]
    assert saves == [{**given, "after_step": 0}, {**note, "after_step": 1}]


def test_a_load_note_goes_on_the_first_step_after_the_call():
    model, optimizer, session, sink = _session()
    _step(model, optimizer)
    note = load_manifest({"model": model.state_dict()}, model, model_state=model.state_dict())
    session.checkpoint_manifest(note, event="load")
    _step(model, optimizer)
    session.close()
    assert [("load" in r.get("checkpoint", {})) for r in sink.records] == [False, True]
    assert sink.records[1]["checkpoint"]["load"] == note


def test_a_save_note_from_another_thread_is_handed_to_the_training_thread():
    model, optimizer, session, sink = _session()
    _step(model, optimizer)
    note = checkpoint_manifest({"model": model.state_dict()})
    thread = threading.Thread(target=session.checkpoint_manifest, args=(note,))
    thread.start()
    thread.join()
    assert not any("save" in r.get("checkpoint", {}) for r in sink.records)
    _step(model, optimizer)
    _step(model, optimizer)
    session.close()
    saves = {r["step"]: r["checkpoint"]["save"] for r in sink.records if "save" in r.get("checkpoint", {})}
    assert saves == {0: {**note, "after_step": 0}}


@pytest.mark.parametrize("given", [[("model", {})], "note", None, 3])
def test_a_note_that_is_no_dict_is_refused_with_a_type_error(given):
    model, optimizer, session, _ = _session()
    with pytest.raises(TypeError, match="checkpoint_manifest\\(\\) takes the dict"):
        session.checkpoint_manifest(given)
    session.close()


def test_an_event_other_than_save_or_load_is_refused_as_checkpoint_refuses_it():
    model, optimizer, session, _ = _session()
    note = checkpoint_manifest({"model": model.state_dict()})
    with pytest.raises(ValueError) as by_note:
        session.checkpoint_manifest(note, event="restore")
    with pytest.raises(ValueError) as by_call:
        session.checkpoint({"model": model.state_dict()}, event="restore")
    assert str(by_note.value) == str(by_call.value) == 'event must be "save" or "load"'
    session.close()


def test_a_note_on_a_closed_or_stopped_session_or_with_capture_off_does_nothing():
    model, optimizer, session, sink = _session()
    _step(model, optimizer)
    session.close()
    written = list(sink.records)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert session.checkpoint_manifest({"components": {}}, event="load") is None
        assert session.checkpoint_manifest("not even a dict", event="restore") is None
    assert sink.records == written
    model, optimizer, session, sink = _session()
    _step(model, optimizer)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.stop(RuntimeError("the caller's own code"))
    session.checkpoint_manifest({"components": {}})
    assert session.checkpoint_manifest("not even a dict", event="restore") is None
    session.close()
    assert not any("save" in r.get("checkpoint", {}) for r in sink.records)
    off = tensorquill.init(nn.Linear(4, 2), enabled=False)
    assert off.checkpoint_manifest({"components": {}}, event="load") is None


def test_a_note_the_writer_cannot_encode_stops_capture_with_one_warning_and_never_raises(tmp_path):
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "odd.rank0.jsonl"
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(path), heartbeat_seconds=None, quiet=True)
    note = checkpoint_manifest({"model": model.state_dict()})
    note["odd"] = object()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _step(model, optimizer)
        session.checkpoint_manifest(note)
        for _ in range(3):
            _step(model, optimizer)
        session.close()
    said = [str(w.message) for w in caught]
    assert len(said) == 1 and "stopped capturing" in said[0], said
    assert path.with_name("odd.rank0.stop.json").exists()
    assert not path.with_name("odd.rank0.end.json").exists()


def _saved(model, optimizer, at):
    return {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
            "rng": torch.get_rng_state(), "dataloader": {"position": at}, "step": at}


def _record_save(session, way, state):
    if way == "checkpoint":
        session.checkpoint(state, event="save")
    else:
        session.checkpoint_manifest(checkpoint_manifest(state), event="save")


def _saves_on(records):
    """Each save on the records, as `(counters.step, after_step)`, with the records' steps that carry it."""
    found = []
    for record in records:
        held = record.get("checkpoint", {})
        for save in [*held.get("more_saves", []), *([held["save"]] if "save" in held else [])]:
            found.append((save["counters"]["step"], save["after_step"], record["step"]))
    return found


@pytest.mark.parametrize("way", ["checkpoint", "note"])
def test_a_save_before_the_first_step_then_a_later_save_raises_nothing_and_both_are_recorded(way):
    model, optimizer, session, sink = _session()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _record_save(session, way, {"model": model.state_dict(), "step": 100})
        _step(model, optimizer)
        _record_save(session, way, {"model": model.state_dict(), "step": 101})
        session.close()
    saves = sorted(_saves_on(sink.records))
    assert [(tag, after) for tag, after, _ in saves] == [(100, None), (101, 0)]


@pytest.mark.parametrize("way", ["checkpoint", "note"])
@pytest.mark.parametrize("flushed", [False, True])
def test_close_warns_once_when_a_pending_save_has_no_step_to_carry_it(way, flushed):
    model, optimizer, session, sink = _session()
    if flushed:
        _step(model, optimizer)
        session.flush()
    _record_save(session, way, {"model": model.state_dict(), "step": 100})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.close()
        session.close()
    assert not _saves_on(sink.records)
    [message] = [str(w.message) for w in caught if "checkpoint save" in str(w.message)]
    assert "no step in memory" in message
    assert ("after steps 0" if flushed else "before the first step") in message


@pytest.mark.parametrize("way", ["checkpoint", "note"])
@pytest.mark.parametrize("flushed", [False, True])
def test_a_pending_save_and_a_handed_save_are_both_kept_or_left_out_with_one_warning(way, flushed):
    model, optimizer, session, sink = _session()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _record_save(session, way, {"model": model.state_dict(), "step": 100})
        worker = threading.Thread(target=_record_save, args=(session, way, {"model": model.state_dict(), "step": 101}))
        worker.start()
        worker.join()
        if flushed:
            session.flush()
        else:
            _step(model, optimizer)
        session.close()
    said = [str(w.message) for w in caught if "checkpoint save" in str(w.message)]
    if flushed:
        assert not _saves_on(sink.records)
        assert len(said) == 1 and "before the first step" in said[0] and "None" not in said[0]
    else:
        assert _saves_on(sink.records) == [(100, None, 0), (101, None, 0)]
        assert not said


@pytest.mark.parametrize("way", ["checkpoint", "note"])
def test_a_second_save_before_the_first_step_warns_and_keeps_the_newer_one(way):
    model, optimizer, session, sink = _session()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for tag in (100, 101):
            _record_save(session, way, {"model": model.state_dict(), "step": tag})
        _step(model, optimizer)
        session.close()
    assert _saves_on(sink.records) == [(101, None, 0)]
    [message] = [str(w.message) for w in caught if "checkpoint save" in str(w.message)]
    assert "replaced" in message and "before the first step" in message


@pytest.mark.parametrize("way", ["checkpoint", "note"])
def test_every_order_of_saves_and_steps_puts_each_kept_save_on_one_record_once(way):
    """Every order of saves and steps up to five calls long, then `close()`, with warnings as errors: nothing raises,
    and every save that no later save after the same step replaced is on exactly one record, once, with the step it
    followed (None before the first step). Two saves after one step keep the newer, as they always have."""
    for length in range(1, 6):
        for calls in itertools.product(("save", "step"), repeat=length):
            model, optimizer, session, sink = _session()
            kept = {}
            steps = 0
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                for at, call in enumerate(calls):
                    if call == "step":
                        _step(model, optimizer)
                        steps += 1
                    else:
                        _record_save(session, way, {"model": model.state_dict(), "step": at})
                        kept[steps - 1 if steps else None] = at
                session.close()
            expected = sorted((at, after) for after, at in kept.items()) if steps else []
            found = sorted((tag, after) for tag, after, _ in _saves_on(sink.records))
            assert found == expected, calls
            ev.build_evidence(sink.records)


def test_a_save_before_the_first_step_displaced_later_goes_on_the_oldest_record_free_of_a_save(tmp_path):
    """The early save rides the first step's record; a save that names that step later (`after_step=0`, as one that
    completed in the background does) takes the record, and the early save goes on the oldest later record that
    carries no save, not the newest and not under `more_saves`."""
    model, optimizer, session, sink = _session()
    session.checkpoint({"model": model.state_dict(), "step": 100}, event="save")
    for _ in range(3):
        _step(model, optimizer)
    torch.save(optimizer.state_dict(), tmp_path / "optimizer.pt")
    session.checkpoint_files(tmp_path, after_step=0)
    session.close()
    held = {r["step"]: r.get("checkpoint") for r in sink.records if "step" in r and r.get("seq") is None}
    assert held[0]["save"]["after_step"] == 0 and "more_saves" not in held[0]
    assert held[1]["save"]["after_step"] is None and held[1]["save"]["counters"]["step"] == 100
    assert held[2] is None


def _resumed_records(early, left_out):
    """Two attempts with Adam: the first saves before its first step when `early`, steps once and saves, which takes
    the early save's place on the step's record; the second loads that last save, with `left_out` left out of what it
    loads, and steps twice."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    first = MemorySink()
    session = tensorquill.init(model, run_id="early", sink=first, heartbeat_seconds=None)
    if early:
        session.checkpoint(_saved(model, optimizer, 0), event="save")
    _step(model, optimizer)
    saved = _saved(model, optimizer, 1)
    session.checkpoint(saved, event="save")
    session.close()
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loaded = {k: v for k, v in saved.items() if k not in left_out}
    model.load_state_dict(loaded["model"])
    if "optimizer" in loaded:
        optimizer.load_state_dict(loaded["optimizer"])
    second = MemorySink()
    session = tensorquill.init(model, run_id="early", sink=second, heartbeat_seconds=None, start_step=1)
    session.checkpoint(loaded, event="load", model_state=loaded["model"])
    for _ in range(2):
        _step(model, optimizer)
    session.close()
    return first.records + second.records


@pytest.mark.parametrize("left_out", [(), ("optimizer",)])
def test_a_resume_from_the_newest_save_is_judged_as_without_a_save_before_the_first_step(left_out):
    with_early, without = _resumed_records(True, left_out), _resumed_records(False, left_out)
    assert sorted((tag, after) for tag, after, _ in _saves_on(with_early)) == [(0, None), (1, 0)]
    judged = {name: _without(ev.build_evidence(records), _VARYING)
              for name, records in (("with", with_early), ("without", without))}
    assert judged["with"]["incidents"] == judged["without"]["incidents"]
    found = [i for i in judged["with"]["incidents"] if i["kind"] == "resume_incomplete"]
    if left_out:
        [incident] = found
        assert {"component": "optimizer", "finding": "missing"} in incident["changes"][0]["findings"]
    else:
        assert found == []


@pytest.mark.parametrize("saved", [0, 12475, None])
def test_a_mapping_load_reports_the_step_of_the_save_only_when_given(tmp_path, saved):
    from test_rank_file_report import _report

    path = tmp_path / "resume.rank0.jsonl"
    model = nn.Linear(2, 1)
    state = {"model": model.state_dict(), "step": 12476}
    with tensorquill.init(model, run_id="resume", sink=tensorquill.JsonlSink(path),
                          start_step=12475, auto_step=False) as session:
        session.step()
        session.checkpoint(state)
    with tensorquill.init(model, run_id="resume", sink=tensorquill.JsonlSink(path),
                          start_step=12476, auto_step=False) as session:
        session.checkpoint(state, event="load", after_step=saved)
        session.step()
    _, record = tensorquill.load_records(path)
    load = record["checkpoint"]["load"]
    assert record["step"] == 12476 and "after_step" not in load
    assert ("saved_after_step" in load) == (saved is not None)
    assert load.get("saved_after_step") == saved
    report = _report(path)
    _, attempt = report["attempts"]
    assert attempt["resume_source"] == "not_recorded"
    assert attempt["resumed_from_saved_after_step"] == saved
    save, event = report["provenance"]["checkpoints"]["value"]
    assert (save["event"], save["saved_after_step"]) == ("save", 12475)
    assert (event["event"], event["step"], event.get("saved_after_step")) == ("load", 12476, saved)


def test_the_step_of_a_loaded_mapping_is_separate_from_the_step_that_loads_it():
    model, optimizer, session, sink = _session()
    state = {"model": model.state_dict()}
    with session:
        _step(model, optimizer)
        _step(model, optimizer)
        session.checkpoint(state, event="load", after_step=0)
        session.checkpoint(state)
        _step(model, optimizer)
        _step(model, optimizer)
        session.checkpoint(state, event="load", after_step=1)
    save = sink.records[1]["checkpoint"]["save"]
    assert save["after_step"] == 1 and save["after_load"] is True and "saved_after_step" not in save
    assert sink.records[2]["checkpoint"]["load"]["saved_after_step"] == 0
    final = sink.records[3]["checkpoint"]["load"]
    assert (final["saved_after_step"], final["after_step"]) == (1, 3)


def test_only_a_mapping_load_accepts_a_save_step_and_it_must_be_a_nonnegative_integer():
    model, optimizer, session, sink = _session()
    state = {"model": model.state_dict()}
    with session:
        for bad in (False, -1, 2.0):
            with pytest.raises(TypeError) as error:
                session.checkpoint(state, event="load", after_step=bad)
            assert str(error.value) == (f"after_step= takes the step a checkpoint followed, a whole number from 0, "
                                        f"not {bad!r}")
        with pytest.raises(ValueError) as error:
            session.checkpoint(state, after_step=0)
        assert str(error.value) == 'after_step= on checkpoint() names the save to load. Pass event="load".'
        _step(model, optimizer)
    assert "checkpoint" not in sink.records[0]
    assert session.checkpoint(state, event="load", after_step=-1) is None
    off = tensorquill.init(model, enabled=False)
    assert off.checkpoint(state, event="load", after_step=-1) is None


def test_mapping_checkpoint_folder_keeps_identity():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    note = load_manifest(state, model)
    before = copy.deepcopy(note)
    sink = MemorySink()
    with tensorquill.init(model, sink=sink) as session:
        session.checkpoint_manifest(note, event="load", folder="s3://user:key@bucket/run?q=secret#part")
        for folder in ("saves", None):
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()
            session.checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, folder=folder)
    assert note == before
    first, second = (row["checkpoint"] for row in sink.records)
    assert first["load"] == {**note, "folder": "s3://bucket/run", "folder_removed": ["userinfo", "query", "fragment"]}
    assert first["save"]["folder"] == "saves" and "folder" not in second["save"]
    assert first["save"]["state_id"] == second["save"]["state_id"]
    assert first["save"]["shares_live"] == second["save"]["shares_live"]


def test_two_reported_checkpoint_folders_keep_both_destinations():
    from tensorquill.data_checks import record_saves

    sink = MemorySink()
    model = nn.Linear(1, 1)
    with tensorquill.init(model, sink=sink, auto_step=False) as session:
        for folder in ["before", "early"]:
            session.checkpoint({"model": model.state_dict()}, folder=folder)
        session.step()
        for folder in ["first", "second"]:
            session.checkpoint({"model": model.state_dict()}, folder=folder)
        session.step()
    saved = [s for r in sink.records for s in record_saves(r)]
    assert sorted(s["folder"] for s in saved) == ["before", "early", "first", "second"]
    assert [s["after_step"] for s in saved if s["folder"] in ("first", "second")] == [0, 0]


def test_known_destinations_need_no_disclosed_folder_to_keep_both_saves(tmp_path):
    from tensorquill.data_checks import record_saves

    model, optimizer, session, sink = _session()
    _step(model, optimizer)
    session.checkpoint({"model": model.state_dict(), "step": 1}, path=tmp_path / "private.ckpt")
    session.checkpoint_files(tmp_path, event="save")
    session.close()
    saves = list(record_saves(sink.records[0]))
    assert len(saves) == 2 and "model" in saves[0]["components"]
    assert all("folder" not in note for note in saves)

    for before_first in (False, True):
        for disclosed in (None, 1, 2):
            sink = MemorySink()
            with tensorquill.init(nn.Linear(1, 1), sink=sink, auto_step=False) as session:
                if not before_first:
                    session.step()
                for n in (1, 2):
                    note = {"components": {}, "counters": {"step": n}}
                    if n == disclosed:
                        session.checkpoint_manifest(note, folder="/public/shown")
                    else:
                        session.checkpoint_manifest({**note, "folder": f"/home/hidden{n}"})
                if before_first:
                    session.step()
            prepared = list(record_saves(sink.records[0]))
            assert [save["counters"] for save in prepared] == [{"step": 1}, {"step": 2}]
            for n, save in enumerate(prepared, 1):
                assert save["after_step"] == (None if before_first else 0)
                if n == disclosed:
                    assert save["folder"] == "/public/shown"
                else:
                    assert "folder" not in save


def test_only_explicit_consent_records_clean_checkpoint_folders(tmp_path):
    sink = MemorySink()
    folder = "s3://user:hidden@bucket/run;hidden?signature=hidden#hidden"
    note = {"components": {}, "folder": folder, "folder_removed": ["hidden"]}
    with tensorquill.init(nn.Linear(1, 1), sink=sink, auto_step=False) as session:
        session.checkpoint_files(tmp_path, event="load", record_folder="false")
        session.step()
        session.checkpoint_files(tmp_path, record_folder=True)
        session.checkpoint_manifest(note, event="load")
        session.step()
        session.checkpoint_files(folder, record_folder=True)
        session.checkpoint_manifest(note, event="load", folder=folder)
        session.step()
        session.checkpoint_files("s3://bucket/ghp_hidden", record_folder=True)
    first, second, third = (row["checkpoint"] for row in sink.records)
    assert "folder" not in first["load"]
    assert first["save"]["folder"] == str(tmp_path)
    assert second["load"] == {"components": {}}
    assert note["folder"] == folder and note["folder_removed"] == ["hidden"]
    for event in (second["save"], third["load"]):
        assert event["folder"] == "s3://bucket/run"
        assert event["folder_removed"] == ["userinfo", "params", "query", "fragment"]
    assert third["save"]["folder"] == "<redacted:credential>"
    assert "hidden" not in str(sink.records)

    for location, safe in (("s3:/bucket/train?X-Amz-Signature=hidden", "<redacted:unparseable_uri>"),
                           ("https:/alice:hidden@bucket/train?sig=hidden", "<redacted:unparseable_uri>"),
                           ("file:///tmp/step-9?sig=hidden", "file:///tmp/step-9"),
                           ("//alice:p@bucket/run?X-Amz-Signature=hidden#part", "//bucket/run"),
                           ("'//alice:p@bucket/run'", "'//bucket/run'"),
                           ("\ufeff//alice:p@bucket/run", "\ufeff//bucket/run"),
                           ("//server/share/my run", "//server/share/my run"),
                           (r"\\server\share\step-9", r"\\server\share\step-9")):
        sink = MemorySink()
        with tensorquill.init(nn.Linear(1, 1), sink=sink, auto_step=False) as session:
            session.checkpoint_manifest(note, event="load", folder=location)
            session.step()
        load = sink.records[0]["checkpoint"]["load"]
        assert load["folder"] == safe
        if location.startswith(("'", "\ufeff")):
            assert load["folder_removed"] == ["userinfo_or_path"]
        assert "hidden" not in str(sink.records)

    class Broken:
        name = "archive"

        @staticmethod
        def file_component(filename):
            raise RuntimeError("s3://" + "hidden" * 40 + "@bucket/copy?sig=hidden")

    sink = MemorySink()
    (tmp_path / "weights.blob").touch()
    with pytest.warns(RuntimeWarning, match="archive.*RuntimeError") as notices:
        with tensorquill.init(nn.Linear(1, 1), sink=sink, auto_step=False, checkpoint_readers=[Broken]) as session:
            session.checkpoint_files(tmp_path, event="load")
            session.step()
    assert "hidden" not in str(notices[0].message)
    assert "hidden" not in str(sink.records)
    assert sink.records[0]["checkpoint"]["load"]["contents"]["state"] == "unavailable"
