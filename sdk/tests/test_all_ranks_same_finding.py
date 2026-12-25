"""The all-ranks view groups the same finding of several ranks and says whether their numbers differ. A resume finding
names, in each of its changes, the rank and the attempts it was judged in, and a resume from a saved configuration
names the save it loaded, so two ranks of one job carry their own addresses there for one finding; a packed finding
on every rank is one finding, named by its kind, its step and the rule it breaks. Both are read here in the view of
local records files and in the view of a store's reports, where the judge writes an attempt on most rank incidents."""

from __future__ import annotations

import copy

import pytest

import tensorquill as tq
from tensorquill import evidence as ev
from tensorquill import judge as jd
from tensorquill import resume_config as rc
from tensorquill.sink import write_end_marker

import _guidance_data_cases as cases
from test_whole_norms_judge import Store

VIEWS = ("local records files", "a store's reports")
RESUME_KINDS = ("resume_lr_change", "resume_data_mismatch", "resume_config_mismatch", "resume_incomplete")
PACKED_KINDS = tuple(cases.PACKED_FIELDS)


def _attempt(rank: int, attempt: int) -> int:
    """The number `rank` gives its attempt `attempt`: its own session start, apart from every other rank's."""
    return 1766000000000 + 1000 * attempt + 7 * rank


def _loaded(entry: dict) -> object:
    return lambda s: entry if s == cases.RESUME_AT else {}


def _config(current: dict) -> list[dict]:
    """`cases.config_records` with `current` the configuration the resume runs with."""
    held = ("model", "optimizer", "rng", "data")
    return cases.resumed(lambda s: {}, _loaded(cases.config(cases.SAVED, current, *held)))


SAME = {
    "resume_lr_change": cases.lr_records,
    "resume_data_mismatch": cases.data_records,
    "resume_config_mismatch": cases.config_records,
    "resume_incomplete": cases.load_records,
}
OTHER = {
    "resume_lr_change": lambda: cases.resumed(lambda s: {"lr": cases.lr_at(s)},
                                              lambda s: {"lr": cases.lr_at(s - cases.RESUME_AT + 1)}),
    "resume_data_mismatch": lambda: cases.resumed(cases.hashed, lambda s: cases.hashed(s - 4)),
    "resume_config_mismatch": lambda: _config({**cases.CURRENT, "learning_rate": 2.5e-4}),
    "resume_incomplete": lambda: cases.resumed(lambda s: {}, _loaded({"checkpoint": {"load": cases.manifest(
        "model", "optimizer")}})),
}
MEASURED = {
    "resume_lr_change": "changes/0/resumed_lr",
    "resume_data_mismatch": "changes/0/matched_step",
    "resume_config_mismatch": "changes/0/differences",
    "resume_incomplete": "changes/0/findings",
}


def _on_rank(rows: list[dict], rank: int, saved_by: int | None = None) -> list[dict]:
    """`rows` as `rank` writes them, in its own attempts. A load that names its save names the one `saved_by` wrote
    (the rank itself when None), in that rank's own first attempt."""
    out = []
    for row in copy.deepcopy(rows):
        row.update(rank=rank, attempt=_attempt(rank, row["attempt"]), run_id="r")
        save = (((row.get("checkpoint") or {}).get("load") or {}).get("resume_config") or {}).get("checkpoint")
        if save is not None:
            writer = rank if saved_by is None else saved_by
            save.update(rank=writer, attempt=_attempt(writer, save["attempt"]))
        out.append(row)
    return out


def _view(tmp_path, monkeypatch, view: str, rows: dict[int, list[dict]]) -> dict:
    """The all-ranks view of `rows`, each rank's written by the JSON-lines sink and closed with its end marker, or
    stored by hand and judged."""
    if view == "local records files":
        folder = tmp_path / "records"
        folder.mkdir()
        for rank, own in rows.items():
            path = folder / f"r.rank{rank}.jsonl"
            sink = tq.JsonlSink(path)
            sink.write(own)
            sink.close()
            assert write_end_marker(path, run_id="r", rank=rank, attempt=own[-1]["attempt"], last_step=own[-1]["step"])
        return ev.all_ranks_evidence(folder)
    store = Store(tmp_path, monkeypatch, [r for own in rows.values() for r in own])
    monkeypatch.setattr(jd, "_read_footer", lambda part: None)
    store.restart()
    return ev.all_ranks_evidence(store.run)


def _groups(view: dict, kind: str) -> list[dict]:
    return [g for g in view["incident_groups"] if g["kind"] == kind]


def _found(rows: list[dict], kind: str) -> dict:
    [incident] = [i for i in tq.build_evidence(rows)["incidents"] if i["kind"] == kind]
    return incident


def _differing(left, right, path: str = "") -> set[str]:
    """The paths of the leaves at which two findings differ."""
    if isinstance(left, dict) and isinstance(right, dict):
        return {p for key in left.keys() | right.keys()
                for p in (_differing(left.get(key), right.get(key), f"{path}/{key}".lstrip("/"))
                          if key in left and key in right else {f"{path}/{key}".lstrip("/")})}
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return {p for index, pair in enumerate(zip(left, right)) for p in _differing(*pair, f"{path}/{index}")}
    return set() if left == right else {path}


ADDRESSES = {
    "resume_lr_change": {"changes/0/rank", "changes/0/attempt", "changes/0/previous_attempt"},
    "resume_data_mismatch": {"changes/0/rank", "changes/0/attempt", "changes/0/previous_attempt"},
    "resume_config_mismatch": {"changes/0/rank", "changes/0/attempt"},
    "resume_incomplete": {"changes/0/rank", "changes/0/attempt"},
}


@pytest.mark.parametrize("kind", RESUME_KINDS)
def test_two_ranks_resume_findings_with_equal_facts_differ_only_at_their_own_addresses(kind):
    rows = SAME[kind]()
    own, peer = _found(_on_rank(rows, 0, saved_by=0), kind), _found(_on_rank(rows, 1, saved_by=0), kind)
    assert _differing(own, peer) == ADDRESSES[kind]
    assert (own["changes"][0]["rank"], peer["changes"][0]["rank"]) == (0, 1)
    assert (own["changes"][0]["attempt"], peer["changes"][0]["attempt"]) == (_attempt(0, 2), _attempt(1, 2))
    more = _found(_on_rank(OTHER[kind](), 1, saved_by=0), kind)
    assert {p for p in _differing(own, more) if p.startswith(MEASURED[kind])}


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("kind", RESUME_KINDS)
def test_a_resume_finding_with_equal_facts_on_every_rank_has_numbers_that_do_not_differ(tmp_path, monkeypatch, kind,
                                                                                       view):
    """Each rank resumes in its own attempt; a load names the save rank 0 wrote, as every rank loads it."""
    rows = SAME[kind]()
    found = _view(tmp_path, monkeypatch, view, {rank: _on_rank(rows, rank, saved_by=0) for rank in (0, 1)})
    [group] = _groups(found, kind)
    assert (group["ranks"], group["on_all_judged_ranks"], group["numbers_differ"]) == ([0, 1], True, False)
    assert group["incident"]["changes"][0]["attempt"] == _attempt(group["incident_rank"], 2)


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("kind", RESUME_KINDS)
def test_a_resume_finding_whose_measured_number_differs_on_one_rank_still_reads_as_differing(tmp_path, monkeypatch,
                                                                                            kind, view):
    found = _view(tmp_path, monkeypatch, view, {0: _on_rank(SAME[kind](), 0, saved_by=0),
                                                1: _on_rank(OTHER[kind](), 1, saved_by=0)})
    [group] = _groups(found, kind)
    assert (group["ranks"], group["numbers_differ"]) == ([0, 1], True)


@pytest.mark.parametrize("view", VIEWS)
def test_each_rank_loading_the_save_another_rank_wrote_reads_as_differing(tmp_path, monkeypatch, view):
    """Rank 0 resumed from the save rank 1 wrote and rank 1 from the one rank 0 wrote: the rank a save names is a
    fact of the finding when it is not the rank's own."""
    rows = cases.config_records()
    found = _view(tmp_path, monkeypatch, view, {0: _on_rank(rows, 0, saved_by=1), 1: _on_rank(rows, 1, saved_by=0)})
    [group] = _groups(found, "resume_config_mismatch")
    assert (group["ranks"], group["numbers_differ"]) == ([0, 1], True)


def _packed(kind: str, violations: int = 2, **note) -> list[dict]:
    """`cases.packed_records(kind)` with `violations` places breaking the rule, each note given `note`."""
    rows = cases.packed_records(kind)
    field = cases.PACKED_FIELDS[kind]
    for row in rows:
        for held in row["data"]["packed"]:
            held.update(note)
            if held[field]["violations"]:
                held[field] = cases.comparison(held[field]["checked"], violations)
    return rows


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("kind", PACKED_KINDS)
def test_a_packed_finding_on_every_rank_is_one_group_with_numbers_that_do_not_differ(tmp_path, monkeypatch, kind,
                                                                                    view):
    found = _view(tmp_path, monkeypatch, view, {rank: _on_rank(_packed(kind), rank) for rank in (0, 1)})
    [group] = _groups(found, kind)
    assert (group["ranks"], group["on_all_judged_ranks"], group["numbers_differ"]) == ([0, 1], True, False)
    assert (group["step"], group["incident"]["mb"]) == (cases.PACKED_STEP, cases.PACKED_MB)
    assert group["incident"]["attempt"] == _attempt(group["incident_rank"], 1)
    assert "Only on some ranks" not in ev.incident_summary(found)


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("kind", PACKED_KINDS)
def test_a_packed_finding_whose_count_differs_on_one_rank_is_one_group_that_reads_as_differing(tmp_path, monkeypatch,
                                                                                              kind, view):
    found = _view(tmp_path, monkeypatch, view, {0: _on_rank(_packed(kind), 0), 1: _on_rank(_packed(kind, 1), 1)})
    [group] = _groups(found, kind)
    assert (group["ranks"], group["numbers_differ"]) == ([0, 1], True)
    assert group["incident"]["total_violations"] == 2


RULE = {
    "packed_position_mismatch": {"position_policy": "continuous"},
    "packed_first_token_supervised": {"alignment": "caller"},
    "packed_padding_supervised": {"alignment": "caller"},
}


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("kind", PACKED_KINDS)
def test_two_packed_findings_of_one_kind_against_another_rule_are_two_groups(tmp_path, monkeypatch, kind, view):
    """Rank 1 is checked against another position policy, or other target alignment, than rank 0 at the same step."""
    found = _view(tmp_path, monkeypatch, view, {0: _on_rank(_packed(kind), 0), 1: _on_rank(_packed(kind, **RULE[kind]), 1)})
    groups = _groups(found, kind)
    assert [(g["ranks"], g["on_all_judged_ranks"]) for g in groups] == [([0], False), ([1], False)]
    [name] = RULE[kind]
    assert [g["incident"][name] for g in groups] == [cases.packed_note(0)[name], RULE[kind][name]]
    assert "Only on some ranks" in ev.incident_summary(found)


def _own_save(rows: list[dict], rank: int, folder, saved: dict | None = None, after_step: int = cases.RESUME_AT - 1,
              world_size: int = 2) -> list[dict]:
    """`rows` on `rank`, whose resume at `cases.RESUME_AT` loads the save `rank` wrote itself beside the checkpoint at
    `folder`, as `resume_config.save_entry` and `load_entry` write and read one sidecar a rank, each with its own id."""
    target = folder / "step-5"
    target.mkdir(exist_ok=True)
    saved_entry = rc.save_entry(rc.as_snapshot(cases.SAVED if saved is None else saved), target, rank=rank,
                                world_size=world_size, attempt=_attempt(rank, 1), after_step=after_step)
    assert saved_entry["sidecar"] == "written"
    loaded = rc.load_entry(rc.as_snapshot(cases.CURRENT), target, rank=rank)
    assert (loaded["state"], loaded["checkpoint"]["rank"]) == ("read", rank)
    out = _on_rank(rows, rank)
    for row in out:
        if row["step"] == cases.RESUME_AT and row["attempt"] == _attempt(rank, 2):
            load = row.setdefault("checkpoint", {}).setdefault("load", cases.manifest("model", "optimizer", "rng", "data"))
            load["resume_config"] = copy.deepcopy(loaded)
    return out


def test_each_rank_s_own_save_differs_from_another_rank_s_only_at_its_own_addresses(tmp_path):
    rows = cases.config_records()
    own, peer = (_found(_own_save(rows, rank, tmp_path), "resume_config_mismatch") for rank in (0, 1))
    assert _differing(own, peer) == {"changes/0/rank", "changes/0/attempt", "changes/0/checkpoint/rank",
                                     "changes/0/checkpoint/attempt", "changes/0/checkpoint/id"}
    assert sorted(p.name for p in (tmp_path / "step-5").iterdir()) == ["tensorquill-config.rank0.json",
                                                                       "tensorquill-config.rank1.json"]


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("kind", RESUME_KINDS)
def test_a_resume_finding_with_each_rank_loading_its_own_save_and_equal_facts_does_not_differ(tmp_path, monkeypatch,
                                                                                             kind, view):
    """Every rank records its save and loads its own back: two sidecars, two ids, every fact equal."""
    rows = SAME[kind]()
    saves = tmp_path / "saves"
    saves.mkdir()
    found = _view(tmp_path, monkeypatch, view, {rank: _own_save(rows, rank, saves) for rank in (0, 1)})
    [group] = _groups(found, kind)
    assert (group["ranks"], group["on_all_judged_ranks"], group["numbers_differ"]) == ([0, 1], True, False)


@pytest.mark.parametrize("view", VIEWS)
def test_one_writer_named_with_two_ids_reads_as_differing(tmp_path, monkeypatch, view):
    """Both copies name the save rank 0 wrote, with another id: two saves, not one."""
    rows = cases.config_records()
    named = {rank: _on_rank(rows, rank, saved_by=0) for rank in (0, 1)}
    for row in named[1]:
        save = (((row.get("checkpoint") or {}).get("load") or {}).get("resume_config") or {}).get("checkpoint")
        if save is not None:
            save["id"] = "0f" * 8
    [group] = _groups(_view(tmp_path, monkeypatch, view, named), "resume_config_mismatch")
    assert (group["ranks"], group["numbers_differ"]) == ([0, 1], True)


OWN_SAVE_DIFFERS = {
    "after_step": {"after_step": cases.RESUME_AT - 2},
    "world_size": {"world_size": 4},
    "digest": {"saved": {**cases.SAVED, "weight_decay": 0.02}},
}


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("fact", OWN_SAVE_DIFFERS)
def test_each_rank_s_own_save_with_another_fact_on_one_rank_reads_as_differing(tmp_path, monkeypatch, fact, view):
    saves = tmp_path / "saves"
    saves.mkdir()
    rows = cases.config_records()
    found = _view(tmp_path, monkeypatch, view, {0: _own_save(rows, 0, saves),
                                                1: _own_save(rows, 1, saves, **OWN_SAVE_DIFFERS[fact])})
    [group] = _groups(found, "resume_config_mismatch")
    assert (group["ranks"], group["numbers_differ"]) == ([0, 1], True)


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("kind", PACKED_KINDS)
def test_a_packed_finding_first_seen_in_another_microbatch_on_one_rank_is_one_group_that_differs(tmp_path, monkeypatch,
                                                                                                kind, view):
    """Rank 1 breaks the rule in microbatch 0 of the step where rank 0 breaks it in microbatch 1."""
    other = _packed(kind)
    field = cases.PACKED_FIELDS[kind]
    for row in other:
        notes = row["data"]["packed"]
        if row["step"] == cases.PACKED_STEP:
            notes[0][field], notes[cases.PACKED_MB][field] = notes[cases.PACKED_MB][field], notes[0][field]
    found = _view(tmp_path, monkeypatch, view, {0: _on_rank(_packed(kind), 0), 1: _on_rank(other, 1)})
    [group] = _groups(found, kind)
    assert (group["ranks"], group["on_all_judged_ranks"], group["numbers_differ"]) == ([0, 1], True, True)
    assert group["incident"]["mb"] == cases.PACKED_MB
