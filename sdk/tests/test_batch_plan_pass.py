"""What a plain PyTorch loop's notes hold where a batch, its sample indices or its reference are awkward to read: rows
only of a batch that was read to its end, and the indices whatever holds them. And where its pass ends when an update
was taken back, or when the last batch is trained in parts."""
import json
import warnings

import pytest
import torch
from torch.utils.data import DataLoader

import tensorquill as tq
from test_batch_plan_capture import Points, Text, Texts, start, states, steps

FIELDS = {str(i): ["a", "b"] for i in range(256)}


class Unread(dict):
    """A batch whose values cannot be read."""

    def values(self):
        raise RuntimeError("no values")


@pytest.mark.parametrize("inputs,rows", [
    ({"text": ["a", "b", "c", "d"]}, 4),
    ({"text": ["a", "b", "c", "d"], "x": torch.empty(4, 3)}, 4),
    ({**FIELDS, "x": torch.empty(2, 3)}, None),
    ({"x": torch.empty(4, 3), **FIELDS, "y": torch.empty(2, 3)}, None),
    (Unread(x=torch.empty(2, 3)), None),
], ids=["text alone", "read whole", "cut short", "cut short after a tensor that agrees", "unreadable"])
def test_rows_are_unknown_where_the_batch_was_not_read_to_its_end(inputs, rows):
    """The loader makes each index one row, so four indices are four rows unless a tensor in the batch says otherwise.
    One that was not reached may say so, as the tensor of two rows here does."""
    _, session = start({"rows": 4})
    session.loader_pass(DataLoader(Points(8), batch_size=4)).data([0, 1, 2, 3], inputs=inputs)
    session.step()
    [record] = steps(session)
    [group] = record["batch_units"]["groups"]
    assert (group["n"], group["rows"], group["indices"]) == (1, rows, 4)


class Counted(list):
    """A field of text that counts the entries read of it."""

    read = 0

    def __iter__(self):
        for text in super().__iter__():
            self.read += 1
            yield text


def test_text_is_not_read_without_a_limit_to_reach_the_tensor_after_it():
    """Text says nothing of the rows, but it is read all the same, so it counts towards the 256 entries that are looked
    at. What comes after them was not reached, and the rows are unknown."""
    _, session = start({"rows": 4})
    text = Counted(["a"] * 512)
    passed = session.loader_pass(DataLoader(Points(8), batch_size=4))
    passed.data([0, 1, 2, 3], inputs={"text": text, "x": torch.empty(4, 3)})
    session.step()
    [record] = steps(session)
    [group] = record["batch_units"]["groups"]
    assert text.read <= 257, "one more than 256 shows that there are more"
    assert (group["n"], group["rows"], group["indices"]) == (1, None, 4)


class Once(tuple):
    """Sample indices that can be read one time."""

    def __iter__(self):
        if vars(self):
            raise RuntimeError("read again")
        self.read = True
        return super().__iter__()


class Unsaid(dict):
    """A reference with no truth value."""

    def __bool__(self):
        raise RuntimeError("no truth value")


@pytest.mark.parametrize("ahead", [False, True], ids=["session", "pass"])
@pytest.mark.parametrize("held,ref,kept", [
    (list, True, {"indices": [0, 1]}),
    (list, Unsaid(shard="a"), {"shard": "a"}),
    (Once, True, {"indices": [0, 1]}),
], ids=["list", "reference with no truth value", "tuple read once"])
def test_indices_keep_their_hash_reference_and_count_whatever_holds_them(held, ref, kept, ahead):
    """`session.data` and a pass's `data` record the same, and raise nothing into training."""
    _, session = start({"microbatches": 1})
    note = session.loader_pass(DataLoader(Points(4), batch_size=2)).data if ahead else session.data
    note(held([0, 1]), batch_ref=ref)
    session.step()
    [record] = steps(session)
    [microbatch], [group] = record["data"]["microbatches"], record["batch_units"]["groups"]
    assert record["data"].get("batch_hash") == tq.batch_hash([0, 1])
    assert (microbatch["ref"], group["n"], group["indices"]) == (kept, 1, 2)


@pytest.mark.parametrize("ahead", [False, True], ids=["session", "pass"])
def test_indices_that_cannot_be_read_are_unknown_and_take_nothing_else_with_them(ahead):
    """The second index raises, so the first is not counted, hashed or kept either. The tokens, the rows, the place and
    the end it shows do not come of the indices and are recorded. The warning names the indices, at the line that noted
    them, and nothing is raised where warnings are errors."""
    def indices():
        yield 0
        raise RuntimeError("planted")

    _, session = start()
    ones = torch.ones(2, 3, dtype=torch.long)
    note = session.loader_pass(DataLoader(Points(4), batch_size=2)).data if ahead else session.data
    fields = {"batch": {"input_ids": ones, "labels": ones}, "epoch": 0, "batch_ref": True}
    with pytest.warns(RuntimeWarning, match="sample indices") as said:
        note(indices(), batch_index=0, **fields)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        note(indices(), batch_index=1, **fields)
    session.step()
    [record] = steps(session)
    data, [group] = record["data"], record["batch_units"]["groups"]
    assert "batch_hash" not in data
    assert [mb["ref"] for mb in data["microbatches"]] == [{"batch_index": 0}, {"batch_index": 1}]
    assert (data["batches"], data["epoch"], data["input_tokens"], data["loss_tokens"]) == (2, 0, 12, 8)
    shown = {"pass": "loader:1", "end": True} if ahead else {"pass": "epoch:0"}
    assert group == {"n": 2, "rows": 4, "examples": None, "indices": None, **shown}
    assert [warning.filename for warning in said] == [__file__]


def written(path):
    """The groups of each step in a closed session's file, and what its reader finds of the grouping and the units."""
    records, held = map(json.loads, path.read_text().splitlines()), states(path)
    return [r["batch_units"]["groups"] for r in records if "batch_units" in r], (held["grouping"], held["units"])


@pytest.mark.parametrize("places,ended", [([0, 1], True), ([None, 1], False), ([0, 0], False)],
                         ids=["recorded in order", "recorded missing", "recorded repeated"])
@pytest.mark.parametrize("tried,dropped", [
    (0, []), (0, [0]), (0, [None]), (0, [0, 0]), (1, []), (1, [2]), (1, [None]), (1, [2, 2]),
], ids=["first, no try", "first, same place", "first, missing", "first, repeated",
        "last, no try", "last, same place", "last, missing", "last, repeated"])
def test_another_pass_s_record_says_nothing_of_a_try_that_was_taken_back(tmp_path, tried, dropped, places, ended):
    """Ten rows by four in two updates: the short last batch shows that the stream ran out, while the places of its pass
    are in order. The first or the last update is tried with the places in `dropped` and taken back, and the next record
    is another pass's. The pass then ends as it does with no try. Only a place missing or repeated in an update of its
    own that was recorded costs it the end."""
    path = tmp_path / "plan.rank0.jsonl"
    _, session = start({"microbatches": 2, "rows": 8, "tail": "flush"}, sink=tq.JsonlSink(path))
    loader = DataLoader(Texts(10), batch_size=4)
    passed, other, batches = session.loader_pass(loader), session.loader_pass(loader), list(loader)
    for number, (drawn, given) in enumerate([(batches[:2], places), (batches[2:], [2])]):
        if number == tried:
            for place in dropped:
                passed.data(inputs=drawn[0], batch_index=place)
            if dropped:
                session._step_account.take_back_step()
            for place in (0, 1):
                other.data(inputs=batches[place], batch_index=place)
            session.step()
        for batch, place in zip(drawn, given):
            passed.data(inputs=batch, batch_index=place)
        session.step()
    session.close()
    full, short = ({"n": n, "rows": rows, "examples": None, "indices": None} for n, rows in ((2, 8), (1, 2)))
    expected = [{"pass": "loader:1", **full}, {"pass": "loader:1", **short, **({"end": True} if ended else {})}]
    expected.insert(tried, {"pass": "loader:2", **full})
    found = "matched" if ended else "unavailable"
    assert written(path) == ([[group] for group in expected], (found, found))


PART = {"rows": 2, "examples": 2}


@pytest.mark.parametrize("stated,exhausted,ended", [
    ([None], False, True),
    ([PART] * 3, False, False),
    ([PART] * 2, False, False),
    ([PART, PART, {**PART, "pass_end": False}], False, False),
    ([PART, PART, {**PART, "pass_end": True}], False, True),
    ([PART] * 3, True, True),
], ids=["whole", "parts", "parts, left early", "parts, pass_end False", "parts, pass_end True", "parts, exhausted"])
def test_a_stated_part_of_a_loader_s_last_batch_is_no_end_of_its_pass(tmp_path, stated, exhausted, ended):
    """The loader gives one batch of six rows, so its first place is its last. The batch given whole is the end of the
    pass. A loop that states the rows and examples of a part may train others at the same place, so there the pass ends
    only where the loop says so."""
    path = tmp_path / "plan.rank0.jsonl"
    _, session = start({"microbatches": 4, "rows": 8, "tail": "flush"}, sink=tq.JsonlSink(path))
    loader = DataLoader(Text(6), batch_size=6)
    passed, [batch] = session.loader_pass(loader), loader
    for units in stated:
        passed.data(inputs=batch, batch_index=0, batch_units=units)
    if exhausted:
        passed.exhausted()
    session.step()
    session.close()
    whole = stated == [None]
    rows = 6 if whole else 2 * len(stated)
    group = {"pass": "loader:1", "n": len(stated), "rows": rows, "examples": None if whole else rows, "indices": None,
             **({"end": True} if ended else {})}
    found = "matched" if ended else "unavailable"
    assert written(path) == ([[group]], (found, found))
