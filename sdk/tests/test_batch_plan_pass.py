"""What a plain PyTorch loop's notes hold where a batch, its sample indices or its reference are awkward to read: rows
only of a batch that was read to its end, and the indices whatever holds them."""
import warnings

import pytest
import torch
from torch.utils.data import DataLoader

import tensorquill as tq
from test_batch_plan_capture import Points, start, steps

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
