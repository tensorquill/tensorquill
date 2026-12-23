"""A session's declared batch plan (`init(batch_plan=...)`) and what each training microbatch counts for
(`Session.data(batch_units=...)`, and what a `Session.loader_pass` shows of it).

Two record keys come of it, written only by a session with a plan:

- `batch_plan`, on the attempt's first record (and again on a step at or below it, after a rollback inside the
  attempt): `{"v": 1, "digest", "plan", "world_size", "completed", "completed_known"?}`. `completed` is how many
  updates were done before the session, as `completed_updates` gave it, or else `start_step` or `resume_state`.
  `completed_known` is there only where `completed_updates` was given: true beside its number, and false where it is
  "unknown", or where a session given more than 0 went back below its first step, with a `completed` of 0 that says no
  more than "0 or more".
- `batch_units`, on every record: `{"plan": <digest>, "groups": [...], "ended"?: [...], "launch"?}`. A group is one
  pass's training microbatches since the step before: `{"pass", "n", "rows", "examples", "indices", "end"?,
  "stream"?}`, a unit None when one of its microbatches did not say it. `end` says the pass is known to be exhausted
  at the group's last microbatch; `ended` names a pass whose exhaustion was seen only after its last microbatch's step
  was recorded, and the close puts `end` on the last record's group, which no later record can name. `stream` is
  `[workers, missing]`, written for a stream that several workers draw from: each may end on one short batch, and
  `missing` is how many rows the group's batches lack for that, None where nothing proves it, as where the loop states
  the rows or may have cut a batch in parts. A group that lacks none has no `stream`. Rows stated with no data note
  (`Session.record_batch_rows`) are one group of `n` and `rows` alone, on a record that notes no training batch. Its
  `microbatches` is `n`, or is not there where the loop gave no count in a session that notes its data: the update
  trained, and on how many microbatches is not known.

Only shapes and host numbers are read: no tensor's values, so nothing here waits for a device."""
from __future__ import annotations

import gc
import hashlib
import itertools
import json
import numbers
import operator
import threading
from collections import ChainMap
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

TAILS = ("flush", "drop", "carry")
SCOPES = ("rank", "job")
UNITS = ("rows", "examples")
COUNTS = ("microbatches", *UNITS, "updates")
KEYS = (*COUNTS, "tail", "scope")
MAX_COUNT = 2**63 - 1
MAX_LOOKED_AT = 256


def whole(value: Any) -> int | None:
    """`value` as an int when it is a whole number that is not a bool and fits 63 bits, else None. A tensor is none, of
    one element too, and is not read: that would wait for its device."""
    try:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            return None
        number = operator.index(value)
    except Exception:  # noqa: BLE001 - an object's own __class__ (a dead proxy's too) or __index__ may raise anything
        return None
    return number if -MAX_COUNT <= number <= MAX_COUNT else None


def checked_plan(plan: Any) -> dict[str, Any] | None:
    """`init(batch_plan=...)` as it is kept and stored, or a `ValueError`. Refused: a plan that is not a mapping, a key
    that is not one of `KEYS`, a count that is not a whole number of 1 or more, a `tail` or `scope` that is not one of
    the words, and more than one microbatch an update without a `tail`. Nothing else is: fewer rows than microbatches
    is possible (a collate that filters can give an empty microbatch), and so are fewer examples than rows (one
    example cut into several rows)."""
    if plan is None:
        return None
    if not isinstance(plan, Mapping):
        raise ValueError(f"batch_plan must be a mapping with any of {', '.join(KEYS)}, not {type(plan).__name__}")
    unknown = sorted(str(key) for key in plan if key not in KEYS)
    if unknown:
        raise ValueError(f"batch_plan has no key {', '.join(unknown)}: its keys are {', '.join(KEYS)}")
    kept: dict[str, Any] = {}
    for key in COUNTS:
        if plan.get(key) is None:
            continue
        number = whole(plan[key])
        if number is None or number < 1:
            raise ValueError(f"batch_plan[{key!r}] must be a whole number of 1 or more, not {plan[key]!r}")
        kept[key] = number
    for key, words in (("tail", TAILS), ("scope", SCOPES)):
        word = plan.get(key)
        if word is None:
            continue
        if not isinstance(word, str) or word not in words:
            raise ValueError(f"batch_plan[{key!r}] must be one of {', '.join(words)}, not {word!r}")
        kept[key] = word
    if kept.get("microbatches", 1) > 1 and "tail" not in kept:
        raise ValueError("batch_plan needs a tail when microbatches is above 1: \"flush\" steps on the short last group "
                         "of a pass, \"drop\" discards it, \"carry\" finishes it in the next pass")
    kept.setdefault("scope", "rank")
    return kept


def digest(plan: Mapping[str, Any]) -> str:
    text = json.dumps(dict(plan), sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(text.encode(), digest_size=4).hexdigest()


class _Listed:
    """A batch that is asked for a key only where that makes none in it, and gives what the batch itself gives. Any
    mapping but a plain `dict` may make a key it does not list, as a `defaultdict` does. A proxy asks the mapping
    inside it, and a `ChainMap` its maps in turn, the next one also where one refuses: they are looked into for this
    alone, and no value is read there."""

    def __init__(self, batch: Any) -> None:
        self.batch, self.keys, self.left = batch, batch.keys, iter(range(MAX_LOOKED_AT))

    def __getitem__(self, key: Any) -> Any:
        if self.sure(self.batch, key) is None:
            raise KeyError(key)
        return self.batch[key]

    def sure(self, one: Any, key: Any) -> bool | None:
        """Whether `one` is sure to give `key` when asked for it, None where that may make the key."""
        next(self.left)  # raises after `MAX_LOOKED_AT` mappings: a `ChainMap` may hold itself
        if isinstance(one, MappingProxyType):
            return self.sure(gc.get_referents(one)[0], key)
        if isinstance(one, ChainMap):
            own = type(one) is not ChainMap  # it may refuse what its maps give, or make what they lack
            for held in one.maps:
                given = self.sure(held, key)
                if given is not False:
                    return given and not own
            return None if own else False
        if type(one) is dict:  # `in` any other mapping may ask it for the key
            return key in one
        listed = key in itertools.islice(one.keys(), MAX_LOOKED_AT)
        return type(one).__getitem__ is dict.__getitem__ if listed else None


def rows_of(batch: Any) -> int | None:
    """The physical rows of a batch whose `input_ids` has two dimensions (rows, tokens), read from its shape. A negative
    size is no count."""
    try:
        if type(batch) is not dict and hasattr(batch, "keys"):
            batch = _Listed(batch)
        ids = batch["input_ids"] if isinstance(batch, Mapping) or hasattr(batch, "keys") else None
        shape = getattr(ids, "shape", None)
        rows = whole(shape[0]) if shape is not None and len(shape) == 2 else None
        return None if rows is None or rows < 0 else rows
    except Exception:  # noqa: BLE001 - a batch's own mapping may raise anything
        return None


def one_row_an_index(loader: Any) -> bool:
    """Whether each sample index a loader draws is known to become one row of its batch: PyTorch's `default_collate`
    over a map-style dataset that is fetched one index at a time, by its own `DataLoader` and no subclass, which may
    draw several index batches for each batch it gives. A dataset with a `__getitems__` of its own may give
    another number of samples, so it is not known there; `Subset` hands its indices on, so the dataset it wraps is
    asked. Any other collate may filter, pack or cut up its samples."""
    try:
        from torch.utils.data import DataLoader, IterableDataset, Subset, default_collate

        if type(loader) is not DataLoader or loader.collate_fn is not default_collate or loader.batch_sampler is None:
            return False
        dataset = loader.dataset
        while type(dataset) is Subset:
            dataset = dataset.dataset
        return not isinstance(dataset, IterableDataset) and not hasattr(dataset, "__getitems__")
    except Exception:  # noqa: BLE001
        return False


def stream_batches(loader: Any) -> tuple[int, int | None] | None:
    """For the loader of a stream that keeps short batches: how many workers draw from it, each of which ends its share
    on at most one short batch (PyTorch's `_IterableDatasetFetcher`), and the rows of a whole batch where each sample is
    known to become one row (`default_collate`), so that fewer rows prove the end of a worker's share. None for any
    other loader."""
    try:
        from torch.utils.data import DataLoader, IterableDataset, default_collate

        if not isinstance(loader, DataLoader) or not isinstance(loader.dataset, IterableDataset) or loader.drop_last:
            return None
        known = type(loader) is DataLoader and loader.collate_fn is default_collate
        return max(loader.num_workers, 1), whole(loader.batch_size) if known else None
    except Exception:  # noqa: BLE001
        return None


def pass_length(loader: Any) -> int | None:
    """How many batches a pass of a map-style loader gives, None for a stream (its length may be wrong) or no length."""
    try:
        from torch.utils.data import DataLoader, IterableDataset

        if not isinstance(loader, DataLoader) or isinstance(loader.dataset, IterableDataset):
            return None
        return len(loader)
    except Exception:  # noqa: BLE001
        return None


def stacked(batch: Any, samples: int | None = None) -> int | None:
    """The length of a batch's tensors, which `default_collate` makes one entry a sample, read from their shapes; text
    has none. None where the batch holds no tensor. -1 where two differ, or where one that was not reached may: reading
    the batch raised, or it has more than `MAX_LOOKED_AT` entries, itself and text counted. A container is read once,
    also where the batch holds itself. `samples` is how many a batch straight from its loader was made of:
    `default_collate` gives their text back as one list of that length, known by its first entry and read no further."""
    length: int | None = None
    held = [batch]
    read: set[int] = set()  # ids, each its own while `held` keeps the entries
    try:
        for entry in held:
            if isinstance(entry, (Mapping, list, tuple)):
                if id(entry) in read:
                    continue
                read.add(id(entry))
                if samples and type(entry) in (list, tuple) and len(entry) == samples and (
                        isinstance(entry[0], (str, bytes))):
                    continue
                inner = entry.values() if isinstance(entry, Mapping) else entry
                held += itertools.islice(inner, MAX_LOOKED_AT + 1 - len(held))
                if len(held) > MAX_LOOKED_AT:
                    return -1
                continue
            shape = getattr(entry, "shape", None)
            size = whole(shape[0]) if isinstance(shape, tuple) and shape else None
            if size is not None and length not in (None, size):
                return -1
            length = length if size is None else size
    except Exception:  # noqa: BLE001
        return -1
    return length


def index_count(indices: Any) -> int | None:
    """How many sample indices a microbatch was drawn with, repeats included; None when it cannot be told unread, or
    where one is None: PyTorch's sampler for a stream gives a None a place, which names no sample."""
    if indices is None or isinstance(indices, (str, bytes, bytearray, memoryview)):
        return None
    try:
        numel = getattr(indices, "numel", None)
        if callable(numel):
            return whole(numel())
        if isinstance(indices, (list, tuple)) and any(index is None for index in indices):
            return None
        return len(indices)
    except Exception:  # noqa: BLE001
        return None


class BatchNote:
    """One training microbatch as the plan counts it. A loader pass makes one of what it shows, and `noted` reads the
    caller's `batch_units` into it. It is never taken as `batch_units` itself."""

    __slots__ = ("pass_key", "rows", "examples", "indices", "end", "stream", "placed")

    def __init__(self, pass_key: str | None = None, rows: int | None = None, examples: int | None = None,
                 indices: int | None = None, end: bool = False, stream: tuple[int, int | None] | None = None) -> None:
        self.pass_key, self.rows, self.examples, self.indices, self.end = pass_key, rows, examples, indices, end
        self.placed = end  # the end its place in the pass shows, nothing inferred from a short batch
        self.stream: tuple[int, int | None] | None = None
        if stream is not None:
            workers, full = stream
            missing = full - rows if full is not None and rows is not None and rows <= full else None
            if workers > 1:
                self.stream = (workers, missing)
            elif missing:
                self.end = True


def noted(units: Any, *, indices: Any, batch: Any, epoch: Any,
          shown: BatchNote | None = None) -> tuple[BatchNote, str | None]:
    """What `Session.data` was told of one training microbatch, and what was wrong with `batch_units`, if anything (the
    caller warns of it once). `shown` is what the microbatch's loader pass shows of it, and what the loop states comes
    before that. A value that cannot be read leaves its unit unknown: never 0, and nothing shown stands in for it."""
    note, wrong = shown, None
    if note is None:
        number = whole(epoch)
        note = BatchNote(None if number is None else f"epoch:{number}", None if batch is None else rows_of(batch),
                         indices=index_count(indices))
        if epoch is not None and number is None:
            wrong = f"epoch must be a whole number, not {type(epoch).__name__}"
    if units is None:
        return note, wrong
    given = None
    if not isinstance(units, Mapping):
        wrong = f"batch_units must be a mapping, not {type(units).__name__}"
    else:
        try:
            given = dict(units)
        except Exception as error:  # noqa: BLE001
            wrong = f"batch_units could not be read ({type(error).__name__})"
    if given is None:
        note.rows, note.end = None, False
        return note, wrong
    unknown = sorted(str(key) for key in given if key not in (*UNITS, "pass_end"))
    if unknown:
        wrong = f"batch_units has no key {', '.join(unknown)}"
    if given.get("rows") is not None:
        # The microbatch may be a part of the loader's batch, with others to come at its place. So fewer rows prove no
        # end, of the stream or a worker, and its place proves one only with all the rows that the loader shows.
        note.end = note.placed and note.rows is not None and whole(given["rows"]) == note.rows
        note.stream = note.stream and (note.stream[0], None)
    for unit in UNITS:
        if given.get(unit) is None:
            continue
        number = whole(given[unit])
        if number is None or number < 0:
            number, wrong = None, f"batch_units[{unit!r}] must be a whole number of 0 or more"
        setattr(note, unit, number)
    end = given.get("pass_end")
    if end is not None:
        note.end = end is True
        if not isinstance(end, bool):
            wrong = "batch_units['pass_end'] must be True or False"
    return note, wrong


def _sum(held: int | None, more: int | None) -> int | None:
    return None if held is None or more is None else held + more


def add_note(groups: list[dict[str, Any]], note: BatchNote) -> None:
    """Count one training microbatch into a step's groups, a new group where its pass is another one, or has no name
    and the one before it ended."""
    if groups and groups[-1]["pass"] == note.pass_key and not (note.pass_key is None and "end" in groups[-1]):
        group = groups[-1]
        group["n"] += 1
        for unit in (*UNITS, "indices"):
            group[unit] = _sum(group[unit], getattr(note, unit))
        group.pop("end", None)
        if note.stream is not None:
            held = group.get("stream", [0, 0])
            group["stream"] = [note.stream[0], _sum(held[1], note.stream[1])]
    else:
        group = {"pass": note.pass_key, "n": 1, "rows": note.rows, "examples": note.examples, "indices": note.indices}
        groups.append(group)
        if note.stream is not None:
            group["stream"] = list(note.stream)
    if note.end:
        group["end"] = True


class SessionPlan:
    """What a session with a plan keeps between steps. `passes` numbers its loader passes, watched or not: a loader
    wrapped again each epoch always says epoch 0, so the epoch alone would join two passes. `noting.shown` gives what a
    loader pass shows of the microbatch it is handing to `Session.data` on this thread, from the indices read there.

    `last_pass` is the newest training microbatch's pass, `recorded` what it was at the last step, and `since` the
    passes noted after that step. `noting.before` is what `step` replaced, for a step that is taken back. It is dropped
    when the thread that ended the step notes the next microbatch: that step stands, also where the next one has its
    number again.

    Each update has a `since` of its own, and `take_back` empties those of the updates it drops. A loader pass keeps the
    one it last noted in, and its places there count only while its name is still in it."""

    def __init__(self, plan: dict[str, Any], *, world_size: int | None, completed: int, known: bool | None = None) -> None:
        self.plan, self.digest = plan, digest(plan)
        self.world_size, self.completed, self.known = world_size, completed, known
        self.passes = 0
        self.last_pass: str | None = None
        self.recorded: str | None = None
        self.since: set[str | None] = set()
        self.ended: list[str] = []
        self.last_group: str | None = None
        self.said: tuple[int | None, list[str]] = (None, [])
        self.drawn_on: list[int] = []
        self.stated: list[dict[str, Any]] = []
        self.at: int | None = None
        self.launch_written = False
        self.warned = False
        self.noting = threading.local()

    def new_pass(self) -> str:
        self.passes += 1
        return f"loader:{self.passes}"

    def drawn(self, key: str | None) -> None:
        """A training microbatch of the pass `key` was noted on this thread."""
        self.last_pass, self.noting.before = key, None
        self.since.add(key)
        if self.drawn_on[-1:] != [threading.get_ident()]:
            self.drawn_on.append(threading.get_ident())

    def drawn_elsewhere(self) -> bool:
        """Whether another thread than this one, which ends the step, drew microbatches since the step before, or drew
        the newest: they were noted when drawn, so which update they trained is not known."""
        elsewhere = any(thread != threading.get_ident() for thread in self.drawn_on)
        self.drawn_on = self.drawn_on[-1:]
        return elsewhere

    def pass_ended(self, key: str, groups: list[dict[str, Any]] | None) -> None:
        """A pass's loader said it is exhausted: on the step in progress when its last microbatch is there, else named
        on the next record. A pass no training microbatch came from says nothing, nor one whose last was taken back."""
        if key != self.last_pass:
            return
        if groups and groups[-1]["pass"] == key:
            groups[-1]["end"] = True
        elif key not in self.ended:
            self.ended.append(key)

    def step(self, groups: list[dict[str, Any]] | None, current: int, first: bool) -> dict[str, Any]:
        """The record keys of the step being committed."""
        for group in groups or ():
            if group.get("stream", (0, None))[1] == 0:
                del group["stream"]
        at = current if first or self.at is None or current <= self.at else self.at
        completed, known = self.completed, self.known
        if known and completed and self.at is not None and current < self.at:
            completed, known = 0, False  # the count given is of the updates before a later step
        # One statement, its names on one line: an exception that a signal handler raises finds all of them as they
        # were, or all as this step leaves them, and `said` shows `take_back` which.
        self.since, self.noting.before, self.last_group, self.said, self.recorded, self.ended, self.at, self.completed, self.known = (
            set(), (self.last_group, self.said, self.recorded, self.since, self.at, self.completed, self.known),
            groups[-1]["pass"] if groups else None, (current, self.ended), self.last_pass, [], at, completed, known)
        units: dict[str, Any] = {"plan": self.digest, "groups": groups or []}
        if self.said[1]:
            units["ended"] = self.said[1]
        keys: dict[str, Any] = {"batch_units": units}
        if at == current:
            keys["batch_plan"] = {"v": 1, "digest": self.digest, "plan": self.plan, "world_size": self.world_size,
                                  "completed": self.completed,
                                  **({} if self.known is None else {"completed_known": self.known})}
        return keys

    def ended_step(self) -> int | None:
        """The final step whose loader ran out after commit, even if flush already handed the row to the writer."""
        return self.said[0] if self.last_group in self.ended else None

    def at_close(self, row: dict[str, Any]) -> dict[str, Any] | None:
        """The newest step's row with its pass named as ended, when its loader said so after that step: no record comes
        after it to say it. None when there is nothing to add."""
        units = row.get("batch_units")
        groups = units["groups"] if units else ()
        if not groups or groups[-1]["pass"] not in self.ended:
            return None
        return {**row, "batch_units": {**units, "groups": [*groups[:-1], {**groups[-1], "end": True}]}}

    def take_stated(self, count: int | None) -> list[dict[str, Any]]:
        """The microbatches whose rows were stated since the step before (`Session.record_batch_rows`), as one group.
        Nothing where they are not as many as `count`, the loop's own number of them."""
        stated, self.stated = self.stated, []
        return stated if stated and stated[0]["n"] == count else []

    def take_back(self, step: int) -> None:
        """The update in progress is dropped, and the record of `step` where it was made: the next one names the ended
        passes it named, and the rows stated for it are dropped as its data notes are. No record holds the last
        microbatch of a pass that lost one here, so its end is not told unless it trains another."""
        self.stated = []
        lost, self.since = self.since, set()
        dropped = [lost]
        before = getattr(self.noting, "before", None)
        if before is not None and self.said[0] == step:
            self.ended = [*self.said[1], *self.ended]
            self.last_group, self.said, self.recorded, noted_before, self.at, self.completed, self.known = before
            self.noting.before, lost = None, lost | noted_before
            dropped.append(noted_before)
        if self.recorded in lost:
            self.recorded = None
        self.last_pass = self.recorded
        for since in dropped:
            since.clear()
