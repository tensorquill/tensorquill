"""The names a session records a run under: each name the training script gives, cleaned once by the shared
sanitizer of run labels (`manifest.sanitize_text`), so that the secret part of a name never leaves the training
process.

A watched module's name and a parameter's name (also where it names a router, an expert, a head or a replica group),
and a name the session was asked to watch by (`layers=`), are given when the session starts, all together. A loss
term's name enters at `record_training_loss`, the reason of a declared frozen change at `rebaseline_frozen` and
`frozen_change`, a phase's word at `set_phase` and `phase`, and a scalar's name and the sentence of a skip flag that
could not be read where the writer thread first writes them (`log` may be traced by `torch.compile`, where a lookup in
a table that grows would guard on it).

One recorded name stands for one given name: no two given names are recorded alike. Of the names given at the start,
those the cleaning leaves as they are are entered first and keep their bytes; the others are then recorded as the
cleaning's text, in the model's order (its modules, its parameters, then the names of `layers=`), and one that would
read like a name already recorded is numbered as the readers' cleaned copy numbers them
(`evidence_common._sanitized_copy`): ` #2`, ` #3`. A name that enters later is numbered too when it would read like a
name already recorded, also when the cleaning leaves it: that happens only where an earlier name was cleaned into a
text that reads as an ordinary name, such as a URL that lost its query (a module named `https://host/w?signature=...`,
then a scalar named `https://host/w`). Every recorded name is one the cleaning leaves as it is: where a number would
make it read otherwise (`https://host/w #2` reads as an unparseable URI), the name is recorded under what the cleaning
makes of it, numbered in that family (`<redacted:unparseable_uri>`, `<redacted:unparseable_uri> #2`). So a reader that
cleans a recorded name again, the manifest among them, changes none.

The numbers follow the order the names are met. The names given at the start are numbered alike on every rank of one
model; a name that enters later is numbered in the order its own rank first meets it, so two ranks that met two such
names in another order record them under each other's numbers, and a reader of all ranks then shows the two series
under swapped names on those ranks.

The writer thread gives each block of records through `records` before the sink sees it. With no name changed, the
block is passed on as it is, the same objects; otherwise every string of every record, a key of an object too, that is
a changed given name is written as its recorded name: one dictionary lookup a string, whatever the number of changed
names. So a name that stands whole in a record (a module, a loss term's name and the scalar its value is logged
under, a scalar of `log()`, a probe's attention label, a declared frozen reason; each string of a checkpoint's save or
load but the folder the capture records where asked, in a table of its own) is put there as the script or the file gave it,
entered in the table where the session meets it, and mapped once, by the writer; a recorded name is never entered
again, and a name the script gives that reads like the recorded name of another stays apart from it. A sentence the
session composes from a name is composed from the recorded name where it is made: a router's refusal, also the router
registry's reasons (given the recorded name by the session), the reason a watched layer was not read, the probe's
reasons that name a reader or a unit, the declared reason of a frozen change; so are the phase in the beat file and the
heartbeat, which no writer maps. Router warnings and selection logs also use recorded names. Other console-only warnings can use script names.
Nothing here runs inside a hook. On the training thread a name already met costs one dictionary lookup, with no
lock; a name met for the first time costs the lock and the cleaning (measured on an Apple M1 Pro under load, Dec 25,
2026: about 7 us for a name the cleaning leaves, 30 us for one it changes). The table is built in time linear in the
number of names (about 45 ms for 1,500 changed names, 137 ms for 4,500, there and then). The user's own selection goes on matching the module's real name; only what is written changes.

The session says once, through `capture._warn`, how many names the cleaning changed (`warning`), at the call where the
first such name entered, or on the writer thread for a scalar's name: under `python -W error` the warning is logged in
place of being raised, so it stops neither training nor the writer."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Any

from . import manifest as _manifest

WARNING = ("TensorQuill records {count} names of this run in a cleaned form, because they held a private path or a "
           "credential: the records, the manifest and every reader show only the cleaned names, and two names that "
           "clean alike are numbered (\" #2\"); a checkpoint's names are numbered among themselves.")
WARNING_ONE = ("TensorQuill records 1 name of this run in a cleaned form, because it held a private path or a "
               "credential: the records, the manifest and every reader show only the cleaned name.")
_UNREADABLE = "<redacted:unparseable_uri>"


def warning(count: int) -> str:
    """The one warning a session gives when the cleaning changed `count` names."""
    return WARNING_ONE if count == 1 else WARNING.format(count=count)


def settled(name: str) -> str:
    """`name` cleaned until the cleaning leaves it as it is (one pass for every text tried; `_UNREADABLE` for one that
    would not settle in four)."""
    # A dotted module prefix can precede a private path in a ModuleDict key.
    if "." in name and ("/" in name or "\\" in name):
        if _manifest.sanitize_text(name.replace(".", " ")) == _manifest._PRIVATE_PATH:
            return _manifest._PRIVATE_PATH
    clean = _manifest.sanitize_text(name)
    for _ in range(4):
        if clean == name:
            return clean
        name, clean = clean, _manifest.sanitize_text(clean)
    return clean if clean == name else _UNREADABLE


class RecordedNames:
    """The recorded name of each name given, unique in the run and left as it is by the cleaning, and the changed ones
    by their given name."""

    def __init__(self, names: Iterable[str] = ()) -> None:
        self._recorded: dict[str, str] = {}
        self._made: dict[str, int] = {}
        self._taken: set[str] = set()
        self._lock = threading.Lock()
        self.changed: dict[str, str] = {}
        self.cleaned = 0
        self.said = False
        given = list(dict.fromkeys(name for name in names if isinstance(name, str)))
        clean = {name: settled(name) for name in given}
        with self._lock:
            for name in given:
                if clean[name] == name:
                    self._taken.add(name)
                    self._recorded[name] = name
            for name in given:
                if clean[name] != name:
                    self._enter(name, clean[name])

    def recorded(self, name: str) -> str:
        """The name `name` is recorded under (the module's docstring)."""
        found = self._recorded.get(name)
        if found is not None:
            return found
        clean = settled(name)
        with self._lock:
            found = self._recorded.get(name)
            return found if found is not None else self._enter(name, clean)

    def news(self, more: int = 0) -> str | None:
        """The warning to give now: once in a session, when the cleaning changed a name (`more`: those another table
        of the session changed, counted with these)."""
        with self._lock:
            if self.said or not self.cleaned + more:
                return None
            self.said = True
            return warning(self.cleaned + more)

    def _enter(self, name: str, clean: str) -> str:
        found = self._free(clean)
        self._taken.add(found)
        self._recorded[name] = found
        if found != name:
            self.changed[name] = found
        if clean != name:
            self.cleaned += 1
        return found

    def _free(self, clean: str) -> str:
        """The first text of `clean`'s family that no name holds and the cleaning leaves: `clean`, then `clean #2`, ...;
        where a number makes the cleaning read it otherwise, the same in the family of what it reads as."""
        families = {clean}
        while clean in self._taken:
            number = self._made.get(clean, 1) + 1
            while f"{clean} #{number}" in self._taken:
                number += 1
            self._made[clean] = number
            numbered = f"{clean} #{number}"
            if _manifest.sanitize_text(numbered) == numbered:
                return numbered
            clean = settled(numbered)
            if clean in families:
                clean = _UNREADABLE
            families.add(clean)
        return clean

    def records(self, records: list[dict[str, Any]], checkpoints: RecordedNames | None = None) -> list[dict[str, Any]]:
        """`records` as the sink gets them: the names of their scalars (the names the script gave, a loss term's too)
        and the sentence of an unread skip flag entered here first, and the strings of a record's `checkpoint` object
        in `checkpoints`, the session's table for them alone (`_enter_strings`), so that a save or a load never moves
        the recorded name of anything else; then, where any name was changed, every string that is a changed given name
        written as its recorded name, by `checkpoints` inside a `checkpoint` object and by this table elsewhere: one
        dictionary lookup for each string. The same list when no name was changed. Measured on an
        Apple M1 Pro under load, Dec 25, 2026: a block of 49 records of 2,000 layers each, 148 ms once any name was
        changed, 0.39 ms for 49 ordinary records; the number of changed names does not change it."""
        for record in records:
            scalars = record.get("scalars")
            if isinstance(scalars, dict):
                for key in scalars:
                    if isinstance(key, str) and key not in self._recorded:
                        self.recorded(key)
            why = record.get("step_skipped_not_read")
            if isinstance(why, str) and why not in self._recorded:
                self.recorded(why)
            checkpoint = record.get("checkpoint")
            if checkpoints is not None and isinstance(checkpoint, dict):
                checkpoints._enter_strings(checkpoint)
        if not self.changed and (checkpoints is None or not checkpoints.changed):
            return records
        if checkpoints is None:
            return [self._swap(record) for record in records]
        return [{self.changed.get(key, key) if isinstance(key, str) else key:
                 checkpoints._swap(item) if key == "checkpoint" else self._swap(item) for key, item in record.items()}
                for record in records]

    def _enter_strings(self, value: Any) -> None:
        """Enter each string of a record's checkpoint object, a key or a value, at any depth: the keys of the state a
        save or a load was given (also of a component, an optimizer, a hand-written note), the names of its tensors
        and files, and the rest, all given by the script or the file. The `folder` and `folder_removed` the capture
        writes directly in a save, a load or an entry of `more_saves`, where the script asked to record a location, are
        left as they are recorded (the location kept as given but its URL parts, unless the same text was already
        recorded cleaned as another of the checkpoint's strings); a key of either name anywhere else is a string like
        any other, key and value cleaned. Each object is walked once, so one that holds
        itself (a hand-written note may) is left to the writer as before. The walk runs on the writer thread, which
        holds the interpreter's lock while it cleans, so the training steps after a save wait for it: about 0.3 s in
        all for a save whose 10,000 keys named by private paths each reach the record (each holding random state), 7 ms
        without the cleaning (macOS, Apple M1 Pro, Dec 26, 2026), nothing to notice for an ordinary save."""
        more = value.get("more_saves") if isinstance(value, dict) else None
        notes = {id(note) for note in (value.get("save"), value.get("load"), *(more if isinstance(more, list) else ()))
                 if isinstance(note, dict)} if isinstance(value, dict) else set()
        stack, seen = [value], set()
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                if item not in self._recorded:
                    self.recorded(item)
                continue
            if not isinstance(item, (dict, list, tuple)) or id(item) in seen:
                continue
            seen.add(id(item))
            if isinstance(item, dict):
                located = id(item) in notes
                for key in item:
                    if located and key in ("folder", "folder_removed"):
                        continue
                    if isinstance(key, str) and key not in self._recorded:
                        self.recorded(key)
                kept = [child for key, child in item.items() if not (located and key in ("folder", "folder_removed"))]
                stack.extend(reversed(kept))
            else:
                stack.extend(reversed(item))

    def _swap(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.changed.get(value, value)
        if isinstance(value, dict):
            changed = self.changed
            return {changed.get(key, key) if isinstance(key, str) else key: self._swap(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [self._swap(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._swap(item) for item in value)
        return value
