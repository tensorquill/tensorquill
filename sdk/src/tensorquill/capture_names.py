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
under, a scalar of `log()`, a probe's attention label, a declared frozen reason) is put there as the script gave it,
entered in the table where the session meets it, and mapped once, by the writer; a recorded name is never entered
again, and a name the script gives that reads like the recorded name of another stays apart from it. A sentence the
session composes from a name is composed from the recorded name where it is made: a router's refusal, also the router
registry's reasons (given the recorded name by the session), the reason a watched layer was not read, the probe's
reasons that name a reader or a unit, the declared reason of a frozen change; so are the phase in the beat file and the
heartbeat, which no writer maps. A warning said only on the training process's console keeps the name the script gave.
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
           "clean alike are numbered (\" #2\").")
WARNING_ONE = ("TensorQuill records 1 name of this run in a cleaned form, because it held a private path or a "
               "credential: the records, the manifest and every reader show only the cleaned name.")
_UNREADABLE = "<redacted:unparseable_uri>"


def warning(count: int) -> str:
    """The one warning a session gives when the cleaning changed `count` names."""
    return WARNING_ONE if count == 1 else WARNING.format(count=count)


def settled(name: str) -> str:
    """`name` cleaned until the cleaning leaves it as it is (one pass for every text tried; `_UNREADABLE` for one that
    would not settle in four)."""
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

    def news(self) -> str | None:
        """The warning to give now: once in a session, when the cleaning changed a name."""
        with self._lock:
            if self.said or not self.cleaned:
                return None
            self.said = True
            return warning(self.cleaned)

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

    def records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """`records` as the sink gets them: the names of their scalars (the names the script gave, a loss term's too)
        and the sentence of an unread skip flag entered here first, then, where any name was changed, every string that is a changed given name written as
        its recorded name: one dictionary lookup a string. The same list when no name was changed. Measured on an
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
        if not self.changed:
            return records
        return [self._swap(record) for record in records]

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
