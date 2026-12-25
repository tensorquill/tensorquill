"""The declared batch plan across a job's ranks: the part of `batch_plan_mismatch` that no one rank's records can show.

Ranks are joined by launch and step, never by attempt: each rank's attempt is its own clock. Nothing is summed over two
launches, and an update is summed only when every rank of the launch's world size gave it. `RankBatches` is what one
rank gives, `BatchRanks` the comparison kept between the judge's looks; a reader of local files makes both once from
every record, with the same result.

- `units`, where the plan's `scope` is `job`: the ranks' rows and examples of each update against the plan. A short sum
  is legitimate when some rank's pass is known to have ended there, a mismatch when every rank's went on, and otherwise
  unresolved, as it is in a stream whose workers each end on a short batch. With `scope` `rank` the sums are facts
  alone, since each rank was judged on its own count.
- `plan_inconsistent`: the plans the ranks of one launch declared.

An update a rank did not give is `pending` while that rank can still give it, and `batch_ranks_missing` once it cannot:
it is past that step, it went on to a later attempt or launch, or it ended. An update that a later attempt of some rank
rolled back is history, also where another rank never came back. Without the launch, or with ranks that name
different world sizes or scopes, nothing is concluded, and a job's `units` are not put together in a launch that came
after one of another world size. Ranks that read the same samples (a tensor or sequence parallel group) are not added
up: `data.batch_hash` tells them, and a job's `units` then read `batch_units_unknown`, as they do where a rank trained
on samples that no hash names. No collective is made for any of this."""
from __future__ import annotations

import copy
import functools
import hashlib
import math
from array import array
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, NamedTuple

from . import evidence_batch as _ev_batch
from ._batch_plan import UNITS

CATEGORIES = ("units", "plan_inconsistent")
KEYS = ("attempt", "step", "batch_plan", "batch_units", "microbatches", "microbatches_noted")
SEVERITY = ("not_declared", "matched", "pending", "unavailable", "mismatch")
SUMS = ("microbatches", *UNITS)
LAUNCHES = 8
SHARED_REASON = "ranks read the same batch, so adding up theirs would count its {units} more than once"
UNTOLD_REASON = ("no sample indices say whether the ranks read the same samples for the update, so their {units} are not"
                 " added up")
RANKS_REASON = "an update lacks a rank of the job, or the ranks' launch, world size or scope do not match"


class Packet(NamedTuple):
    """One update of one rank. `proof` is what is known of its pass there: `end` (it was exhausted), `went_on`,
    `unknown`, `open` (a later record may say), or `none` (the update holds no training microbatch). `data` stands for the
    hash of the samples the rank read for it."""

    step: int
    microbatches: int | None
    rows: int | None
    examples: int | None
    proof: str
    data: int | None = None
    stream: tuple[str, int, int | None] | None = None


def _read(record: Mapping[str, Any]) -> str | None:
    data = record.get("data")
    held = data.get("batch_hash") if isinstance(data, Mapping) else None
    # The hash covers every note, including evaluation. Mixed notes cannot identify training samples.
    if isinstance(data, Mapping) and data.get("batches") != data.get("train_batches"):
        return None
    return held if isinstance(held, str) else None


def _shared(cell: Mapping[int, Packet]) -> list[int]:
    """The ranks that read the same samples for an update, as those of one tensor or sequence parallel group do."""
    read = Counter(packet.data for packet in cell.values() if packet.data is not None)
    if len(read) == read.total():
        return []
    return sorted(rank for rank, packet in cell.items() if packet.data is not None and read[packet.data] > 1)


def _untold(cell: Mapping[int, Packet]) -> bool:
    """Whether a rank trained on samples that nothing names: they may be another rank's too."""
    return any(packet.data is None and packet.microbatches != 0 for packet in cell.values())


class _Packed:
    """One attempt's settled packets in the order they came, about 20 bytes each. They are kept for the whole run: when a
    rank is judged again, the other ranks' updates are compared with its new ones."""

    def __init__(self) -> None:
        self.kinds: dict[tuple[Any, ...], int] = {}
        self.steps, self.kind, self.data = array("q"), array("I"), array("Q")

    def __len__(self) -> int:
        return len(self.steps)

    def append(self, packet: Packet) -> None:
        self.steps.append(packet.step)
        self.kind.append(self.kinds.setdefault((*packet[1:5], packet.data is not None, packet.stream), len(self.kinds)))
        self.data.append(packet.data or 0)

    def since(self, start: int) -> Iterator[Packet]:
        kinds = list(self.kinds) if start < len(self) else []
        for at in range(start, len(self)):
            *facts, read, stream = kinds[self.kind[at]]
            yield Packet(self.steps[at], *facts, self.data[at] if read else None, stream)


def slim(record: Mapping[str, Any]) -> dict[str, Any]:
    """What `RankBatches.feed` reads of a record. One without `data` stays without: that tells rows stated alone."""
    kept = {key: record[key] for key in (*KEYS, _ev_batch.COLUMNS_NOT_READ) if key in record}
    data = record.get("data")
    if isinstance(data, Mapping):
        counts = {key: data[key] for key in ("batches", "train_batches") if key in data}
        kept["data"] = {**counts, "batch_hash": _read(record)}
    return kept


def carries(record: Mapping[str, Any]) -> bool:
    return "batch_units" in record or "batch_plan" in record


def counted(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Resolved records with each step of an attempt once, the last one written for it, in step order."""
    held: dict[Any, dict[int, Mapping[str, Any]]] = {}
    for record in records:
        held.setdefault(record.get("attempt", 0), {})[int(record["step"])] = record
    return [steps[step] for steps in held.values() for step in sorted(steps)]


class RankBatches:
    """What one rank gives. `arrive` takes every training record as written, `feed` those that count (`counted`): a
    launch may stand on a record that a later attempt replaced, and it is still that attempt's launch."""

    def __init__(self) -> None:
        self.attempts: dict[Any, dict[str, Any]] = {}
        self.rows: dict[Any, _Packed] = {}
        self.held: list[tuple[Packet, str | None, bool]] = []
        self.passes: set[str | None] = set()
        self.end: Mapping[str, Any] | None = None
        self.at: Any = None
        self.plan: dict[str, Any] | None = None

    def arrive(self, record: Mapping[str, Any]) -> None:
        if not carries(record):
            return
        step = int(record["step"])
        seen = self.attempts.setdefault(record.get("attempt", 0), {"launch": None, "from": step, "newest": step, "plan": None, "first": step})
        seen["from"], seen["newest"] = min(seen["from"], step), max(seen["newest"], step)
        units = _ev_batch.read_units(record)
        if units is not None and units["launch"] is not None:
            seen["launch"] = units["launch"]

    def feed(self, records: Iterable[Mapping[str, Any]]) -> None:
        for record in records:
            if not carries(record):
                continue
            attempt, step = record.get("attempt", 0), int(record["step"])
            if attempt != self.at:
                self._settle(None)
                self.at, self.plan = attempt, None
                self.passes.clear()
            if "batch_plan" in record:
                self.plan = _ev_batch.read_plan(record)
                if self.plan is not None and self.attempts[attempt]["plan"] is None:
                    self.attempts[attempt].update(plan=self.plan, first=step)
            units = _ev_batch.read_units(record)
            if units is None or self.plan is None or units["plan"] != self.plan["digest"]:
                continue
            if self.plan["world_size"] == 1:
                continue
            self._settle(units, step)
            self._take(record, step, units["groups"])

    def _take(self, record: Mapping[str, Any], step: int, groups: list[dict[str, Any]]) -> None:
        update = _ev_batch.Update(self.plan["plan"], groups, record, self.passes)
        own = update.own
        key = own[-1]["pass"] if own else None
        end = bool(own and own[-1]["end"])
        if not update.known or update.disagree:
            values = (None, None, None)
            proof = "unknown"
        elif update.unnamed_tail or update.unproven_tail:
            values = (None, None, None)
            proof = "ambiguous"
        else:
            values = (update.count, *(update.total(unit) for unit in UNITS))
            proof = "none" if not own else "open" if key is not None else "end" if end else "unknown"
        # A discarded prefix also participates in the recorded hash, so it cannot identify the kept samples.
        read = _read(record) if len(own) == len(groups) else None
        packet = Packet(step, *values, proof, None if read is None else int.from_bytes(
            hashlib.blake2b(read.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big"))
        if packet.proof == "open":
            if own[-1]["stream"]:
                packet = packet._replace(stream=(key, *own[-1]["stream"]))
            self.held.append((packet, key, end))
        else:
            self.rows.setdefault(self.at, _Packed()).append(packet)

    def _settle(self, units: Mapping[str, Any] | None, step: int | None = None) -> None:
        """What the next record, of `step`, says of the updates still open: their pass went on, ended, or nothing certain.
        That it ended counts only from the very next step: in a step between them that was lost it may have gone on. In
        a stream whose workers each end on a short batch, that the pass went on does not make a short one a fault.
        None: there is no next record in the attempt."""
        if not self.held or (units is not None and not units["groups"] and not units["ended"]):
            return
        passes = [group["pass"] for group in units["groups"]] if units is not None else []
        kept = []
        for packet, key, end in self.held:
            if key in passes:
                proof = "went_on"
            elif end or (units is not None and key in units["ended"] and step == packet.step + 1):
                proof = "end"
            elif passes or units is None or key in units["ended"]:
                proof = "unknown"
            else:
                kept.append((packet, key, end))
                continue
            self.rows.setdefault(self.at, _Packed()).append(packet._replace(proof=proof))
        self.held = kept

    def open(self) -> list[Packet]:
        """The updates a later record may still say more of, as they stand."""
        return [packet._replace(proof="end") if end or _ev_batch.pass_ended_at(self.end, self.at, packet.step)
                else packet for packet, _, end in self.held]

    def newest_attempt(self) -> Any:
        return next(reversed(self.attempts), None)

    def replaced_from(self, attempt: Any) -> float:
        """The step from which a later attempt of the rank did this one's updates again."""
        order = list(self.attempts)
        return min((self.attempts[later]["from"] for later in order[order.index(attempt) + 1:]), default=math.inf)

    def keyed(self) -> dict[Any, tuple[str, int]]:
        """Each attempt whose launch is known: the launch, and which of the rank's attempts under it this one is."""
        seen: dict[str, int] = {}
        out = {}
        for attempt, facts in self.attempts.items():
            launch = facts["launch"]
            if launch is not None:
                out[attempt] = (launch, seen.get(launch, 0))
                seen[launch] = seen.get(launch, 0) + 1
        return out


class _Found:
    """The first incident and the gaps of each category, the same whatever order they are found in."""

    def __init__(self) -> None:
        self.hits: dict[str, dict[str, Any]] = {}
        self.gaps: dict[tuple[str, str], dict[str, Any]] = {}
        self.pending: dict[str, str] = {}
        self.untold = False

    def hit(self, category: str, launch: str, facts: dict[str, Any], affected: int = 1) -> None:
        held = self.hits.get(category)
        total = affected + (held["affected_updates"] if held is not None else 0)
        if held is None or (facts["step"], launch) < (held["step"], held["launch"]):
            held = {"kind": _ev_batch.KIND, "category": category, **facts, "launch": launch}
        self.hits[category] = {**held, "affected_updates": total}

    def gap(self, category: str, code: str, step: int, records: int = 1, *, ranks: Iterable[int] = (),
            units: Iterable[str] = (), untold: bool = False) -> None:
        self.untold |= untold
        held = self.gaps.setdefault((category, code), {
            "check": code, "kinds": [_ev_batch.KIND], "category": category,
            "reason": RANKS_REASON if code == _ev_batch.RANKS_MISSING else _ev_batch.REASONS[code], "step": step, "records": 0})
        held["step"], held["records"] = min(held["step"], step), held["records"] + records
        if ranks:
            held["ranks"] = sorted({*held.get("ranks", ()), *ranks})
        if units:
            held["units"] = sorted({*held.get("units", ()), *units}, key=UNITS.index)
            reason = (_ev_batch.REASONS[code] if code != _ev_batch.UNITS_UNKNOWN else SHARED_REASON if "ranks" in held else
                      UNTOLD_REASON if self.untold else _ev_batch.REASONS[code])
            held["reason"] = reason.format(units=" and ".join(held["units"]))


class _Tally(NamedTuple):
    """What the whole updates of a launch came to. A sum that lacks one update's count is unknown."""

    compared: int = 0
    first: int | None = None
    last: int | None = None
    sums: tuple[int | None, ...] = (0,) * len(SUMS)

    def add(self, step: int, cell: Mapping[int, Packet], shared: list[int]) -> "_Tally":
        sums, apart = [], not shared and not _untold(cell)
        for held, unit in zip(self.sums, SUMS):
            values = [None if not apart and unit in UNITS else getattr(packet, unit) for packet in cell.values()]
            sums.append(None if held is None or None in values else held + sum(values))
        return _Tally(self.compared + 1, step if self.first is None else min(self.first, step),
                      step if self.last is None else max(self.last, step), tuple(sums))


class _Launch:
    """The updates of one launch: those waiting for a rank, and what the settled ones came to. An update is settled once
    every rank gave it, or once no rank that lacks it can give it any more: `lost` is the newest step settled so for
    want of each rank."""

    def __init__(self) -> None:
        self.plans: dict[int, dict[str, Any]] = {}
        self.firsts: dict[int, int] = {}
        self.cells: dict[int, dict[int, Packet]] = {}
        self.touched: set[int] = set()
        self.found = _Found()
        self.replaced: float = math.inf
        self.lost: dict[int, int] = {}
        self.tally = _Tally()
        # Only settled updates spend a worker's allowance. The newest step is reconsidered at every look.
        self.worker_ends: Counter = Counter()

    def world(self) -> int | None:
        sizes = {plan["world_size"] for plan in self.plans.values()}
        size = next(iter(sizes)) if len(sizes) == 1 else None
        return size if size is not None and max(self.plans) < size else None

    def scope(self) -> str:
        scopes = {plan["plan"]["scope"] for plan in self.plans.values()}
        return next(iter(scopes)) if len(scopes) == 1 else "mixed"

    def planned(self) -> dict[str, int] | None:
        """What an update of the whole job should hold: the job's plan where every rank declares the same, or the sum
        of the ranks' own. None where the ranks' plans cannot be put together."""
        plans = [plan["plan"] for plan in self.plans.values()]
        if self.scope() == "rank":
            return {unit: sum(plan[unit] for plan in plans) for unit in UNITS if all(unit in plan for plan in plans)}
        agree = all(plan.get(key) == plans[0].get(key) for plan in plans for key in (*SUMS, "tail"))
        return {unit: plans[0][unit] for unit in UNITS if unit in plans[0]} if self.scope() == "job" and agree else None

    def judge(self, found: _Found, launch: str, step: int, cell: Mapping[int, Packet], shared: list[int],
              ended: set[int]) -> bool:
        """One update that every rank gave, under a job's plan. False while it waits for more to be known of a pass."""
        planned = self.planned() or {}
        if planned and any(packet.proof == "ambiguous" for packet in cell.values()):
            found.gap("units", _ev_batch.PASS_UNKNOWN, step)
            return True
        if planned and (shared or _untold(cell)):
            found.gap("units", _ev_batch.UNITS_UNKNOWN, step, ranks=shared, units=planned, untold=not shared)
            return True
        unknown = [unit for unit in planned if any(getattr(packet, unit) is None for packet in cell.values())]
        if unknown:
            found.gap("units", _ev_batch.UNITS_UNKNOWN, step, units=unknown)
        observed_proofs = {"unknown" if packet.proof == "open" and rank in ended else packet.proof for rank, packet in cell.items()}
        settled = True
        for unit in planned:
            proofs = observed_proofs
            if unit in unknown:
                continue
            by_rank = {str(rank): getattr(cell[rank], unit) for rank in sorted(cell)}
            total = sum(by_rank.values())
            if total == planned[unit]:
                continue
            if total < planned[unit]:
                streams = [(r, p.stream) for r, p in sorted(cell.items()) if p.stream] if unit == "rows" else []
                if streams and all(missing is not None for _, (_, _, missing) in streams):
                    if unit == "rows" and total + sum(s[2] for _, s in streams) == planned[unit]:
                        continue
                elif streams and "unknown" not in proofs and all(p.proof == "went_on" or p.stream for p in cell.values()):
                    # Only the stream workers could explain the shortfall. It can be any one of them.
                    passes = tuple((r, s[0]) for r, s in streams)
                    if self.worker_ends[passes] < sum(s[1] for _, s in streams):
                        if "end" in proofs:
                            continue
                        if "open" in proofs:
                            settled = False
                            continue
                        if found is self.found:
                            self.worker_ends[passes] += 1
                        found.gap("units", _ev_batch.PASS_UNKNOWN, step)
                        continue
                    proofs = {"went_on"}
                if "end" in proofs:
                    continue
            if total < planned[unit] and "open" in proofs:
                settled = False
                continue
            if total < planned[unit] and "unknown" in proofs:
                found.gap("units", _ev_batch.PASS_UNKNOWN, step)
                continue
            found.hit("units", launch, {
                "step": step, "ranks": sorted(cell), "unit": unit, "planned": planned[unit], "observed": total,
                "by_rank": by_rank, "reason": (f"the ranks' {unit} of the update add up to more than planned for the job"
                                               if total > planned[unit] else
                                               f"the ranks' {unit} of the update add up to fewer than planned for the job,"
                                               " and no rank's pass ended there")})
            break
        return settled


class BatchRanks:
    """A run's comparison, given every rank's `RankBatches` at each look (`update`). What a look costs is what is new
    and what still waits for a rank. It starts over from what the ranks keep when a rank is judged again from its first
    part (a new generation), and when an update settled for want of a rank may be given or is rolled back after all."""

    def __init__(self) -> None:
        self.launches: dict[tuple[str, int], _Launch] = {}
        self.given: dict[int, tuple[Any, dict[Any, int]]] = {}

    def update(self, sources: Mapping[int, tuple[Any, RankBatches | None]], ended: Iterable[int] = ()) -> dict[str, Any] | None:
        """The result over every rank's updates, or None where no rank of a job of several declares a plan. `sources`
        is each rank's generation and what it gave (None: nothing can be read of it), `ended` the ranks that ended."""
        ended = set(ended)
        if any(rank not in sources or sources[rank][0] != generation for rank, (generation, _) in self.given.items()):
            self.launches, self.given = {}, {}
        ranks = {rank: held for rank, (_, held) in sorted(sources.items()) if held is not None and held.attempts}
        keyed = {rank: held.keyed() for rank, held in ranks.items()}
        if self._absorb(sources, ranks, keyed) or any(self._unsettled(key, launch, ranks, keyed, ended)
                                                      for key, launch in self.launches.items() if launch.lost):
            self.launches, self.given = {}, {}
            self._absorb(sources, ranks, keyed)
        return self._result(ranks, keyed, ended)

    def _absorb(self, sources, ranks, keyed) -> bool:
        """Take what is new of every rank. True when it holds an update that was settled for want of that rank."""
        again = False
        for rank, held in ranks.items():
            offsets = self.given.setdefault(rank, (sources[rank][0], {}))[1]
            for attempt, key in keyed[rank].items():
                facts = held.attempts[attempt]
                if facts["plan"] is None or facts["plan"]["world_size"] == 1:
                    continue
                launch = self.launches.setdefault(key, _Launch())
                launch.plans[rank], launch.firsts[rank] = facts["plan"], facts["first"]
                launch.replaced = min(launch.replaced, held.replaced_from(attempt))
                rows = held.rows.get(attempt)
                if rows is None:
                    continue
                for packet in rows.since(offsets.get(attempt, 0)):
                    launch.cells.setdefault(packet.step, {})[rank] = packet
                    launch.touched.add(packet.step)
                    again = again or packet.step <= launch.lost.get(rank, -1)
                offsets[attempt] = len(rows)
        return again

    def _unsettled(self, key, launch, ranks, keyed, ended) -> bool:
        gone_below = self._gone_below(ranks, keyed, ended, key)
        return launch.replaced <= max(launch.lost.values()) or any(step >= gone_below(rank) for rank, step in launch.lost.items())

    @staticmethod
    def _gone_below(ranks, keyed, ended, key) -> Callable[[int], float]:
        """For one launch: the step below which a rank can no longer give an update it has not given."""
        @functools.cache
        def later() -> set[tuple[str, int]]:
            orders = [list(own.values()) for own in keyed.values()]
            return {after for order in orders if key in order for after in order[order.index(key) + 1:]}

        over = all(rank in ended for rank in ranks)

        @functools.cache
        def below(rank: int) -> float:
            if over or rank in ended:
                return math.inf
            for attempt, own in keyed.get(rank, {}).items():
                if own == key:
                    return ranks[rank].attempts[attempt]["newest"] if attempt == ranks[rank].newest_attempt() else math.inf
            return math.inf if later().intersection(keyed.get(rank, {}).values()) else -math.inf

        return below

    def _result(self, ranks, keyed, ended) -> dict[str, Any] | None:
        found = _Found()
        scopes: set[str] = set()
        job = False
        looked: list[dict[str, Any]] = []
        for rank, held in ranks.items():
            for attempt, facts in held.attempts.items():
                plan = facts["plan"]
                if plan is None or plan["world_size"] == 1:
                    continue
                scopes.add(plan["plan"]["scope"])
                own = plan["plan"]["scope"] == "job" and any(unit in plan["plan"] for unit in UNITS)
                job = job or own
                if facts["launch"] is None:
                    late = attempt == held.newest_attempt() and rank not in ended
                    for category in CATEGORIES if own else CATEGORIES[1:]:
                        self._missing(found, category, facts["first"], late, max(len(held.rows.get(attempt, ())), 1), [rank])
        if not scopes:
            return None
        resized = self._resized(ranks, keyed)
        for key, launch in sorted(self.launches.items(), key=lambda item: (min(item[1].firsts.values()), item[0])):
            looked.append(self._look(found, key, launch, ranks, keyed, ended, key in resized))
        states: dict[str, dict[str, Any]] = {}
        compared = sum(entry["updates_compared"] for entry in looked)
        for category in CATEGORIES:
            codes = sorted((code for held, code in found.gaps if held == category), key=_ev_batch.CODES.index)
            declared = category == "plan_inconsistent" or job
            state = ("mismatch" if category in found.hits else "unavailable" if codes else
                     "pending" if category in found.pending else "matched" if declared else "not_declared")
            states[category] = {"state": state, "compared": compared if category == "units" else len(looked),
                                **({"not_checked": codes} if codes else {}),
                                **({"waits_for": found.pending[category]} if category in found.pending else {})}
        gaps = [found.gaps[key] for key in sorted(found.gaps, key=lambda k: (CATEGORIES.index(k[0]), _ev_batch.CODES.index(k[1])))]
        return copy.deepcopy({
            "v": 1, "scope": next(iter(scopes)) if len(scopes) == 1 else "mixed",
            "launches": looked[-LAUNCHES:], **({"launches_omitted": len(looked) - LAUNCHES} if len(looked) > LAUNCHES else {}),
            "categories": states,
            "check": {"value": "unavailable" if gaps else "checked", "records": compared,
                      "pending": [category for category in CATEGORIES if category in found.pending]},
            "not_checked": gaps,
            "incidents": [found.hits[category] for category in CATEGORIES if category in found.hits],
        })

    @staticmethod
    def _missing(found: _Found, category: str, step: int, late: bool, records: int, ranks: Iterable[int]) -> None:
        if late:
            found.pending.setdefault(category, _ev_batch.RANKS_MISSING)
        else:
            found.gap(category, _ev_batch.RANKS_MISSING, step, records, ranks=ranks)

    @staticmethod
    def _resized(ranks, keyed) -> set[tuple[str, int]]:
        """The launches that a rank came to after one of another world size."""
        out = set()
        for rank, held in ranks.items():
            sizes = set()
            for attempt, facts in held.attempts.items():
                if facts["plan"] is not None:
                    sizes.add(facts["plan"]["world_size"])
                    if len(sizes) > 1 and attempt in keyed.get(rank, {}):
                        out.add(keyed[rank][attempt])
        return out

    def _look(self, found: _Found, key: tuple[str, int], launch: _Launch, ranks, keyed, ended, resized) -> dict[str, Any]:
        """One launch as it stands now, its settled updates counted once and for all on the way. A job's batch is not put
        together in a launch that came after one of another world size."""
        step, name = min(launch.firsts.values()), key[0]
        world, scope, planned = launch.world(), launch.scope(), launch.planned()
        judged = scope != "rank" and any(unit in plan["plan"] for plan in launch.plans.values() for unit in UNITS)
        tally = _Tally()
        gone_below = self._gone_below(ranks, keyed, ended, key)
        digests: dict[str, list[int]] = {}
        for rank in sorted(launch.plans):
            digests.setdefault(launch.plans[rank]["digest"], []).append(rank)
        if len(digests) > 1:
            plans = [launch.plans[held[0]]["plan"] for held in digests.values()]
            differ = [one for one in _ev_batch._plan.KEYS if len({repr(plan.get(one)) for plan in plans}) > 1]
            found.hit("plan_inconsistent", name, {
                "step": step, "ranks": sorted(launch.plans), "keys": differ,
                "plans": [{"ranks": held, "plan": dict(plan)} for held, plan in zip(digests.values(), plans)],
                "reason": f"the ranks of one launch declare different plans ({', '.join(differ)})"})
        absent = sorted(set(range(world)) - set(launch.plans)) if world is not None and world <= 65536 else []
        if world is None:
            for category in CATEGORIES if judged else CATEGORIES[1:]:
                self._missing(found, category, step, False, max(len(launch.cells), 1), launch.plans)
        elif len(launch.plans) < world:
            late = not any(step < gone_below(rank) for rank in absent)
            for category in CATEGORIES if judged else CATEGORIES[1:]:
                self._missing(found, category, step, late, max(len(launch.cells), 1), absent)
        elif resized and judged:
            updates = max(len(ranks[rank].rows.get(attempt, ())) for rank, own in keyed.items() if rank in ranks
                          for attempt, held in own.items() if held == key)
            self._missing(found, "units", step, False, max(updates, 1), launch.plans)
            launch.cells.clear()
            launch.touched = set()
        elif planned is None:
            if judged:
                self._missing(found, "units", step, False, max(len(launch.cells), 1), launch.plans)
        else:
            tally = self._updates(found, key, launch, world, judged, ranks, keyed, ended, gone_below)
        return {"launch": name, "world_size": world, "ranks": sorted(launch.plans), "scope": scope,
                "updates_compared": tally.compared, "steps": [tally.first, tally.last] if tally.compared else None,
                "sums": dict(zip(SUMS, tally.sums)) if tally.compared else None,
                "planned_per_update": planned or None}

    def _updates(self, found, key, launch, world, judged, ranks, keyed, ended, gone_below) -> _Tally:
        """Judge a launch every rank of which gave its plan: what is settled once, into the launch, and what still waits
        for a rank or for a pass at every look. The sums, with the newest updates of ranks that stand open."""
        name = key[0]
        for step in sorted(launch.touched):
            cell = launch.cells.get(step)
            if cell is None or len(cell) < world:
                continue
            shared = _shared(cell)
            if judged:
                launch.judge(launch.found, name, step, cell, shared, ended)
            launch.tally = launch.tally.add(step, cell, shared)
            del launch.cells[step]
        launch.touched = set()
        tally = launch.tally
        waiting = {step: dict(cell) for step, cell in launch.cells.items()}
        for rank, held in ranks.items():
            if keyed[rank].get(held.at) == key:
                for packet in held.open():
                    waiting.setdefault(packet.step, {})[rank] = packet
        for step in sorted(waiting):
            if step >= launch.replaced:
                launch.cells.pop(step, None)
                continue
            cell = waiting[step]
            if len(cell) == world:
                shared = _shared(cell)
                if judged and not launch.judge(found, name, step, cell, shared, ended):
                    found.pending.setdefault("units", _ev_batch.PASS_UNKNOWN)
                else:
                    tally = tally.add(step, cell, shared)
                continue
            lacks = [rank for rank in range(world) if rank not in cell]
            gone = [rank for rank in lacks if step < gone_below(rank)]
            into = found
            if len(gone) == len(lacks) and len(launch.cells.get(step, ())) == len(cell):
                into = launch.found
                launch.lost.update((rank, max(step, launch.lost.get(rank, step))) for rank in gone)
                del launch.cells[step]
            if judged:
                self._missing(into, "units", step, not gone, 1, gone)
        for category, hit in launch.found.hits.items():
            found.hit(category, name, {k: v for k, v in hit.items() if k not in ("kind", "category", "launch", "affected_updates")},
                      hit["affected_updates"])
        for (category, code), gap in launch.found.gaps.items():
            found.gap(category, code, gap["step"], gap["records"], ranks=gap.get("ranks", ()), units=gap.get("units", ()),
                      untold=launch.found.untold and category == "units" and code == _ev_batch.UNITS_UNKNOWN)
        return tally


def of_records(training: Iterable[Mapping[str, Any]], resolved: Iterable[Mapping[str, Any]]) -> dict[int, RankBatches]:
    """Each rank's `RankBatches` from every training record as written and those that count, for local files."""
    out: dict[int, RankBatches] = {}
    for record in training:
        out.setdefault(int(record.get("rank", 0)), RankBatches()).arrive(record)
    mine: dict[int, list[Mapping[str, Any]]] = {}
    for record in resolved:
        mine.setdefault(int(record.get("rank", 0)), []).append(record)
    for rank, records in mine.items():
        out[rank].feed(counted(records))
    return out


def worst(states: Iterable[str]) -> str:
    return max(states, key=SEVERITY.index, default="not_declared")


def stored(result: Any) -> dict[str, Any] | None:
    """A status's `replica.batch_plan` when it has the shape `BatchRanks` gives, else None."""
    if not isinstance(result, Mapping) or result.get("v") != 1:
        return None
    categories, check = result.get("categories"), result.get("check")
    gaps, hits = result.get("not_checked"), result.get("incidents")
    if (not isinstance(categories, Mapping) or set(categories) != set(CATEGORIES)
            or not all(isinstance(entry, Mapping) and entry.get("state") in SEVERITY for entry in categories.values())
            or not isinstance(check, Mapping) or not isinstance(gaps, list) or not isinstance(hits, list)
            or not isinstance(result.get("launches"), list)
            or check.get("value") != ("unavailable" if gaps else "checked")
            or not all(isinstance(gap, Mapping) and gap.get("check") in _ev_batch.CODES and gap.get("category") in CATEGORIES
                       for gap in gaps)
            or not all(isinstance(hit, Mapping) and hit.get("kind") == _ev_batch.KIND and hit.get("category") in CATEGORIES
                       and isinstance(hit.get("ranks"), list) for hit in hits)
            or {hit["category"] for hit in hits} != {name for name, entry in categories.items() if entry["state"] == "mismatch"}):
        return None
    return {**result, "incidents": [{k: v for k, v in hit.items() if k not in ("sentence", "proven", "guidance")} for hit in hits]}
