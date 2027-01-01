"""Estimates over validated local work and allocation windows, grouped by their original scope."""

from collections import defaultdict
from fractions import Fraction

_SECOND = 10**9
_HOUR = 3600 * _SECOND


def _segments(rows):
    allocations = []
    work = defaultdict(list)
    cuts = set()
    for row in rows:
        d = row["data"]
        start, end = int(d["start_ns"]), int(d["end_ns"])
        cuts.update((start, end))
        if row["family"] == "allocation":
            allocations.append((start, end, d))
        else:
            work[start, end, d["unit"]].append(d)
    allocations.sort(key=lambda a: a[0])

    def overlapping(start, end):
        return [(max(a, start), min(b, end), d) for a, b, d in allocations if a < end and b > start]

    for (start, end, unit), group in sorted(work.items(), key=lambda pair: pair[0][0]):
        clash = any(u == unit and a < end and b > start and (a, b) != (start, end) for a, b, u in work)
        yield start, end, overlapping(start, end), group, clash

    # Keep allocated time outside work windows, joining contiguous uncovered intervals.
    points = sorted(cuts)
    unused = []
    for start, end in zip(points[:-1], points[1:], strict=True):
        if any(a <= start < b for a, b, _ in work) or not any(a <= start < b for a, b, _ in allocations):
            continue
        if unused and unused[-1][1] == start:
            start, _ = unused.pop()
        unused.append((start, end))
    for start, end in unused:
        yield start, end, overlapping(start, end), [], False


def _estimate(start, end, allocations, work, clash, gaps):
    reasons = dict.fromkeys(gaps)

    def exclude(reason):
        reasons[reason] = None
        return False

    def ratio(n, d):
        try:
            value = float(Fraction(n, d))
            if value or not n:
                return value
        except OverflowError:
            pass
        exclude("outside_numeric_range")
        return None

    covered = start
    duration = capacity = 0
    devices = {}
    prices = defaultdict(Fraction)
    precision = allocations[0][2]["precision"] if allocations else None
    complete = priced = supported = True
    for a, b, d in allocations:
        if a > covered:
            complete = exclude("incomplete_allocation")
        covered = max(b, covered)
        price, currency, peak = d["hourly_price"], d["currency"], d["peak_flops"]
        if price is None:
            priced = exclude("missing_price")
        if peak is None:
            supported = exclude("missing_peak")
        if not precision or precision != d["precision"]:
            supported = exclude("mixed_or_missing_precision")
        previous = devices.get(d["device"])
        if previous and previous[0] > a:
            if previous[1:3] != (price, currency):
                priced = exclude("conflicting_prices")
            if previous[3] != peak:
                supported = exclude("conflicting_peaks")
            a = previous[0]
            if b <= a:
                continue
        devices[d["device"]] = (b, price, currency, peak)
        duration += b - a
        if currency:
            prices[currency] += (b - a) * Fraction(price)
        capacity += (b - a) * Fraction(peak or 0)
    if not devices:
        complete = exclude("no_matching_allocation")
    elif covered < end:
        complete = exclude("incomplete_allocation")

    counted = not reasons.keys() & {"incomplete_ranks", "incomplete_work"}
    if not work:
        counted = exclude("no_matching_work")
    if clash:
        counted = exclude("overlapping_work")
    partitions = {}
    unit = work[0]["unit"] if work else None
    modeled = compatible = True
    flops = 0
    for d in work:
        factor = d["flops_per_unit"]
        if factor is None:
            modeled = exclude("missing_flops_per_unit")
        if any(work[0][k] != d[k] for k in ("convention", "active_experts", "passes", "recomputation", "flops_per_unit")):
            modeled = exclude("conflicting_work")
        if not d["precision"] or devices and d["precision"] != precision:
            compatible = exclude("mixed_or_missing_precision")
        partition, n = d["partition"], int(d["units"])
        if partition in partitions:
            if partitions[partition] != n:
                counted = exclude("conflicting_counts")
            continue
        partitions[partition] = n
        flops += n * Fraction(factor or 0)
    n = sum(partitions.values())
    elapsed = end - start
    allocated = bool(devices) and not reasons.keys() & {"incomplete_ranks", "incomplete_allocations"}
    billable = allocated and priced
    currency = next(iter(prices)) if billable and len(prices) == 1 else None
    if len(prices) > 1:
        exclude("mixed_currencies")
    token = unit in ("valid_token", "supervised_token") and n > 0
    if counted and not token:
        exclude("no_positive_token_count")
    peak_known = allocated and complete and supported
    mfu = ratio(flops * _SECOND * 100, capacity) if counted and modeled and peak_known and compatible else None
    if mfu is not None and mfu > 100:
        exclude("exceeds_capacity")
    return dict(start_ns=str(start), end_ns=str(end), elapsed_seconds=elapsed / _SECOND,
                devices=len(devices), partitions=len(partitions), unit=unit, units=str(n) if counted else None,
                device_hours=duration / _HOUR if allocated else None, currency=currency,
                cost=ratio(prices[currency], _HOUR) if currency else None,
                subtotals=[[k, ratio(v, _HOUR)] for k, v in sorted(prices.items())]
                if billable and complete and len(prices) > 1 else [],
                cost_per_billion=ratio(prices[currency] * 10**9, _HOUR * n)
                if currency and complete and counted and token else None,
                achieved_flops=ratio(flops * _SECOND, elapsed) if modeled and counted else None,
                peak_flops=ratio(capacity, elapsed) if peak_known else None,
                mfu=mfu, reasons=list(reasons))


def resource_rates(doc, rows):
    """Per launch and step, count each device interval and each partition once. MFU is a percentage."""
    owners = {w["rank"]: w["launch"] for w in doc["identity"]["ranks"]}
    coverage = doc["basis"]["coverage"]
    ranks = len(doc["scope"])
    partial = ranks != len(owners) or coverage["unjudged"] or coverage["world_size"] not in (None, ranks)
    omitted = any(r["state"] != "observed" or not r["records"] or r["omitted"] for r in doc["coverage"])
    groups = defaultdict(list)
    missing = set()
    for row in rows:
        if row["status"] != "complete":
            missing.add((row["step"], row["family"]))
            continue
        d = row["data"]
        groups[owners[row["rank"]], row["step"], d["model"], d["target"], d["phase"], d["window"]].append(row)
    for (launch, step, model, target, phase, window), group in groups.items():
        gaps = []
        if partial:
            gaps.append("incomplete_ranks")
        if omitted or (step, "allocation") in missing:
            gaps.append("incomplete_allocations")
        if omitted or (step, "work") in missing:
            gaps.append("incomplete_work")
        for segment in _segments(group):
            yield dict(launch=launch, step=step, model=model, target=target, phase=phase, window=window,
                       **_estimate(*segment, gaps))
