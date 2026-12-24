"""Step records as a plain training loop writes them, judged by the detectors, for the guidance tests.

Every incident here is the detectors' own (`build_evidence`), never a hand-written one. The planted numbers are the
module's constants, so a test works its expected values out from them without reading the guidance or the detector.
`checks` holds what the contract requires of any guidance, and the wording gate.
"""

import copy
import re

from tensorquill import build_evidence
from tensorquill.evidence_all_ranks import combine_rank_evidence

SPIKE_STEP = 30
SPIKE_TOTAL = 60.0
RISING = "tiny.bias"
UPDATE_STEP = 120
UPDATE_JUMP = 3.0
FLAT_STEP = 105
NAN_STEP, RESUME_STEP = 27, 20
SKIP_FIRST, SKIP_LAST = 12, 21
FUTURE_KIND = "fp8_scale_underflow"
SECRET = "sk-PLANTED-9f2c"
HOSTILE = "blocks.0\u202e\x1b[31m<script>alert(1)</script>\n" + SECRET + "?X-Amz-Signature=" + "a" * 10_000


def digest(step):
    return f"v2:{step + 4096:016x}"


def row(step, *, attempt=1, rank=0, batch=True, **fields):
    """One step record. With `batch`, two training microbatches with a whole-update hash and a reference each."""
    base = {"schema_version": 1, "run_id": "guide", "rank": rank, "attempt": attempt, "step": step, "ts": float(step)}
    if batch:
        base.update(microbatches=2, data={
            "batches": 2, "train_batches": 2, "batch_hash": digest(step), "loss_tokens": 64,
            "microbatches": [{"mb": 0, "ref": {"indices": [2 * step]}}, {"mb": 1, "ref": {"indices": [2 * step + 1]}}]})
    base.update(fields)
    return base


def wobble(step, salt=0):
    return 0.9 + ((step * 37 + salt * 11) % 21) / 100


def loss(value, contributions=2):
    return {"name": "train/loss", "value": value, "contributions": contributions}


def rollback_records():
    """Attempt 1 reaches step 29; attempt 2 resumes at step 20 and its loss for the backward pass is NaN at step 27,
    where the gradient norm and the logged loss are finite."""
    rows = [row(s, grad_norm=wobble(s), lr=[1e-3], training_loss=loss(2.0), scalars={"loss": 2.0}) for s in range(30)]
    rows += [row(s, attempt=2, grad_norm=wobble(s), lr=[1e-3], training_loss=loss(2.0), scalars={"loss": 2.0})
             for s in range(RESUME_STEP, 30)]
    rows[30 + NAN_STEP - RESUME_STEP].update(training_loss=loss("nan"), scalars={"loss": 1.9}, grad_norm=1.1)
    return rows


def no_batch_records():
    """A layer output that is not finite at step 7 of a run that records no batch notes and identifies its training
    loss on steps 0 to 4 only."""
    rows = [row(s, batch=False, grad_norm=1.0, layers={"blocks.0": {"mean": 0.1, "std": 1.0, "abs_max": 3.0}},
                **({"training_loss": loss(2.0, 1)} if s < 5 else {})) for s in range(10)]
    rows[7]["layers"] = {"blocks.0": {"mean": "nan", "std": "nan", "abs_max": "nan"}}
    return rows


def total_spike_records(batch=True, parameters=True, steady=False):
    """One step whose total gradient norm is `SPIKE_TOTAL`; the steps after it are ordinary again."""
    rows = []
    for s in range(40):
        total = 1.0 if steady else wobble(s)
        norms = {"grad_norms": {"a.weight": total * 0.6, "b.weight": total * 0.4}} if parameters else {}
        rows.append(row(s, batch=batch, grad_norm=total, scalars={"loss": 2.0 - s / 100}, **norms))
    rows[SPIKE_STEP]["grad_norm"] = SPIKE_TOTAL
    if parameters:
        rows[SPIKE_STEP]["grad_norms"] = {"a.weight": SPIKE_TOTAL * 0.6, "b.weight": SPIKE_TOTAL * 0.4}
    return rows


def parameter_spike_records(skipped=()):
    """`RISING` holds a hundred times its norm from `SPIKE_STEP` on while the total barely moves; the scaler skips the
    steps in `skipped`."""
    rows = []
    for s in range(40):
        high = s >= SPIKE_STEP
        norms = {"a.weight": wobble(s), RISING: 0.2 if high else 0.002 + (s % 3) * 1e-5}
        rows.append(row(s, grad_norm=wobble(s) + (0.2 if high else 0.0), grad_norms=norms))
    for s in skipped:
        rows[s].update(step_skipped=True, step_skipped_by="scaler")
    return rows


def update_sizes():
    """The largest update size of each step: it grows by 0.001 a step and by 0.5 on every tenth, so the mean of its
    changes is far above their median."""
    size, out = 1.0, []
    for s in range(140):
        out.append(size)
        size += 0.5 if s % 10 == 9 else 0.001
    return out


def update_spike_records(batch=True, lr=True):
    """`update_sizes`, raised by `UPDATE_JUMP` from `UPDATE_STEP` on."""
    sizes = update_sizes()
    rows = []
    for s in range(140):
        raised = sizes[s] + (UPDATE_JUMP if s >= UPDATE_STEP else 0.0)
        rate = {"lr": [1e-2 if s >= UPDATE_STEP else 1e-3]} if lr else {}
        rows.append(row(s, batch=batch, grad_norm=1.0, update_rms={"w": raised, "v": sizes[s] * 0.5}, **rate))
    return rows


def flat_update_records():
    rows = [row(s, grad_norm=1.0, update_rms={"w": 0.01}) for s in range(110)]
    rows[FLAT_STEP]["update_rms"] = {"w": 1.0}
    return rows


def skip_streak_records(scale=True):
    """The scaler skips steps `SKIP_FIRST` to 23 and halves its scale at each."""
    rows = [row(s, batch=False, grad_norm=1.0, step_skipped=False, **({"grad_scale": 65536.0} if scale else {}))
            for s in range(30)]
    for s in range(SKIP_FIRST, 24):
        rows[s].update(step_skipped=True, step_skipped_by="scaler")
        if scale:
            rows[s]["grad_scale"] = 65536.0 / 2 ** (s - SKIP_FIRST + 1)
    return rows


def low_scale_records(low=0.5, at=6):
    rows = [row(s, batch=False, grad_norm=1.0, step_skipped=False, grad_scale=4.0) for s in range(10)]
    rows[at]["grad_scale"] = low
    return rows


def weighted(step, observed, terms, *, rank=0, **declared):
    """A record whose loop declares a token mean and gives each microbatch's loss sum and target count."""
    return row(step, rank=rank, grad_norm=1.0, training_loss=loss(observed, len(terms)), loss_weighting={
        "objective": "token_mean", "rank_reduction": "local", "precision": "float32",
        "terms": [{"loss_sum": total, "target_count": count} for total, count in terms], **declared})


def weighting_records(missing_counts=False):
    """Step 3 reports the mean of two microbatch means, 1.5, where the declared token mean is 50 / 40. With
    `missing_counts`, step 1 gives no target count for a microbatch and the mismatching update is a skipped one."""
    rows = [weighted(s, 1.0, [(30.0, 30), (10.0, 10)]) for s in range(5)]
    rows[3] = weighted(3, (30.0 / 30 + 20.0 / 10) / 2, [(30.0, 30), (20.0, 10)])
    if missing_counts:
        rows[1] = weighted(1, 1.0, [(30.0, None), (10.0, 10)])
        rows[3]["step_skipped"] = True
    return rows


def cross_rank_weighting():
    """Two ranks of one window, each reporting 1.25 where the declared global token mean is 1850 / 1000."""
    rows = [dict(weighted(0, 1.25, terms, rank=rank, rank_reduction="global", world_size=2, window_id="w-0"),
                 attempt=rank + 1, step_skipped=False)
            for rank, terms in enumerate(([(20.0, 40), (30.0, 60)], [(800.0, 400), (1000.0, 500)]))]
    return rows, combine_rank_evidence({r: build_evidence([x for x in rows if x["rank"] == r]) for r in (0, 1)},
                                       replica_records=rows)


def twice_records():
    return [row(s, grad_norm=1.0) for s in range(8)] + [row(5, grad_norm=1.0)]


def restarted_records(steps=4):
    """A second attempt that numbers its steps from 0 again."""
    return ([row(s, grad_norm=1.0) for s in range(max(8, steps))]
            + [row(s, attempt=2, grad_norm=1.0) for s in range(steps)])


def future_incident():
    """What a later judge could write: a kind this version does not hold, with text from the run in every field."""
    return {"kind": FUTURE_KIND, "class": "anomaly", "step": 8200, "rank": 0, "attempt": 1, "layer": HOSTILE,
            "scale": 1e-38, "first_step": 8190, "confirmed_step": 8200, "sentence": "FP8 scale underflowed in " + HOSTILE,
            "detail": {"note": HOSTILE, "deep": {"a": {"b": {"c": {"d": HOSTILE}}}}, "many": list(range(50))},
            HOSTILE: "a field named by the run", "scalars": {HOSTILE: {"value": 2.31, "median_before": 2.3}}}


def future_evidence():
    """One rank's evidence with `future_incident` beside what the detectors found, as a reader of a later report holds."""
    evidence = build_evidence(total_spike_records())
    evidence["incidents"].append(future_incident())
    return evidence


COMPLETE = {
    "non_finite": lambda: build_evidence(rollback_records()),
    "loss_weighting_mismatch": lambda: build_evidence(weighting_records()),
    "loss_scale_trouble": lambda: build_evidence(skip_streak_records()),
    "grad_spike": lambda: build_evidence(total_spike_records()),
    "update_spike": lambda: build_evidence(update_spike_records()),
    "repeated_steps": lambda: build_evidence(twice_records()),
}
INCOMPLETE = {
    "non_finite": lambda: build_evidence(no_batch_records()),
    "loss_weighting_mismatch": lambda: build_evidence(weighting_records(missing_counts=True)),
    "loss_scale_trouble": lambda: build_evidence(skip_streak_records(scale=False)),
    "grad_spike": lambda: build_evidence(total_spike_records(batch=False, parameters=False, steady=True)),
    "update_spike": lambda: build_evidence(update_spike_records(batch=False, lr=False)),
    "repeated_steps": lambda: build_evidence(restarted_records(steps=25)),
}
VARIANTS = {
    "grad_spike parameter rule": lambda: build_evidence(parameter_spike_records()),
    "update_spike flat history": lambda: build_evidence(flat_update_records()),
    "loss_scale_trouble low scale": lambda: build_evidence(low_scale_records()),
    "loss_weighting_mismatch across ranks": lambda: cross_rank_weighting()[1],
    "repeated_steps restarted numbering": lambda: build_evidence(restarted_records()),
    "unknown kind": future_evidence,
}


def marked(text):
    """A sanitizer for tests: it brackets what it was given, so the words this package wrote can be told from the run's."""
    return "\u27e6" + text.replace(SECRET, "<redacted>")[:120] + "\u27e7"


def authored(text):
    """`text` without what `marked` bracketed."""
    return re.sub("\u27e6[^\u27e6\u27e7]*\u27e7", "", text)


def strings(value, path=""):
    """Every string in a JSON value with where it is, keys included."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield f"{path}.{key}#key", key
            yield from strings(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from strings(item, f"{path}[{index}]")


_CAUSAL = re.compile(
    r"\b(caus(e|es|ed|ing|al)|because|due to|led to|leads? to|result(s|ed|ing)? in|triggered|explains? why|root cause"
    r"|proves?|proved|proof|confirms?|confirmed|responsible for|the reason (is|was)|blame[ds]?)\b", re.I)
_CONFIDENCE = re.compile(
    r"\b(confiden\w*|probab\w*|likel\w*|unlikely|certain\w*|odds|chances?|plausib\w*|most common\w*|usually|typically"
    r"|almost always|percent)\b|%", re.I)
_BAD_EXAMPLE = re.compile(r"\b(bad|corrupt(ed)?|faulty|poisoned|broken)\s+(example|sample|batch|microbatch|input|label)s?\b", re.I)
DISCLAIMER = "Possible explanations — hypotheses only, not established causes."
ELEMENTS = ("observed", "supporting_measurements", "location", "timing", "coverage_limits", "hypotheses", "next_check",
            "cannot_conclude", "incomplete_evidence_notes")
_SHAPE = {
    "top": {"guidance_version", "kind", "category", "class", "guidance_status", *ELEMENTS},
    "observed": {"summary", "facts"}, "fact": {"label", "value", "source_field"},
    "measurement": {"name", "status", "value", "step", "note"},
    "location": {"scope", "rank", "ranks", "attempt", "attempt_known", "step", "microbatch", "entities"},
    "microbatch": {"status", "batch_hash", "microbatches", "train_batches", "step_skipped", "references", "incomplete_reasons"},
    "entities": {"category", "layers", "modules", "parameters", "routers", "experts", "replica_group"},
    "timing": {"first_affected_step", "detected_at_step", "through_step", "lag_kind", "lag_basis", "interval_note"},
    "coverage_limits": {"proven_tier", "kind_check_state", "not_checked_reasons", "missing_ranks", "stopped_ranks",
                        "sampling_cadence_note", "scope_limit", "report_freshness"},
    "reason": {"check", "reason", "records", "first_step", "parameters", "ranks"},
    "hypotheses": {"disclaimer", "items"}, "hypothesis": {"id", "statement", "provenance_scope"},
    "next_check": {"action", "inspect", "what_it_separates"},
}
_VALUES = {
    "class": {"invariant", "anomaly", "observation", "unknown"},
    "status": {"present", "missing", "unavailable", "omitted_for_size"},
    "scope": {"rank", "cross_rank", "run_liveness", "external", "unknown"},
    "microbatch": {"verified", "partial", "unavailable", "not_applicable"},
    "lag_kind": {"immediate", "confirmation_streak", "sliding_window", "periodic_sample", "end_of_run", "cross_rank_join",
                 "watchdog_timeout", "external_snapshot", "unknown"},
    "proven_tier": {"gpu", "cpu", "untested", "unknown"},
    "kind_check_state": {"checked", "not_configured", "unavailable", "unknown"},
    "report_freshness": {"current", "stale_behind_stored", "pending_judge", "static_snapshot"},
}


def wording_problems(guidance):
    """What the wording gate refuses in one guidance, made with `marked` as its sanitizer: a causal assertion or a word
    of confidence anywhere in the package's own words, a number or a rank on a hypothesis, a hypothesis that is not
    neutral, an example called bad outside what cannot be concluded, more or less than one check."""
    problems = []
    hypotheses = guidance["hypotheses"]
    known = guidance["guidance_status"] == "known"
    if known and hypotheses["disclaimer"] != DISCLAIMER:
        problems.append(f"disclaimer: {hypotheses['disclaimer']!r}")
    for path, text in strings(guidance):
        own = authored(text)
        if path == ".hypotheses.disclaimer" and text == DISCLAIMER:
            continue
        for gate, name in ((_CAUSAL, "causal"), (_CONFIDENCE, "confidence")):
            if found := gate.search(own):
                problems.append(f"{name} wording {found.group(0)!r} at {path}")
        if not path.startswith(".cannot_conclude") and (found := _BAD_EXAMPLE.search(own)):
            problems.append(f"an example is called bad at {path}: {found.group(0)!r}")
    for index, item in enumerate(hypotheses["items"]):
        if set(item) != _SHAPE["hypothesis"]:
            problems.append(f"hypothesis {index} has the keys {sorted(item)}")
        if item.get("provenance_scope") != "neutral":
            problems.append(f"hypothesis {index} is not neutral")
        if re.search(r"\d", str(item.get("statement"))):
            problems.append(f"hypothesis {index} carries a number")
        if not re.search(r"\bmay\b", str(item.get("statement"))):
            problems.append(f"hypothesis {index} is not worded as a possibility")
    check = guidance["next_check"]
    if not isinstance(check.get("action"), str) or not check["action"].strip():
        problems.append("no next check")
    elif not re.search(r"\bbefore (changing|taking)\b", check["action"]) or authored(check["action"]).count(". ") > 0:
        problems.append(f"the next check is not one inspection before a change: {check['action']!r}")
    return problems


def contract_problems(guidance):
    """What is not as version one of the contract says in one guidance: a missing or extra key, a value outside its
    list, a known kind without hypotheses or an unknown one with any."""
    problems = []

    def keys(name, found):
        if not isinstance(found, dict) or set(found) != _SHAPE[name]:
            problems.append(f"{name}: {sorted(found) if isinstance(found, dict) else found!r}")
            return False
        return True

    def among(name, found):
        if found not in _VALUES[name]:
            problems.append(f"{name}: {found!r}")

    if not keys("top", guidance):
        return problems
    if guidance["guidance_version"] != 1 or guidance["guidance_status"] not in ("known", "unknown_kind_fallback"):
        problems.append("version or status")
    if guidance["guidance_status"] == "known":
        among("class", guidance["class"])
    elif not isinstance(guidance["class"], str) or not guidance["class"]:
        problems.append("no class")
    if keys("observed", guidance["observed"]):
        if not guidance["observed"]["summary"]:
            problems.append("empty summary")
        for fact in guidance["observed"]["facts"]:
            keys("fact", fact)
    for measurement in guidance["supporting_measurements"]:
        if keys("measurement", measurement):
            among("status", measurement["status"])
    location = guidance["location"]
    if keys("location", location):
        among("scope", location["scope"])
        if location["attempt_known"] is not (location["attempt"] is not None):
            problems.append("attempt_known")
        if keys("microbatch", location["microbatch"]):
            among("microbatch", location["microbatch"]["status"])
        keys("entities", location["entities"])
    if keys("timing", guidance["timing"]):
        among("lag_kind", guidance["timing"]["lag_kind"])
        if not guidance["timing"]["lag_basis"] or not guidance["timing"]["interval_note"]:
            problems.append("timing without a basis or a note")
    coverage = guidance["coverage_limits"]
    if keys("coverage_limits", coverage):
        for name in ("proven_tier", "kind_check_state", "report_freshness"):
            among(name, coverage[name])
        if not coverage["scope_limit"]:
            problems.append("no scope limit")
        for reason in coverage["not_checked_reasons"]:
            if keys("reason", reason) and not (isinstance(reason["ranks"], list)
                                               and all(type(rank) is int for rank in reason["ranks"])):
                problems.append("the ranks of a not_checked reason are not a list of ranks")
    if keys("hypotheses", guidance["hypotheses"]):
        items = guidance["hypotheses"]["items"]
        if bool(items) != (guidance["guidance_status"] == "known"):
            problems.append("hypotheses do not follow the status")
        if len({item.get("id") for item in items}) != len(items):
            problems.append("hypothesis ids repeat")
    if keys("next_check", guidance["next_check"]) and not guidance["next_check"]["inspect"]:
        problems.append("nothing to inspect")
    if not guidance["cannot_conclude"]:
        problems.append("nothing that cannot be concluded")
    return problems


def unchanged(make, read):
    """`read(document)` with the document compared before and after."""
    document = make()
    before = copy.deepcopy(document)
    found = read(document)
    assert document == before
    return document, found
