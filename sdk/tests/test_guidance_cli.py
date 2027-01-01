"""The guidance the command line prints: one `Next check:` line under each finding of the summary, the full guidance
of every finding with `--guidance`, the references between findings of one update, and the shared sanitizer on every
string that comes from the run. Every expected line is written out here from what the case planted."""

from __future__ import annotations

import copy
import inspect
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from tensorquill import evidence_batch, evidence_guidance as guide, evidence_guidance_text as text, evidence_kinds
from tensorquill import evidence_summary, manifest
from tensorquill.evidence_all_ranks import combine_rank_evidence
from tensorquill.evidence_summary import incident_summary

import _guidance_cases as cases
from test_guidance_catalog import COMPLETE, INCOMPLETE, form_of, key_of

SDK = Path(__file__).resolve().parents[1]
PROPERTY = settings(max_examples=60, deadline=None, derandomize=True, database=None,
                    suppress_health_check=[HealthCheck.too_slow])
HEADINGS = ("Observed:", "Supporting measurements:", "Location:", "Timing:", "Coverage limits:",
            "Possible explanations — hypotheses only, not established causes.", "Next check:", "Cannot conclude:",
            "Incomplete evidence:")
DIFFERENT = "Not batch-grouped: verified batch differs across members."
UNAVAILABLE = ("Not batch-grouped: batch identity unavailable or unverified on one or more members; cannot determine"
               " whether they share a batch.")
HASH = "v2:000000000000101b"


def incidents_of(evidence):
    if "incidents" in evidence:
        return evidence["incidents"]
    return [group["incident"] for group in evidence["incident_groups"]] + evidence["run_incidents"]


def cue_lines(summary):
    return [line for line in summary.split("\n") if line.lstrip().startswith("Next check: ")]


def printed(evidence, sanitize=None):
    """The summary with its cues and the lines of the full guidance, as the command makes them from one reading."""
    read = text._read(evidence, sanitize)
    return evidence_summary._summary(evidence, text._cues(read)), text._full_lines(read)


def guidance_lines(evidence, sanitize=None):
    """Every line guidance adds for a document: the cue of each incident, then the full guidance."""
    read = text._read(evidence, sanitize)
    return [*(text._cue(found) for _, found in read), *text._full_lines(read)]


def test_the_catalog_holds_exactly_the_live_kinds_and_categories():
    assert {kind for kind, _ in guide._FORMS} == set(evidence_kinds.INCIDENT_CLASSES)
    assert {category for kind, category in guide._FORMS if kind == "batch_plan_mismatch"} == set(evidence_batch.CATEGORIES)
    assert {category for kind, category in guide._FORMS if kind != "batch_plan_mismatch"} == {None}
    assert len(guide._FORMS) == len(evidence_kinds.INCIDENT_CLASSES) - 1 + len(evidence_batch.CATEGORIES)
    assert set(guide._HYPOTHESES) == set(guide._FORMS)


def test_the_95_examples_keep_the_summary_and_gain_one_cue_and_the_nine_elements_each():
    examples = [(group, name, make) for group, made in (("complete", COMPLETE), ("incomplete", INCOMPLETE))
                for name, make in made.items()] + [("unknown", "unknown kind", cases.future_evidence)]
    assert len(COMPLETE) == len(INCOMPLETE) == 47 and len(examples) == 95
    named = shown = 0
    for group, name, make in examples:
        evidence = make()
        before = copy.deepcopy(evidence)
        plain = incident_summary(evidence)
        with_cues, full = printed(evidence, cases.marked)
        assert evidence == before, name
        lines = with_cues.split("\n")
        assert [line for line in lines if not line.lstrip().startswith("Next check: ")] == plain.split("\n"), name
        found = guide._read_guidance(evidence, sanitize=cases.marked)
        for incident, guidance in zip(incidents_of(evidence), found):
            wanted = form_of(name) if group != "unknown" else (cases.FUTURE_KIND, None)
            if key_of(incident) != wanted:
                continue
            named += 1
            cue = "Next check: " + guidance["next_check"]["action"]
            told = "incidents" in evidence or evidence.get("view") == "all_ranks"
            shown += told
            assert sum(line.strip() == cue for line in lines) == (1 if told else 0), name
            assert [text._cue(found) for _, found in text._read(evidence, cases.marked)].count(cue) == 1, name
            head = guidance["kind"] + (f" {guidance['category']}" if guidance["category"] else "") + f" ({guidance['class']}"
            start = next(i for i, line in enumerate(full) if line.startswith("Guidance ") and head in line)
            block = [full[start]]
            for line in full[start + 1:]:
                if line.startswith("Guidance "):
                    break
                block.append(line)
            assert [line.strip() for line in block if line.startswith("  ") and not line.startswith("   ")
                    and line.strip().startswith(HEADINGS)][:9] and all(
                        any(line.startswith("  " + heading) for line in block) for heading in HEADINGS
                        if group != "unknown" or not heading.startswith("Possible")), (name, block)
            if group == "unknown":
                assert f"  No hypotheses offered: '{guidance['kind']}' is not in this version's guidance catalog." in block
            assert any(line.startswith(f"  Coverage limits: proven tier {guidance['coverage_limits']['proven_tier']};")
                       for line in block), name
        for line in [*cue_lines(with_cues), *full]:
            own = cases.authored(line)
            assert line.isprintable(), (name, line)
            if not line.strip().startswith("Possible explanations"):
                assert not cases._CAUSAL.search(own) and not cases._CONFIDENCE.search(own), (name, line)
    assert named >= 95 and shown >= 80, (named, shown)


def test_a_filtered_loss_prints_its_cue_under_its_own_lines_and_the_full_guidance_names_its_tier():
    evidence = cases.COMPLETE["non_finite"]()
    cue = ("  Next check: Replay the recorded microbatches of step 27 on the weights of the checkpoint before it, in one"
           " forward and backward pass, and read each microbatch's raw loss, its count of supervised targets and the"
           " first tensor that is not finite, before changing the learning rate or the precision.")
    told, full = printed(evidence)
    lines = told.split("\n")
    assert lines[:5] == [
        "NaN or Inf at step 27 in training loss train/loss = nan",
        "  Logged at step 27: loss 1.9 (median before 2)",
        "  Rule proven: caught a planted failure on CPU only.",
        "  Batch for rank 0, attempt 2, step 27. 2 training notes. Hash v2:000000000000101b. References for 2 of 2"
        " microbatches. [{\"mb\": 0, \"ref\": {\"indices\": [54]}}, {\"mb\": 1, \"ref\": {\"indices\": [55]}}]",
        cue,
    ]
    assert full[0] == "Guidance 1 of 1: non_finite (invariant), rank 0, attempt 2, step 27"
    assert "  Observed: A value that is not finite was recorded at step 27 of attempt 2 in the identified training" \
           " loss train/loss (nan)." in full
    assert "  Location: scope rank; rank 0; attempt 2; step 27" in full
    assert "    Batch: verified; hash v2:000000000000101b; 2 of 2 microbatches noted" in full
    assert "  Timing: first affected step 27; detected at step 27; lag immediate" in full
    assert "  Coverage limits: proven tier cpu; kind check checked; report static_snapshot" in full
    assert cue in full
    assert full[-2:] == ["  Incomplete evidence:", "    - nothing noted"]


def spike(batch):
    return {"kind": "grad_spike", "class": "observation", "step": 27, "trigger": "total", "total_norm": 60.0,
            "batch": batch}


def batch_of(evidence):
    (incident,) = [hit for hit in evidence["incidents"] if hit["kind"] == "non_finite"]
    assert incident["batch"]["batch_hash"] == HASH and incident["batch"]["incomplete"] == []
    return incident["batch"]


def same_update(second_batch, all_ranks=False):
    """The complete non-finite loss of step 27, attempt 2, rank 0, with a gradient spike planted on the same update
    whose batch is `second_batch(the first one's batch)`, and rank 1 listed as unknown."""
    evidence = cases.COMPLETE["non_finite"]()
    evidence["incidents"].append(spike(second_batch(batch_of(evidence))))
    if all_ranks:
        evidence = combine_rank_evidence({0: evidence})
    evidence["unknown_ranks"] = [1]
    return evidence


NO_IDENTITY = lambda batch: {**batch, "batch_hash": None, "references": [],  # noqa: E731
                             "incomplete": ["hash_unavailable", "references_unavailable"]}
OTHER = lambda batch: {**batch, "batch_hash": "v2:00000000000000ff"}  # noqa: E731
SAME = lambda batch: copy.deepcopy(batch)  # noqa: E731


def reference(guidance):
    return [entry for entry in guidance["supporting_measurements"] if entry["name"] == "co_occurring_at_step"]


@pytest.mark.parametrize("all_ranks", [False, True])
def test_a_loss_with_a_verified_batch_and_a_spike_without_one_stay_apart_on_the_same_update(all_ranks):
    evidence = same_update(NO_IDENTITY, all_ranks)
    before = copy.deepcopy(evidence)
    loss, grad = sorted(guide._read_guidance(evidence, sanitize=manifest.sanitize_text), key=lambda g: g["kind"], reverse=True)
    assert evidence == before and (loss["kind"], grad["kind"]) == ("non_finite", "grad_spike")
    assert reference(loss) == [{
        "name": "co_occurring_at_step", "status": "present", "step": 27,
        "value": {"rank": 0, "attempt": 2, "step": 27, "batch_comparison": "unavailable_on_one_or_more_members",
                  "members": [{"kind": "grad_spike", "category": None, "class": "observation",
                               "microbatch_status": "unavailable"}]},
        "note": UNAVAILABLE}]
    assert reference(grad) == [{
        "name": "co_occurring_at_step", "status": "present", "step": 27,
        "value": {"rank": 0, "attempt": 2, "step": 27, "batch_comparison": "unavailable_on_one_or_more_members",
                  "members": [{"kind": "non_finite", "category": None, "class": "invariant",
                               "microbatch_status": "verified"}]},
        "note": UNAVAILABLE}]
    assert loss["location"]["microbatch"]["batch_hash"] == HASH
    assert grad["location"]["microbatch"] == {
        "status": "unavailable", "batch_hash": None, "microbatches": 2, "train_batches": 2, "step_skipped": None,
        "references": [], "incomplete_reasons": ["hash_unavailable", "references_unavailable"]}
    assert loss["coverage_limits"]["missing_ranks"] == grad["coverage_limits"]["missing_ranks"] == [1]
    full = printed(evidence)[1]
    heads = [i for i, line in enumerate(full) if line.startswith("Guidance ")]
    assert len(heads) == 2
    blocks = {full[at].split(": ")[1].split(" ")[0]: full[at:end] for at, end in zip(heads, [heads[1], len(full)])}
    assert blocks["non_finite"][0].endswith(": non_finite (invariant), rank 0, attempt 2, step 27")
    assert blocks["grad_spike"][0].endswith(": grad_spike (observation), rank 0, attempt 2, step 27")
    assert HASH in "\n".join(blocks["non_finite"]) and HASH not in "\n".join(blocks["grad_spike"])
    assert ("    - co_occurring_at_step (present) at step 27: rank 0, attempt 2, step 27; also recorded on this update:"
            " non_finite (invariant, batch verified). " + UNAVAILABLE) in blocks["grad_spike"]
    assert ("    - co_occurring_at_step (present) at step 27: rank 0, attempt 2, step 27; also recorded on this update:"
            " grad_spike (observation, batch unavailable). " + UNAVAILABLE) in blocks["non_finite"]
    assert not any(DIFFERENT in line for line in full)
    indent = "    " if all_ranks else "  "
    shown = {**evidence, "view": "all_ranks"} if all_ranks else evidence
    told = printed(shown)[0].split("\n")
    assert [line for line in told if not line.lstrip().startswith("Next check: ")] == incident_summary(shown).split("\n")
    assert [line for line in told if line.lstrip().startswith("Next check: ")] == sorted(
        [indent + "Next check: " + found["next_check"]["action"] for found in (loss, grad)],
        key=lambda line: ("Replay" in line) == all_ranks)
    assert "    Missing ranks: 1" in blocks["grad_spike"] and "    Missing ranks: 1" in blocks["non_finite"]


@pytest.mark.parametrize("all_ranks", [False, True])
def test_verified_different_and_verified_identical_batches_are_told_apart(all_ranks):
    loss, grad = guide._read_guidance(same_update(OTHER, all_ranks), sanitize=manifest.sanitize_text)
    for found in (loss, grad):
        (entry,) = reference(found)
        assert entry["value"]["batch_comparison"] == "verified_different" and entry["note"] == DIFFERENT
    loss, grad = guide._read_guidance(same_update(SAME, all_ranks), sanitize=manifest.sanitize_text)
    for found in (loss, grad):
        (entry,) = reference(found)
        assert entry["value"]["batch_comparison"] == "verified_identical"
        assert entry["note"] == "Verified identical whole-update batch on every member."


def test_findings_of_other_steps_attempts_or_without_a_step_get_no_reference():
    evidence = cases.COMPLETE["non_finite"]()
    batch = batch_of(evidence)
    evidence["incidents"] += [
        {**spike({**batch, "step": 28}), "step": 28},
        spike({**batch, "attempt": 1}),
        {"kind": "later_kind", "class": "anomaly", "step": "27"},
    ]
    assert [reference(found) for found in guide._read_guidance(evidence, sanitize=str)] == [[], [], [], []]


@pytest.mark.parametrize("all_ranks", [False, True])
def test_identical_batches_are_not_compared_at_a_step_the_rank_wrote_more_than_once_or_may_have(all_ranks):
    """A step that `repeated_steps` lists, or one it may have left unlisted (it counts more repeated steps than it
    lists), may hold two updates, so two verified batches there are not called identical. The repeated steps are
    planted at step 20, away from the update of step 27, so that incident is no member of the reference."""
    def compared(steps, repeated):
        evidence = cases.COMPLETE["non_finite"]()
        evidence["incidents"] += [spike(copy.deepcopy(batch_of(evidence))),
                                  {"kind": "repeated_steps", "class": "invariant", "step": 20, "attempt": 2,
                                   "repeated": repeated, "steps": steps}]
        if all_ranks:
            evidence = combine_rank_evidence({0: evidence})
        found = guide._read_guidance(evidence, sanitize=manifest.sanitize_text)
        assert [reference(guidance) for guidance in found if guidance["kind"] == "repeated_steps"] == [[]]
        return [entry["value"]["batch_comparison"] for guidance in found for entry in reference(guidance)]

    assert compared([20], 1) == ["verified_identical"] * 2
    assert compared([20, 27], 2) == ["unavailable_on_one_or_more_members"] * 2
    assert compared([20], 3) == ["unavailable_on_one_or_more_members"] * 2


def test_a_finding_that_names_no_attempt_goes_with_every_attempt_of_its_update_both_ways():
    """Of three findings of rank 0 at step 27, one of attempt 2, one of attempt 1 and one that names no attempt: each
    named one refers to the unnamed one, and the unnamed one to both, with no attempt shared and no batches compared."""
    evidence = cases.COMPLETE["non_finite"]()
    batch = batch_of(evidence)
    evidence["incidents"] += [spike({**batch, "attempt": 1}),
                              {"kind": "grad_spike", "class": "observation", "step": 27, "trigger": "total",
                               "total_norm": 60.0}]
    found = guide._read_guidance(evidence, sanitize=manifest.sanitize_text)
    assert [guidance["location"]["attempt"] for guidance in found] == [2, 1, None]
    assert [[(entry["value"]["attempt"], entry["value"]["batch_comparison"],
              [member["kind"] for member in entry["value"]["members"]]) for entry in reference(guidance)]
            for guidance in found] == [
        [(None, "unavailable_on_one_or_more_members", ["grad_spike"])],
        [(None, "unavailable_on_one_or_more_members", ["grad_spike"])],
        [(None, "unavailable_on_one_or_more_members", ["non_finite", "grad_spike"])]]
    assert [member["microbatch_status"] for member in reference(found[2])[0]["value"]["members"]] == [
        "verified", "verified"]


SIGNED = "https://bucket.example.com/data/shard-0.jsonl?X-Amz-Signature=PLANTEDSIG9f2c&X-Amz-Credential=PLANTEDCRED"
TOKEN = "password=PLANTED-not-a-provider-key-0123"
BARE_QUERY = "store/blob?sv=2020&sig=PLANTEDSIG9f2c"
LOCAL = "/Users/planted-person/secret-project/train.jsonl"
BIDI = "blocks.0\u202e\x1b[31m\u2066evil\x07"
MARKUP = "<script>alert(1)</script>[x](javascript:1)\n# heading"
LONG = "layer." + "a" * 10_000


def hostile_evidence(value, where):
    """One rank's evidence in which `value` stands in the field `where` names."""
    evidence = cases.COMPLETE["grad_spike"]()
    future = {"kind": "later_kind", "class": "anomaly", "step": 30, "sentence": "A later rule fired at step 30."}
    evidence["incidents"].append(future)
    if where == "unknown key":
        future[value] = 1
    elif where == "unknown value":
        future["new_field"] = value
    elif where == "nested unknown":
        future["new_field"] = {"inner": [value, {value: value}]}
    elif where == "kind":
        future["kind"] = value
    elif where == "class":
        future["class"] = value
    elif where == "sentence":
        future["sentence"] = value
    elif where == "scalar name":
        future["scalars"] = {value: {"value": 1.0}}
    elif where == "name":
        evidence["incidents"][0]["parameters"] = [{"name": value, "norm": 1.0}]
        evidence["incidents"][0]["top_parameter"] = value
    elif where == "not_checked reason":
        evidence["not_checked"] = [*evidence.get("not_checked", ()), {"check": value, "kinds": ["grad_spike"],
                                                                      "reason": value, "parameters": [value]}]
    elif where == "reference":
        loss = cases.COMPLETE["non_finite"]()
        (incident,) = loss["incidents"]
        incident["batch"]["references"] = [{"mb": 0, "ref": {"ids": [value]}}, {"mb": 1, "ref": {"ids": ["kept-id"]}}]
        return loss
    elif where == "checkpoint label":
        evidence["incidents"].append({"kind": "resume_incomplete", "class": "invariant", "step": 3, "resumes": 1, "note": value,
                                      "changes": [{"checkpoint": value, "label": value, "missing": [value]}]})
    elif where == "external source":
        evidence["incidents"].append({"kind": "traincheck_violation", "class": "invariant", "step": 3, "source": value,
                                      "note": value, "distinct_invariants_violated": 1})
    else:
        raise AssertionError(where)
    return evidence


FIELDS = ("unknown key", "unknown value", "nested unknown", "kind", "class", "sentence", "scalar name", "name",
          "not_checked reason", "reference", "checkpoint label", "external source")


@pytest.mark.parametrize("where", FIELDS)
def test_named_private_values_never_reach_a_guidance_line(where):
    for value, secrets in ((SIGNED, ("PLANTEDSIG9f2c", "PLANTEDCRED", "X-Amz")), (TOKEN, ("PLANTED-not",)), (BARE_QUERY, ("PLANTEDSIG",)),
                           (LOCAL, ("planted-person", "secret-project")), (BIDI, ("\u202e", "\x1b", "\u2066", "\x07")),
                           (MARKUP, ("\n",)), (LONG, ("a" * 201,))):
        evidence = hostile_evidence(value, where)
        before = copy.deepcopy(evidence)
        lines = guidance_lines(evidence)
        assert evidence == before
        for line in lines:
            assert line.isprintable(), (where, line)
            for secret in secrets:
                assert secret not in line, (where, secret, line)


def test_the_guidance_lines_use_the_shared_sanitizer_by_default_and_clean_before_they_cut():
    assert text._default_sanitize(LOCAL) == manifest.sanitize_text(LOCAL) == "<redacted:private_path>"
    late = "p" * 300 + " " + LOCAL
    evidence = hostile_evidence(late, "unknown value")
    lines = guidance_lines(evidence)
    assert any("new_field: <redacted:private_path>" in line for line in lines)
    assert not any("ppp" in line for line in lines)
    seen = []

    def recording(value):
        seen.append(value)
        return cases.marked(value)

    guidance_lines(hostile_evidence(LONG, "unknown value"), recording)
    assert LONG in seen and all(isinstance(value, str) for value in seen)


private_values = st.one_of(
    st.builds(lambda host, path, sig: f"https://{host}.example.com/{path}?X-Amz-Signature=SECRET{sig}&X-Amz-Expires=60",
              st.text("abcdefghij", min_size=1, max_size=8), st.text("abcdefghij/", min_size=1, max_size=12),
              st.text("0123456789abcdef", min_size=8, max_size=40)),
    st.builds(lambda name, body: f"{name}=SECRET{body}", st.sampled_from(["token", "api_key", "password"]),
              st.text("0123456789abcdefghijklmnopqrstuvwxyz", min_size=12, max_size=24)),
    st.builds(lambda root, user, rest: f"{root}/SECRET{user}/{rest}", st.sampled_from(["/Users", "/home", "/root/x"]),
              st.text("abcdefghij", min_size=1, max_size=8), st.text("abcdefghij/._ ", min_size=1, max_size=20)),
    st.builds(lambda before, mark, after: before + mark + after, st.text("abc.0", max_size=6),
              st.sampled_from(["\u202e", "\u202d", "\u2066", "\u2069", "\x1b[31m", "\x00", "\r\n", "\x07", "\u2028",
                               "\ud800"]), st.text(max_size=12)),
    st.builds(lambda tag, body: f"<{tag}>{body}</{tag}>\n[a](javascript:{body})", st.sampled_from(["script", "img", "b"]),
              st.text("abc<>&\"'`|*_#", max_size=12)),
    st.builds(lambda unit, count: unit * count, st.text("ab/. \u00e9", min_size=1, max_size=4),
              st.integers(min_value=100, max_value=4000)),
)


NAMED_PRIVATE = (
    ("https://bucket.example.com/a/b?X-Amz-Signature=SECRET0123456789abcdef&X-Amz-Expires=60", ""),
    ("password=SECRET0123456789abcdef", ""),
    ("/Users/SECRETperson/project/train.jsonl", ""),
    ("password=SECRET0123456789abcdef", "/home/SECRETperson/x"),
    ("blocks.0\u202eab", ""),
    ("ab\ud800", ""),
    ("ab" * 150, ""),
)


@pytest.mark.parametrize("where", FIELDS)
def test_generated_private_values_in_every_field_stay_out_and_every_line_is_one_line(where):
    """The seven rows of `NAMED_PRIVATE` go through the same checks first, and what they reach is asked exactly: five
    values the sanitizer replaces, four of them with a planted secret that it keeps out; two that are not printable,
    one of them a lone surrogate; one over the limit of 200; and five short enough to reach the sanitizer through a
    reference, which shows at most 127 characters and no surrogate. Of the drawn values only a floor is asked, where
    most of them qualify. How many drawn values reach a case is no fixed number: Hypothesis takes constants from the
    modules the process has loaded, so `derandomize` gives the same values only to processes that loaded the same
    modules. Measured on Dec 25, 2026 with Hypothesis 6.178.0, for the reference field: a run of this file alone drew
    30 values short enough to be shown, a run that had collected the whole suite drew 23, and a run with every module
    of the package loaded first drew 41."""
    reached = Counter()

    @PROPERTY
    @given(value=private_values, tail=st.one_of(st.just(""), private_values))
    def run(value, tail):
        raw = value + (" " + tail if tail else "")
        evidence = hostile_evidence(raw, where)
        before = json.dumps(evidence, sort_keys=True, default=str)
        seen = []

        def recording(given_text):
            seen.append(given_text)
            return manifest.sanitize_text(given_text)

        lines = guidance_lines(evidence, recording)
        assert json.dumps(evidence, sort_keys=True, default=str) == before
        assert lines == guidance_lines(evidence)
        shown = where != "reference" or (0 < len(raw) <= 127 and not re.search("[\ud800-\udfff]", raw))
        assert (raw in seen) == shown
        reached["reached the sanitizer"] += shown
        clean = manifest.sanitize_text(raw)
        for line in lines:
            assert line.isprintable()
            if "SECRET" not in clean:
                assert "SECRET" not in line
            assert not re.search(r"(.)\1{220,}", line)
        reached["redacted" if clean != raw else "kept"] += 1
        reached["secret planted"] += "SECRET" in raw
        reached["not printable"] += not raw.isprintable()
        reached["over the limit"] += len(raw) > 200
        reached["secret kept out"] += "SECRET" in raw and "SECRET" not in clean

    for value, tail in NAMED_PRIVATE:
        run.hypothesis.inner_test(value=value, tail=tail)
    assert +reached == Counter({"redacted": 5, "kept": 2, "secret planted": 4, "secret kept out": 4, "not printable": 2,
                                "over the limit": 1, "reached the sanitizer": 5 if where == "reference" else 7}), reached
    run()
    assert reached["redacted"] >= 5 + 15 and reached["secret kept out"] >= 4 + 15, reached


json_values = st.recursive(st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), st.text(max_size=20)),
                           lambda inner: st.one_of(st.lists(inner, max_size=4),
                                                   st.dictionaries(st.text(max_size=8), inner, max_size=4)), max_leaves=12)


def test_a_field_of_any_type_never_raises_and_changes_nothing():
    keys = ("step", "rank", "attempt", "batch", "scalars", "category", "class", "sentence", "parameters", "ranks",
            "training_loss", "first_step")

    def check(kind, fields, second, all_ranks, same_step):
        if same_step:
            fields = {**fields, "step": 7}
            second = {key: value for key, value in second.items() if key not in ("step", "ranks")}
        first = {"kind": kind, **fields}
        other = {"kind": "grad_spike", "step": fields.get("step"), **second}
        if all_ranks:
            evidence = {"view": "all_ranks", "incident_groups": [
                {"incident": first, "ranks": [0, 1], "incident_rank": 0, "kind": kind},
                {"incident": other, "ranks": fields.get("ranks", [0]), "incident_rank": 0, "kind": "grad_spike"}],
                "run_incidents": [dict(first)]}
        else:
            evidence = {"rank": 0, "incidents": [first, other]}
        before = copy.deepcopy(evidence)
        lines = guidance_lines(evidence)
        assert repr(evidence) == repr(before)
        assert lines and all(line.isprintable() for line in lines)
        return lines

    for all_ranks in (False, True):
        for step in (7, "7", None, [], {}):
            lines = check("non_finite", {"step": step}, {}, all_ranks, False)
            references = [line for line in lines if "co_occurring_at_step" in line]
            assert len(references) == (2 if step == 7 else 0)

    @PROPERTY
    @given(kind=st.sampled_from(sorted(evidence_kinds.INCIDENT_CLASSES) + ["later_kind"]),
           fields=st.dictionaries(st.sampled_from(keys), json_values, max_size=6),
           second=st.dictionaries(st.sampled_from(keys), json_values, max_size=3), all_ranks=st.booleans(),
           same_step=st.booleans())
    def run(kind, fields, second, all_ranks, same_step):
        check(kind, fields, second, all_ranks, same_step)

    run()


def test_incident_summary_keeps_its_one_argument_and_every_line_it_gave():
    assert list(inspect.signature(incident_summary).parameters) == ["evidence"]
    for make in (cases.COMPLETE["non_finite"], lambda: {**same_update(NO_IDENTITY, True), "view": "all_ranks"}):
        evidence = make()
        assert incident_summary(evidence) == evidence_summary._summary(evidence, None)
        assert "Next check" not in incident_summary(evidence)


def test_the_cue_stands_under_each_group_only_on_some_ranks_and_under_each_incident_of_the_run_as_a_whole():
    """In the all-ranks summary, the cue of a group that only some ranks show is the last line of that group's entry,
    and the cue of an incident of the run as a whole follows that incident's lines."""
    def told(evidence):
        evidence = {**evidence, "view": "all_ranks"}
        lines = printed(evidence)[0].split("\n")
        assert [line for line in lines if not line.lstrip().startswith("Next check: ")] == incident_summary(evidence).split("\n")
        actions = {found["kind"]: found["next_check"]["action"] for found in guide._read_guidance(evidence, sanitize=str)}
        return lines, actions

    lines, actions = told(combine_rank_evidence({0: cases.COMPLETE["non_finite"](), 1: cases.COMPLETE["grad_spike"]()}))
    entries = [at for at, line in enumerate(lines) if line.startswith("  - rank ")]
    assert lines[entries[0] - 1] == "Only on some ranks:" and len(entries) == 2
    assert lines[entries[0]].startswith("  - rank 1 only: Gradient spike at step 30")
    assert lines[entries[1]].startswith("  - rank 0 only: NaN or Inf at step 27")
    assert lines[entries[1] - 1] == "    Next check: " + actions["grad_spike"]
    assert lines[entries[1] + 3] == "    Next check: " + actions["non_finite"] and not lines[entries[1] + 4].startswith(" ")
    assert len(cue_lines("\n".join(lines))) == 2

    lines, actions = told(cases.cross_rank_weighting()[1])
    at = next(at for at, line in enumerate(lines) if line.startswith("train/loss at step 0 used 1.25"))
    assert lines[at + 1:at + 3] == ["  Rule proven: caught a planted failure on CPU only.",
                                    "  Next check: " + actions["loss_weighting_mismatch"]]
    assert len(cue_lines("\n".join(lines))) == 1


def test_the_full_guidance_prints_the_tier_of_an_untested_kind_and_each_reason_a_check_was_not_made():
    from test_guidance_catalog import COMPLETE as every_complete

    untested = printed(every_complete["hardware_errors"]())[1]
    assert untested[0].startswith("Guidance 1 of 1: hardware_errors (invariant), rank 0, ")
    assert "  Coverage limits: proven tier untested; kind check checked; report static_snapshot" in untested
    evidence = cases.COMPLETE["grad_spike"]()
    evidence["not_checked"] = [{"check": "grad_spike", "kinds": ["grad_spike"], "reason": "planted reason",
                                "records": 3, "step": 5, "parameters": ["a.weight"]}]
    full = printed(evidence)[1]
    assert "  Coverage limits: proven tier gpu; kind check checked; report static_snapshot" in full
    assert '    Not checked (grad_spike): planted reason; 3 record(s); from step 5; parameters ["a.weight"]' in full
    assert "    - Not checked (grad_spike), 3 record(s) from step 5: planted reason" in full


def test_the_report_is_called_behind_only_where_the_document_s_freshness_block_says_steps_are_not_judged():
    def said(block):
        evidence = cases.COMPLETE["non_finite"]()
        if block is not None:
            evidence["freshness"] = block
        before = copy.deepcopy(evidence)
        ((_, found),) = text._read(evidence)
        assert evidence == before
        full = text._full_lines([(None, found)])
        behind = "    - The report is behind the stored records; steps stored after it was written are not judged here."
        return found["coverage_limits"]["report_freshness"], behind in full

    newer = {"current": False, "judged_to_step": 27, "records_to_step": 40, "why": "records_newer"}
    assert said(newer) == ("stale_behind_stored", True)
    assert said({"current": False, "judged_to_step": None, "records_to_step": 40, "why": "nothing_judged"}) == (
        "stale_behind_stored", True)
    assert said({**newer, "why": "thresholds_changed"}) == ("static_snapshot", False)
    assert said(None) == ("static_snapshot", False)
    for odd in ({**newer, "current": True}, {"why": "records_newer"}, {**newer, "why": ["records_newer"]},
                "records_newer", [newer], 7, {}):
        assert said(odd) == ("static_snapshot", False), odd
    assert all(text._freshness(document) != "current" for document in (
        {}, {"freshness": {"current": True}}, {"freshness": newer}, {"freshness": {"current": True, "why": "current"}}))


def without_blocks(lines):
    """The command's lines without the full guidance: from each `Guidance` heading up to the `Run state:` line."""
    kept, inside = [], False
    for line in lines:
        inside = (inside or line.startswith("Guidance ")) and not line.startswith("Run state: ")
        if not inside:
            kept.append(line)
    return kept


class Handed:
    """Stands where the watcher holds its trigger: it keeps what each look hands over, after the command printed."""

    def __init__(self):
        self.documents = []

    def tick(self):
        pass

    def look(self, evidence, written, rank=None):
        self.documents.append(json.dumps(evidence, sort_keys=True, default=str))


def test_watching_with_guidance_leaves_the_evidence_the_records_and_what_a_trigger_is_handed_as_without_it(
        tmp_path, monkeypatch, capsys):
    from tensorquill import evidence as command, evidence_watch

    rows = ["".join(json.dumps(record) + "\n" for record in part)
            for part in (cases.rollback_records()[:38], cases.rollback_records()[38:])]
    records, out = tmp_path / "run.rank0.jsonl", tmp_path / "evidence.json"
    watch = evidence_watch.watch
    made = []

    def before_the_command_read_it(report):
        """The command's own `on_update`, after keeping the document as the watcher made it: the run without the flag
        reads guidance too, for its cues, so only this tells a change that reading makes to the document."""
        def kept(evidence, written):
            made.append(json.dumps(evidence, sort_keys=True, default=str))
            report(evidence, written)
        return kept

    def run(*flags):
        records.write_text(rows[0])
        out.unlink(missing_ok=True)
        made.clear()
        written, handed = [], Handed()

        class Clock:
            def __getattr__(self, name):
                return getattr(time, name)

            def sleep(self, seconds):
                written.append(out.read_bytes())
                if len(written) == 1:
                    with records.open("a") as file:
                        file.write(rows[1])

        monkeypatch.setattr(evidence_watch, "time", Clock())
        monkeypatch.setattr(evidence_watch, "watch", lambda *given, **options: watch(*given, **{
            **options, "polls": 3, "trigger": handed, "on_update": before_the_command_read_it(options["on_update"])}))
        monkeypatch.setattr(sys, "argv", ["tensorquill", str(records), "-o", str(out), "--watch", "--interval", "0",
                                          *flags])
        command.main()
        written.append(out.read_bytes())
        assert handed.documents == made
        return written, handed.documents, records.read_bytes(), capsys.readouterr().out.split("\n")

    plain, plain_handed, plain_records, plain_out = run()
    guided, guided_handed, guided_records, guided_out = run("--guidance")
    assert len(plain) == 3 and plain[0] != plain[1], "the second look must write the document again"
    assert json.loads(plain[0])["incidents"][0]["kind"] == "non_finite" and len(plain_handed) >= 2
    assert guided == plain and guided_handed == plain_handed
    assert guided_records == plain_records == (rows[0] + rows[1]).encode()
    assert all(b"guidance" not in document and b"Next check" not in document for document in guided)
    assert sum(line.startswith("  Next check: Replay the recorded microbatches of step 27") for line in plain_out) >= 1
    assert not any(line.startswith("Guidance ") for line in plain_out)
    assert "Guidance 1 of 1: non_finite (invariant), rank 0, attempt 2, step 27" in guided_out
    assert without_blocks(guided_out) == plain_out


CUE = ("Next check: Replay the recorded microbatches of step 27 on the weights of the checkpoint before it, in one"
       " forward and backward pass, and read each microbatch's raw loss, its count of supervised targets and the"
       " first tensor that is not finite, before changing the learning rate or the precision.")


def command(folder, *arguments):
    """The command run in `folder` as a user starts it: its lines and its exit status."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    done = subprocess.run([sys.executable, "-B", "-m", "tensorquill", *arguments], cwd=folder, capture_output=True,
                          text=True, env={**env, "PYTHONPATH": str(SDK / "src")}, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout.split("\n")


def test_the_command_prints_the_cue_by_default_and_the_full_guidance_with_the_flag(tmp_path):
    records, out = tmp_path / "run.rank0.jsonl", tmp_path / "out.json"
    records.write_text("".join(json.dumps(record) + "\n" for record in cases.rollback_records()))
    compact = command(tmp_path, str(records), "-o", str(out))
    evidence = out.read_bytes()
    full = command(tmp_path, str(records), "-o", str(out), "--guidance")
    assert out.read_bytes() == evidence and b"guidance" not in evidence and b"co_occurring" not in evidence
    assert compact.count("  " + CUE) == 1 and compact.index("  " + CUE) == 4
    assert not any(line.startswith("Guidance ") for line in compact)
    assert [line for line in full if line.startswith("Guidance ")] == [
        "Guidance 1 of 1: non_finite (invariant), rank 0, attempt 2, step 27"]
    assert compact[-2].startswith("wrote evidence -> ") and full[-2].startswith("wrote evidence -> ")
    assert without_blocks(full) == compact and len(full) - len(compact) > 20


def test_every_rank_of_a_folder_prints_the_cue_under_its_group_and_writes_the_same_evidence_with_the_flag(tmp_path):
    folder = tmp_path / "tensorquill-out"
    folder.mkdir()
    for rank in (0, 1):
        (folder / f"guide.rank{rank}.jsonl").write_text(
            "".join(json.dumps({**record, "rank": rank}) + "\n" for record in cases.rollback_records()))
    out = tmp_path / "all.json"

    def written():
        document = json.loads(out.read_text())
        assert document["view"] == "all_ranks" and [group["ranks"] for group in document["incident_groups"]] == [[0, 1]]
        return {key: value for key, value in document.items() if key != "written_at_ms"}

    compact = command(tmp_path, str(folder), "--rank", "all", "-o", str(out))
    evidence = written()
    full = command(tmp_path, str(folder), "--rank", "all", "-o", str(out), "--guidance")
    assert written() == evidence and "guidance" not in json.dumps(evidence) and "co_occurring" not in json.dumps(evidence)
    assert compact[1:3] == ["Common to all 2 judged ranks (0-1):",
                            "  - NaN or Inf at step 27 in training loss train/loss = nan"]
    assert compact.count("    " + CUE) == 1 and sum("Next check: " in line for line in compact) == 1
    assert compact[compact.index("    " + CUE) - 1].startswith("    Batch for rank 1, attempt 2, step 27.")
    assert without_blocks(full) == compact
    block = full[full.index("Guidance 1 of 1: non_finite (invariant), rank 0, attempt 2, step 27"):]
    assert "  Location: scope rank; rank 0; attempt 2; step 27" in block
    assert "    - Ranks 0, 1 show this incident; the values and the batch shown are rank 0's." in block
    assert "  Coverage limits: proven tier cpu; kind check checked; report static_snapshot" in block
