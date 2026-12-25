"""Writes guidance-fixtures.json and guidance-catalog.json beside this file: guidance objects as the SDK's catalog makes
them, with the shared sanitizer, for the page's guidance tests.

guidance-fixtures.json holds a non-finite loss and a gradient spike recorded on the same update with an identical, a
different and no verified batch, a kind the catalog does not know, a kind whose incident names no attempt, and a
non-finite loss whose evidence lists a check not made, missing and stopped ranks, and a batch with a reference missing;
run text with markup, a mark that turns the reading direction and a control character is planted in them, also in a
batch reference, a layer's name and the reason of the check not made. guidance-catalog.json holds every guidance object
the catalog makes from the SDK's golden files, its fixtures and its guidance cases, one line each.

Run it from the repository's root with the SDK importable (`python server/tests/page/make_guidance_fixtures.py`) after
a change of the catalog; `sdk/tests/test_page_guidance_fixtures.py` fails until the file is made again."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "guidance-fixtures.json"
CATALOG = HERE / "guidance-catalog.json"
HOSTILE = "<img src=x onerror=alert(1)>\u202eevil\u0007"


def _importable() -> Path:
    tests = HERE.parents[2] / "sdk" / "tests"
    if str(tests) not in sys.path:
        sys.path.insert(0, str(tests))
    return tests


def fixtures() -> str:
    """The text of guidance-fixtures.json."""
    _importable()
    import _guidance_cases as cases
    from tensorquill import evidence_guidance as guide
    from tensorquill import manifest

    def read(evidence):
        return guide._read_guidance(evidence, sanitize=manifest.sanitize_text)

    def same_update(second):
        evidence = cases.COMPLETE["non_finite"]()
        (loss,) = [hit for hit in evidence["incidents"] if hit["kind"] == "non_finite"]
        spike = {"kind": "grad_spike", "class": "observation", "step": 27, "trigger": "total", "total_norm": 60.0,
                 "parameter": HOSTILE}
        if second is not None:
            spike["batch"] = second(loss["batch"])
        evidence["incidents"].append(spike)
        return evidence

    out = {
        "identical": read(same_update(copy.deepcopy)),
        "different": read(same_update(lambda batch: {**batch, "batch_hash": "v2:00000000000000ff"})),
        "unavailable": read(same_update(None)),
        "unknown": read({"rank": 0, "incidents": [{"kind": "future_kind", "class": "anomaly", "rank": 0, "step": 5,
                                                     HOSTILE: HOSTILE}]})[0],
        "no_attempt": read({"rank": 0, "incidents": [{"kind": "loss_scale_trouble", "class": "anomaly", "rank": 0,
                                                        "step": 7}]})[0],
        "limits": [found for found in read(limited()) if found["kind"] == "non_finite"][0],
    }
    return json.dumps(out, indent=1, ensure_ascii=True) + "\n"


def limited():
    """The complete non-finite loss with a check not made that bears on it, ranks 1 and 2 missing, rank 3 stopped,
    one of its two microbatches without a reference, and run text planted in the reference, a layer and the reason."""
    import _guidance_cases as cases

    evidence = cases.COMPLETE["non_finite"]()
    (loss,) = [hit for hit in evidence["incidents"] if hit["kind"] == "non_finite"]
    loss["batch"] = {**loss["batch"], "references": [{"mb": 0, "ref": {"ids": [HOSTILE]}}], "incomplete": ["references_partial"]}
    loss["layers"] = [{"name": HOSTILE}]
    evidence["not_checked"] = [{"check": "layers", "kinds": ["non_finite"], "reason": "planted reason " + HOSTILE,
                                "records": 3, "step": 5, "parameters": ["p." + HOSTILE]}]
    evidence["unknown_ranks"] = [1, 2]
    evidence["capture_stopped_ranks"] = [3]
    return evidence


def catalog() -> str:
    """The text of guidance-catalog.json: every guidance object the catalog makes from each evidence document of the
    SDK's golden files and fixtures (a file, or an object of a file that holds documents) and of its guidance cases,
    in a fixed order, each on its own line."""
    tests = _importable()
    import _guidance_cases as cases
    from tensorquill import evidence_guidance as guide
    from tensorquill import manifest

    def guided(evidence):
        if not isinstance(evidence, dict) or not ("incidents" in evidence or "incident_groups" in evidence):
            return []
        try:
            found = guide._read_guidance(evidence, sanitize=manifest.sanitize_text, tolerant=True)
        except Exception:
            return []
        return [item for item in found if item is not None]

    out = []
    for path in sorted([*tests.glob("golden/**/*.json"), *tests.glob("fixtures/**/*.json")]):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(document, dict):
            for evidence in [document, *document.values()]:
                out += guided(evidence)
    for table in sorted(name for name in dir(cases) if name.isupper() and isinstance(getattr(cases, name), dict)):
        for _, make in sorted(getattr(cases, table).items()):
            if callable(make):
                try:
                    out += guided(make())
                except Exception:
                    continue
    return "[\n" + ",\n".join(json.dumps(item, ensure_ascii=True, separators=(",", ":")) for item in out) + "\n]\n"


if __name__ == "__main__":
    FIXTURES.write_text(fixtures(), encoding="utf-8")
    CATALOG.write_text(catalog(), encoding="utf-8")
